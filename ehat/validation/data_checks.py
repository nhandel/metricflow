"""SQL queries that check what the joins rely on, e.g. that a primary key is unique.

ehat compiles queries without a connection, so it believes the keys in a manifest. If `customers` has two rows for a
customer, each of their orders counts twice. These queries find such rows. ehat never runs them by itself.
"""

from __future__ import annotations

import enum
import logging
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple, Optional, TypeAlias

from ehat_semantics.dag.sequential_id import SequentialIdGenerator
from ehat_semantics.instances import InstanceSet
from ehat_semantics.model.semantics.semantic_model_join_evaluator import SemanticModelJoinEvaluator
from ehat_semantics.model.semantics.simple_metric_input import RowColumn
from ehat_semantics.semantic_graph.lookups.simple_metric_model_object_lookup import SimpleMetricModelObjectLookup
from ehat_semantics.specs.dimension_spec import DimensionSpec
from ehat_semantics.specs.time_dimension_spec import TimeDimensionSpec
from ehat_semantics.sql.sql_exprs import (
    SqlAggregateFunctionExpression,
    SqlColumnReference,
    SqlColumnReferenceExpression,
    SqlColumnReplacements,
    SqlComparison,
    SqlComparisonExpression,
    SqlExpressionNode,
    SqlFunction,
    SqlIntegerExpression,
    SqlIsNullExpression,
    SqlLogicalExpression,
    SqlLogicalOperator,
    SqlStringExpression,
    SqlWindowFunction,
    SqlWindowFunctionExpression,
    SqlWindowOrderByArgument,
)
from ehat_semantics.sql.sql_join_type import SqlJoinType
from ehat_semantics.sql.sql_table import SqlTable
from ehat_semantics.time.time_spine_source import TimeSpineSource

from ehat.compiler import _ENGINE_TO_RENDERER, EhatCompiler
from ehat.dataflow.builder.partitions import PartitionJoinResolver
from ehat.dataflow.dataflow_plan import DataflowPlanNode
from ehat.dataflow.nodes.join_to_base import JoinDescription, ValidityWindowJoinDescription
from ehat.dataflow.nodes.metric_time_transform import MetricTimeDimensionTransformNode
from ehat.dataflow.nodes.read_sql_source import ReadSqlSourceNode
from ehat.dataset.sql_dataset import AnnotatedSqlDataSet, SqlDataSet
from ehat.plan_conversion.instance_set_transforms.instance_converters import CreateValidityWindowJoinDescription
from ehat.plan_conversion.to_sql_plan.sql_join_builder import SqlPlanJoinBuilder
from ehat.sql.sql_plan import SqlPlanNode, SqlSelectColumn
from ehat.sql.sql_select_node import SqlJoinDescription, SqlSelectStatementNode
from ehat.sql.sql_table_node import SqlTableNode
from ehat_semantic_interfaces.aggregated_dimensions import find_aggregated_dimensions, find_row_key
from ehat_semantic_interfaces.protocols import Dimension, Entity, SemanticModel
from ehat_semantic_interfaces.references import EntityReference, SemanticModelElementReference, TimeDimensionReference
from ehat_semantic_interfaces.type_enums import EntityType

logger = logging.getLogger(__name__)

_PartitionSpec: TypeAlias = DimensionSpec | TimeDimensionSpec

# Columns in the results of the checks.
_KEY = "key_value"
_DATE = "date_value"
_ROW_COUNT = "row_count"
_START = "valid_from"
_END = "valid_to"
_NEXT_START = "next_valid_from"
# Columns in the subqueries of the checks. These names and the ones above are never from the manifest, so they can't clash.
_JOINED_KEY = "joined_value"
_PARTITION = "partition_value"
# The dates and partitions that a join compares next to the key.
_COMPARED = "compared_value"

# Aliases of the tables in a check.
_ROWS = "checked_rows"
_JOINED = "joined_rows"
_GROUPS = "checked_groups"


class DataCheckKind(enum.Enum):
    """What the rows that a check returns have in common."""

    # Several rows have the same primary or unique key, or a calendar has the same date several times.
    DUPLICATE_KEY = "duplicate_key"
    # A key or the date of a calendar is NULL.
    NULL_KEY = "null_key"
    # Two rows with the same natural key are valid at the same time.
    OVERLAPPING_VALIDITY = "overlapping_validity"
    # A foreign key has no row in a table that it can be joined to.
    UNMATCHED_FOREIGN_KEY = "unmatched_foreign_key"
    # The date of a metric is NULL.
    NULL_DATE = "null_date"
    # A date isn't in a calendar with custom periods, so it has no such period.
    DATE_NOT_IN_CALENDAR = "date_not_in_calendar"


class DataCheckLevel(enum.Enum):
    """What it means if a check returns rows."""

    # A declared key isn't one, so numbers can be wrong.
    FAIL = "fail"
    # No join counts a row twice, but some rows are in a group without a name, or not in any time range.
    REPORT = "report"


class CheckedColumn(NamedTuple):
    """A key or a date in the manifest."""

    # The semantic model, or None for the date of a calendar.
    semantic_model_name: Optional[str]
    # The name or role of the entity, or the name of the time dimension or the calendar's column.
    name: str


@dataclass(frozen=True)
class DataCheck:
    """A query that returns the rows that break a rule, and no rows if all is well."""

    kind: DataCheckKind
    level: DataCheckLevel
    # The table with the rows that are checked.
    relation: str
    # What this checks. Semantic models often share a table and a key, and then share the check.
    checked_columns: tuple[CheckedColumn, ...]
    # The rule in words. It has names and expressions from the manifest, and never a value from the data.
    description: str
    # The query for the SQL engine of the compiler.
    sql: str


class _Check(NamedTuple):
    """A check before the SQL is rendered."""

    kind: DataCheckKind
    level: DataCheckLevel
    relation: str
    column: CheckedColumn
    description: str
    node: SqlSelectStatementNode


class _Source(NamedTuple):
    """The table of a semantic model as the joins read it."""

    semantic_model: SemanticModel
    read_node: DataflowPlanNode
    data_set: SqlDataSet

    @property
    def relation(self) -> str:
        return SqlTable.from_node_relation(self.semantic_model.node_relation).sql

    def read(self, names: Mapping[str, str], where_name: Optional[str] = None) -> SqlSelectStatementNode:
        return _read_columns(self.data_set.checked_sql_select_node, self.relation, names, where_name)

    def get_expr(self, dimension_name: str) -> str:
        (dimension,) = (item for item in self.semantic_model.dimensions if item.name == dimension_name)
        return _expr(dimension)

    def get_date_specs(self, dimension_name: str) -> Sequence[TimeDimensionSpec]:
        """Return the date with each grain that it can be grouped by."""
        return tuple(
            spec
            for spec in self.data_set.instance_set.spec_set.time_dimension_specs
            if spec.element_name == dimension_name and not spec.entity_links and spec.date_part is None
        )


class _MetricDate(NamedTuple):
    """A date that metrics use, and the rows that they use it for."""

    # The name of the time dimension.
    name: str
    # The `where` of the measure. `None` for all rows.
    where: Optional[RowColumn]

    @property
    def where_name(self) -> Optional[str]:
        """The column in the data set of the semantic model that says whether a row is used."""
        return self.where.spec.element_name if self.where is not None else None

    def describe_rows(self, relation: str) -> str:
        """e.g. `the rows of orders with `status = 'shipped'``."""
        return f"the rows of {relation} with `{self.where.sql}`" if self.where is not None else relation


class _Join(NamedTuple):
    """A join that a query can use, from any row of `left` to at most one row of `right`."""

    left: _Source
    left_entity: Entity
    right: _Source
    right_entity: Entity


def data_checks(compiler: EhatCompiler) -> tuple[DataCheck, ...]:
    """Return checks for what the joins between the tables of a manifest rely on. The README says what they leave out.

    This only writes SQL. Run each query, and look at `level` if it returns rows. Raises an `EhatQueryError` if the
    manifest isn't valid.
    """
    return _DataCheckBuilder(compiler).build()


def _column(table_alias: str, column_name: str) -> SqlColumnReferenceExpression:
    return SqlColumnReferenceExpression.from_column_reference(table_alias, column_name)


def _is_not_null(table_alias: str, column_name: str) -> SqlExpressionNode:
    return SqlStringExpression.create(
        f"{table_alias}.{column_name} IS NOT NULL",
        text_around_columns=("", " IS NOT NULL"),
        columns=(_column(table_alias, column_name),),
    )


def _and(*conditions: SqlExpressionNode) -> SqlExpressionNode:
    return SqlLogicalExpression.create(SqlLogicalOperator.AND, conditions)


def _expr(element: Entity | Dimension) -> str:
    return element.expr or element.name


def _key_column(data_set: SqlDataSet, entity: Entity) -> str:
    (column,) = data_set.column_associations_for_entity(entity.reference)
    return column.column_name


def _read_columns(
    source: SqlSelectStatementNode, relation: str, names: Mapping[str, str], where_name: Optional[str] = None
) -> SqlSelectStatementNode:
    """Read only some columns of a semantic model, and rename them from the values to the keys of `names`.

    Semantic models can have other names for the same column. With the same names, they have the same SQL. `where_name` is a
    column that is true for the rows to read.
    """
    name_to_expr = {column.column_alias: column.expr for column in source.select_columns}
    return SqlSelectStatementNode.create(
        description=f"Read {relation}",
        select_columns=tuple(SqlSelectColumn(name_to_expr[old_name], name) for name, old_name in names.items()),
        from_source=source.from_source,
        from_source_alias=source.from_source_alias,
        where=name_to_expr[where_name] if where_name is not None else None,
    )


def _read_calendar(calendar: TimeSpineSource, name: str) -> SqlSelectStatementNode:
    return SqlSelectStatementNode.create(
        description=f"Read {calendar.sql_table.sql}",
        select_columns=(SqlSelectColumn(_column(_ROWS, calendar.base_column), name),),
        from_source=SqlTableNode.create(calendar.sql_table),
        from_source_alias=_ROWS,
    )


def _select_groups(
    source: SqlPlanNode,
    names: Sequence[str],
    joins: Sequence[SqlJoinDescription] = (),
    where: Optional[SqlExpressionNode] = None,
) -> SqlSelectStatementNode:
    """Count the rows for each value of the columns."""
    group_columns = tuple(SqlSelectColumn(_column(_ROWS, name), name) for name in names)
    row_count = SqlAggregateFunctionExpression.create(SqlFunction.COUNT, (SqlIntegerExpression.create(1),))
    return SqlSelectStatementNode.create(
        description="Count the Rows",
        select_columns=(*group_columns, SqlSelectColumn(row_count, _ROW_COUNT)),
        from_source=source,
        from_source_alias=_ROWS,
        join_descs=tuple(joins),
        where=where,
        group_bys=group_columns,
    )


def _filter_rows(source: SqlSelectStatementNode, where: SqlExpressionNode) -> SqlSelectStatementNode:
    return SqlSelectStatementNode.create(
        description="Keep the Rows That Break the Rule",
        select_columns=tuple(
            SqlSelectColumn(_column(_GROUPS, column.column_alias), column.column_alias)
            for column in source.select_columns
        ),
        from_source=source,
        from_source_alias=_GROUPS,
        where=where,
    )


def _select_duplicates(source: SqlPlanNode, partition_names: Sequence[str] = ()) -> SqlSelectStatementNode:
    """Return the keys that several rows have. Without a key or a partition, no join finds the rows, so they're fine."""
    names = (_KEY, *partition_names)
    return _filter_rows(
        _select_groups(source, names),
        _and(
            *(_is_not_null(_GROUPS, name) for name in names),
            SqlComparisonExpression.create(
                _column(_GROUPS, _ROW_COUNT), SqlComparison.GREATER_THAN, SqlIntegerExpression.create(1)
            ),
        ),
    )


def _select_nulls(source: SqlPlanNode, name: str) -> SqlSelectStatementNode:
    """Return one row with the number of rows without a value, or no rows if there are none."""
    return _select_groups(source, (name,), where=SqlIsNullExpression.create(_column(_ROWS, name)))


def _select_unmatched(source: SqlPlanNode, name: str, join: SqlJoinDescription) -> SqlSelectStatementNode:
    """Return the values that the join finds no row for. A value that is NULL isn't meant to have one."""
    return _filter_rows(
        _select_groups(source, (name,), joins=(join,), where=SqlIsNullExpression.create(_column(_JOINED, _JOINED_KEY))),
        _is_not_null(_GROUPS, name),
    )


def _select_overlaps(source: SqlPlanNode, partition_names: Sequence[str]) -> SqlSelectStatementNode:
    """Return the rows that are still valid when the next row of the same key starts.

    A join matches rows with `valid_from <= date AND (date < valid_to OR valid_to IS NULL)`. So a row can start
    on the day that the one before it ends, a row without an end is valid forever, and a row that ends before it starts
    is never valid. Without the rows that are never valid, two rows of a key can only overlap if a row also overlaps
    with the next one. If it also overlaps with later ones, this only returns the next one.
    """
    start, end = _column(_ROWS, _START), _column(_ROWS, _END)
    names = (_KEY, *partition_names)
    next_start = SqlWindowFunctionExpression.create(
        sql_function=SqlWindowFunction.LEAD,
        sql_function_args=(start,),
        partition_by_args=tuple(_column(_ROWS, name) for name in names),
        order_by_args=(SqlWindowOrderByArgument(start, descending=False),),
    )
    return _filter_rows(
        SqlSelectStatementNode.create(
            description="Find When the Next Row Starts",
            select_columns=(
                *(SqlSelectColumn(_column(_ROWS, name), name) for name in (*names, _START, _END)),
                SqlSelectColumn(next_start, _NEXT_START),
            ),
            from_source=source,
            from_source_alias=_ROWS,
            where=SqlLogicalExpression.create(
                SqlLogicalOperator.OR,
                (SqlComparisonExpression.create(start, SqlComparison.LESS_THAN, end), SqlIsNullExpression.create(end)),
            ),
        ),
        _and(
            *(_is_not_null(_GROUPS, name) for name in names),
            # A row without a start is never valid. Engines sort it before or after all others.
            _is_not_null(_GROUPS, _START),
            _is_not_null(_GROUPS, _NEXT_START),
            SqlLogicalExpression.create(
                SqlLogicalOperator.OR,
                (
                    SqlComparisonExpression.create(
                        _column(_GROUPS, _NEXT_START), SqlComparison.LESS_THAN, _column(_GROUPS, _END)
                    ),
                    SqlIsNullExpression.create(_column(_GROUPS, _END)),
                ),
            ),
        ),
    )


class _DataCheckBuilder:
    """Writes the checks with the same tables, join conditions and optimizers as queries."""

    def __init__(self, compiler: EhatCompiler) -> None:
        self._planner = compiler._planner
        self._sql_engine = compiler._sql_engine
        self._model_lookup = self._planner.lookup.semantic_model_lookup
        self._partition_resolver = PartitionJoinResolver(self._model_lookup)
        manifest = self._planner.manifest
        resolver = self._planner.node_output_resolver
        self._sources = tuple(
            _Source(model, node, resolver.get_output_data_set(node))
            for model, node in zip(
                manifest.semantic_models, self._planner.source_node_set.source_nodes_for_group_by_item_queries
            )
        )
        metric_model_lookups = self._planner.lookup.manifest_object_lookup.simple_metric_model_lookups
        self._model_name_to_metric_dates = {
            lookup.semantic_model.name: tuple(self._find_metric_dates(lookup)) for lookup in metric_model_lookups
        }
        # The semantic models where a metric or a dimension uses `min_by` or `max_by`.
        self._names_of_models_to_choose_rows_from = {
            *(
                lookup.semantic_model.name
                for lookup in metric_model_lookups
                for metric_inputs in lookup.aggregation_time_dimension_name_to_simple_metric_inputs.values()
                if any(metric_input.row_key is not None for metric_input in metric_inputs)
            ),
            *(
                item.semantic_model.name
                for item in find_aggregated_dimensions(manifest.semantic_models)
                if item.measure.agg.uses_one_row
            ),
        }
        self._calendars = tuple(TimeSpineSource.build_standard_time_spine_sources(manifest).values())

    @staticmethod
    def _find_metric_dates(lookup: SimpleMetricModelObjectLookup) -> Iterator[_MetricDate]:
        for date_name, metric_inputs in lookup.aggregation_time_dimension_name_to_simple_metric_inputs.items():
            conditions = dict.fromkeys(metric_input.where for metric_input in metric_inputs)
            # If a metric uses all rows, they include the ones of the other metrics.
            yield from (_MetricDate(date_name, where) for where in ((None,) if None in conditions else conditions))

    def build(self) -> tuple[DataCheck, ...]:
        """Render the checks. The ones with the same SQL are combined."""
        joins = tuple(self._find_joins())
        kind_and_sql_to_check: dict[tuple[DataCheckKind, str], DataCheck] = {}
        for check in (
            *self._check_keys(joins),
            *self._check_calendar_keys(),
            *self._check_foreign_keys(joins),
            *self._check_metric_dates(),
            *self._check_calendar_dates(),
        ):
            sql = self._render(check.node)
            same_check = kind_and_sql_to_check.get((check.kind, sql))
            same_columns = same_check.checked_columns if same_check is not None else ()
            kind_and_sql_to_check[(check.kind, sql)] = DataCheck(
                kind=check.kind,
                # e.g. a column that is the primary key in one semantic model, and a unique key in another.
                level=same_check.level
                if same_check is not None and same_check.level is DataCheckLevel.FAIL
                else check.level,
                relation=check.relation,
                checked_columns=tuple(dict.fromkeys((*same_columns, check.column))),
                description=check.description,
                sql=sql,
            )
        return tuple(kind_and_sql_to_check.values())

    def _render(self, node: SqlSelectStatementNode) -> str:
        # Start at the same IDs each time, so that the same check has the same SQL.
        with SequentialIdGenerator.id_number_space(0):
            sql_plan = self._planner.sql_converter.convert_to_sql_plan(
                sql_engine_type=self._sql_engine,
                dataflow_plan_node=ReadSqlSourceNode.create(SqlDataSet(InstanceSet(), node)),
            ).sql_plan
            return _ENGINE_TO_RENDERER[self._sql_engine]().render_sql_plan(sql_plan).sql

    def _find_joins(self) -> Iterator[_Join]:
        """Find the joins in the same way as `NodeEvaluatorForLinkableInstances`. Longer paths are made of these."""
        evaluator = SemanticModelJoinEvaluator(self._model_lookup)
        key_to_tables: dict[EntityReference, list[tuple[_Source, Entity]]] = {}
        for source in self._sources:
            for entity in source.semantic_model.entities:
                key_to_tables.setdefault(entity.reference, []).append((source, entity))
        for left in self._sources:
            left_reference = left.semantic_model.reference
            for left_entity in left.semantic_model.entities:
                joined_entity = self._model_lookup.get_joined_entity_reference(
                    SemanticModelElementReference.create_from_references(left_reference, left_entity.reference)
                )
                for right, right_entity in key_to_tables.get(joined_entity, ()):
                    if evaluator.is_valid_semantic_model_join(
                        left_reference, right.semantic_model.reference, left_entity.reference
                    ):
                        yield _Join(left, left_entity, right, right_entity)

    def _get_partitions(self, left: _Source, right: _Source) -> tuple[_PartitionSpec, ...]:
        """Return the partitions of the right table that a join from the left one also matches."""
        left_specs, right_specs = left.data_set.instance_set.spec_set, right.data_set.instance_set.spec_set
        resolver = self._partition_resolver
        return (
            *(
                item.node_to_join_dimension_spec
                for item in resolver.resolve_partition_dimension_joins(left_specs, right_specs)
            ),
            *(
                item.node_to_join_time_dimension_spec
                for item in resolver.resolve_partition_time_dimension_joins(left_specs, right_specs)
            ),
        )

    def _find_partitions_of_key(
        self, source: _Source, entity: Entity, joins: Sequence[_Join]
    ) -> Sequence[Sequence[_PartitionSpec]]:
        """Return the partitions that a key has to be unique in.

        e.g. a table with a row per user and day is joined by user and day to a table that has the same partition, but
        only by user to a table without it. If the key is unique by user, it's also unique by user and day, so that's
        one check.

        This only looks at joins from the rows of a metric. They can go through another table, and the last one is then joined
        by the partitions of both tables before it.
        """
        candidates = set()
        for join in joins:
            if join.right is not source or join.right_entity != entity:
                continue
            partitions = self._get_partitions(join.left, source)
            if join.left.semantic_model.name in self._model_name_to_metric_dates:
                candidates.add(frozenset(partitions))
            candidates.update(
                frozenset((*partitions, *self._get_partitions(previous_join.left, source)))
                for previous_join in joins
                if previous_join.right is join.left
                and previous_join.left.semantic_model.name in self._model_name_to_metric_dates
            )
        if len(candidates) == 0:
            candidates.add(frozenset(self._get_partitions(source, source)))
        return sorted(
            (sorted(item, key=str) for item in candidates if not any(other < item for other in candidates)), key=str
        )

    def _check_keys(self, joins: Sequence[_Join]) -> Iterator[_Check]:
        """Check the keys that other tables are joined to. A `primary_entity` has no column, so nothing joins to it."""
        for source in self._sources:
            for entity in source.semantic_model.entities:
                if entity.type is EntityType.FOREIGN:
                    continue
                item = CheckedColumn(source.semantic_model.name, entity.reference.element_name)
                for partitions in self._find_partitions_of_key(source, entity, joins):
                    yield self._check_one_row(source, entity, item, partitions)
                yield _Check(
                    kind=DataCheckKind.NULL_KEY,
                    level=DataCheckLevel.FAIL
                    if self._needs_value(source.semantic_model, entity)
                    else DataCheckLevel.REPORT,
                    relation=source.relation,
                    column=item,
                    description=f"`{_expr(entity)}` in {source.relation} is never NULL.",
                    node=_select_nulls(source.read({_KEY: _key_column(source.data_set, entity)}), _KEY),
                )

    def _needs_value(self, semantic_model: SemanticModel, entity: Entity) -> bool:
        """Return whether a row without the key is an error.

        Joins never find such a row, so a unique key can be NULL on purpose. But `min_by` and `max_by` can use the key to
        decide between rows with the same `order_by`. If two of them have no key, the result can be the value of either one.
        """
        return entity.type is EntityType.PRIMARY or (
            semantic_model.name in self._names_of_models_to_choose_rows_from and entity == find_row_key(semantic_model)
        )

    def _check_one_row(
        self, source: _Source, entity: Entity, item: CheckedColumn, partitions: Sequence[_PartitionSpec]
    ) -> _Check:
        """Check that a join finds at most one row."""
        partition_names = tuple(f"{_PARTITION}_{number + 1}" for number in range(len(partitions)))
        names = {
            _KEY: _key_column(source.data_set, entity),
            **{
                name: self._planner.column_resolver.resolve_spec(spec).column_name
                for name, spec in zip(partition_names, partitions)
            },
        }
        same_values = f"`{_expr(entity)}`" + "".join(
            f" and the same `{source.get_expr(spec.element_name)}`" for spec in partitions
        )
        if entity.type is not EntityType.NATURAL:
            return _Check(
                kind=DataCheckKind.DUPLICATE_KEY,
                level=DataCheckLevel.FAIL,
                relation=source.relation,
                column=item,
                description=f"No two rows of {source.relation} have the same {same_values}.",
                node=_select_duplicates(source.read(names), partition_names),
            )
        window = self._get_validity_window(source)
        names[_START] = self._planner.column_resolver.resolve_spec(window.window_start_dimension).column_name
        names[_END] = self._planner.column_resolver.resolve_spec(window.window_end_dimension).column_name
        start, end = (
            source.get_expr(spec.element_name) for spec in (window.window_start_dimension, window.window_end_dimension)
        )
        return _Check(
            kind=DataCheckKind.OVERLAPPING_VALIDITY,
            level=DataCheckLevel.FAIL,
            relation=source.relation,
            column=item,
            description=f"No two rows of {source.relation} with the same {same_values} are valid at the same time. A row "
            f"is valid from `{start}` until before `{end}`.",
            node=_select_overlaps(source.read(names), partition_names),
        )

    def _get_validity_window(self, source: _Source) -> ValidityWindowJoinDescription:
        window = CreateValidityWindowJoinDescription(self._model_lookup).transform(source.data_set.instance_set)
        assert window is not None, f"The validation should have found that {source.semantic_model.name} has no dates"
        return window

    def _check_calendar_keys(self) -> Iterator[_Check]:
        """A date that is in a calendar twice repeats the rows of that date."""
        for calendar in self._calendars:
            relation, column = calendar.sql_table.sql, calendar.base_column
            item = CheckedColumn(None, column)
            source = _read_calendar(calendar, _KEY)
            yield _Check(
                kind=DataCheckKind.DUPLICATE_KEY,
                level=DataCheckLevel.FAIL,
                relation=relation,
                column=item,
                description=f"No two rows of {relation} have the same `{column}`.",
                node=_select_duplicates(source),
            )
            yield _Check(
                kind=DataCheckKind.NULL_KEY,
                level=DataCheckLevel.FAIL,
                relation=relation,
                column=item,
                description=f"`{column}` in {relation} is never NULL.",
                node=_select_nulls(source, _KEY),
            )

    def _check_foreign_keys(self, joins: Sequence[_Join]) -> Iterator[_Check]:
        for join in joins:
            if join.left_entity.type is not EntityType.FOREIGN:
                # e.g. a table with more columns for some of the orders.
                continue
            dates = self._model_name_to_metric_dates.get(join.left.semantic_model.name, ())
            if join.right_entity.type is EntityType.NATURAL and dates:
                # The row depends on the date of the metric.
                for date in dates:
                    yield self._check_foreign_key(join, date)
            elif (
                (join.left.relation, _expr(join.left_entity)) != (join.right.relation, _expr(join.right_entity))
                # The models can use other columns of the table as the same partition.
                or self._get_partitions(join.left, join.right)
            ):
                # If it's the same column of the same table, there's always a row.
                yield self._check_foreign_key(join, None)

    def _check_foreign_key(self, join: _Join, date: Optional[_MetricDate]) -> _Check:
        """Use the same join as a query, by the partitions as well, and by the date of the metric if there is one."""
        left, left_entity, right, right_entity = join
        left_data_set = left.data_set
        words, rows = "", left.relation
        if date is not None:
            # This adds `metric_time`.
            left_data_set = self._planner.node_output_resolver.get_output_data_set(
                MetricTimeDimensionTransformNode.create(left.read_node, TimeDimensionReference(date.name))
            )
            words, rows = f" that is valid at `{left.get_expr(date.name)}`", date.describe_rows(left.relation)
        # The same partition can have another expression in each table.
        words += "".join(
            f", and its `{right.get_expr(spec.element_name)}` is the `{left.get_expr(spec.element_name)}`"
            for spec in self._get_partitions(left, right)
        )
        specs = left.data_set.instance_set.spec_set, right.data_set.instance_set.spec_set
        sql_join = SqlPlanJoinBuilder.make_base_output_join_description(
            left_data_set=AnnotatedSqlDataSet(left_data_set, _ROWS),
            right_data_set=AnnotatedSqlDataSet(right.data_set, _JOINED),
            join_description=JoinDescription(
                join_node=right.read_node,
                join_on_entity=left_entity.reference,
                join_type=SqlJoinType.LEFT_OUTER,
                join_on_partition_dimensions=self._partition_resolver.resolve_partition_dimension_joins(*specs),
                join_on_partition_time_dimensions=self._partition_resolver.resolve_partition_time_dimension_joins(
                    *specs
                ),
                validity_window=self._get_validity_window(right) if date is not None else None,
                join_node_entity=right_entity.reference,
            ),
        )
        assert sql_join.on_condition is not None
        left_key = SqlColumnReference(_ROWS, _key_column(left_data_set, left_entity))
        right_key = SqlColumnReference(_JOINED, _key_column(right.data_set, right_entity))
        other_columns = [expr.col_ref for expr in sql_join.on_condition.lineage.column_reference_exprs]
        names_by_table: dict[str, dict[str, str]] = {_ROWS: {}, _JOINED: {}}
        replacements: dict[SqlColumnReference, SqlExpressionNode] = {}
        for number, column in enumerate(dict.fromkeys((left_key, right_key, *other_columns))):
            name = {left_key: _KEY, right_key: _JOINED_KEY}.get(column, f"{_COMPARED}_{number}")
            names_by_table[column.table_alias][name] = column.column_name
            replacements[column] = _column(column.table_alias, name)
        return _Check(
            kind=DataCheckKind.UNMATCHED_FOREIGN_KEY,
            level=DataCheckLevel.REPORT,
            relation=left.relation,
            column=CheckedColumn(left.semantic_model.name, left_entity.reference.element_name),
            description=f"Each `{_expr(left_entity)}` in {rows} is the `{_expr(right_entity)}` of a row in "
            f"{right.relation}{words}.",
            node=_select_unmatched(
                _read_columns(
                    left_data_set.checked_sql_select_node,
                    left.relation,
                    names_by_table[_ROWS],
                    date.where_name if date is not None else None,
                ),
                _KEY,
                SqlJoinDescription(
                    right_source=right.read(names_by_table[_JOINED]),
                    right_source_alias=_JOINED,
                    join_type=sql_join.join_type,
                    on_condition=sql_join.on_condition.rewrite(SqlColumnReplacements(replacements)),
                ),
            ),
        )

    def _check_metric_dates(self) -> Iterator[_Check]:
        """Totals include rows without a date, but no time range does."""
        for source in self._sources:
            for date in self._model_name_to_metric_dates.get(source.semantic_model.name, ()):
                spec = min(source.get_date_specs(date.name), key=lambda item: item.base_granularity_sort_key)
                yield _Check(
                    kind=DataCheckKind.NULL_DATE,
                    level=DataCheckLevel.REPORT,
                    relation=source.relation,
                    column=CheckedColumn(source.semantic_model.name, date.name),
                    description=f"`{source.get_expr(date.name)}` in {date.describe_rows(source.relation)} is never NULL.",
                    node=_select_nulls(
                        source.read(
                            {_DATE: self._planner.column_resolver.resolve_spec(spec).column_name}, date.where_name
                        ),
                        _DATE,
                    ),
                )

    def _check_calendar_dates(self) -> Iterator[_Check]:
        """Check the dates in the tables, as each can be grouped by a period such as `order__shipped_at__fiscal_month`.

        The ones that are calculated from many rows aren't in a table.
        """
        for calendar in self._calendars:
            if not calendar.custom_granularities:
                continue
            join = SqlJoinDescription(
                right_source=_read_calendar(calendar, _JOINED_KEY),
                right_source_alias=_JOINED,
                join_type=SqlJoinType.LEFT_OUTER,
                on_condition=SqlComparisonExpression.create(
                    _column(_ROWS, _DATE), SqlComparison.EQUALS, _column(_JOINED, _JOINED_KEY)
                ),
            )
            for source in self._sources:
                for dimension in source.semantic_model.dimensions:
                    for spec in source.get_date_specs(dimension.name):
                        # There's none for a monthly date and a daily calendar, as the month has no day to look up.
                        if spec.base_granularity is not calendar.base_granularity:
                            continue
                        column_name = self._planner.column_resolver.resolve_spec(spec).column_name
                        yield _Check(
                            kind=DataCheckKind.DATE_NOT_IN_CALENDAR,
                            level=DataCheckLevel.REPORT,
                            relation=source.relation,
                            column=CheckedColumn(source.semantic_model.name, dimension.name),
                            description=f"Each `{_expr(dimension)}` in {source.relation} is in the calendar "
                            f"{calendar.sql_table.sql}.",
                            node=_select_unmatched(source.read({_DATE: column_name}), _DATE, join),
                        )
