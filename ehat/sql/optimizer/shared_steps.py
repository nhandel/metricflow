from __future__ import annotations

import dataclasses
import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass

from ehat_semantics.sql.deterministic_sql import is_deterministic_sql
from ehat_semantics.sql.sql_exprs import (
    SqlColumnReference,
    SqlColumnReferenceExpression,
    SqlColumnReplacements,
    SqlExpressionNode,
    SqlFunction,
)
from ehat_semantics.sql.sql_table import SqlTable
from typing_extensions import override

from ehat.sql.optimizer.readable_names import IDENTIFIER_REGEX, expressions_in_select, selects_in_query
from ehat.sql.optimizer.sql_query_plan_optimizer import SqlPlanOptimizer
from ehat.sql.sql_cte_node import SqlCteNode
from ehat.sql.sql_plan import SqlPlanNode, SqlPlanNodeVisitor, SqlSelectColumn
from ehat.sql.sql_select_node import SqlJoinDescription, SqlSelectStatementNode
from ehat.sql.sql_select_text_node import SqlSelectTextNode
from ehat.sql.sql_table_node import SqlTableNode

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _StepColumns:
    """Where to read the columns of a step from."""

    # The CTE that has the columns.
    cte_alias: str
    # Maps the name that a column had in the step to the name that it has in the CTE.
    column_names: Mapping[str, str]


def _column_aliases(node: SqlSelectStatementNode) -> Set[str]:
    """Return the names in lowercase, as raw SQL can use another case in most engines."""
    return {column.column_alias.lower() for column in node.select_columns}


def _names_without_table(node: SqlSelectStatementNode) -> Set[str]:
    """Return the names in lowercase that have no table, so they could mean another column if a source has more columns.

    e.g. `trips` in the metric "trips - last_week", or in `GROUP BY trips`.
    """
    lineages = tuple(expr.lineage for expr in expressions_in_select(node))
    texts = (
        text for lineage in lineages for x in lineage.string_exprs for text in x.text_around_columns or (x.sql_expr,)
    )
    return {name.lower() for text in texts for name in IDENTIFIER_REGEX.findall(text)} | {
        x.column_alias.lower() for lineage in lineages for x in lineage.column_alias_reference_exprs
    }


def _is_deterministic(expr: SqlExpressionNode) -> bool:
    return expr.is_deterministic and all(is_deterministic_sql(x.sql_expr) for x in expr.lineage.string_exprs)


def _match(left: SqlExpressionNode | None, right: SqlExpressionNode | None) -> bool:
    """Whether both always have the same value for the same row. False for random values, even with the same SQL."""
    if left is None or right is None:
        return left is right
    return left.matches(right) and _is_deterministic(left)


def _counts_distinct(node: SqlSelectStatementNode) -> bool:
    return any(
        x.sql_function is SqlFunction.COUNT_DISTINCT
        for column in node.select_columns
        for x in (column.expr.as_aggregate_function_expression,)
        if x
    )


def _percentile_values(node: SqlSelectStatementNode) -> Sequence[SqlExpressionNode]:
    """Return what the percentiles are calculated from, e.g. `amount` for `COALESCE(<median of amount>, 0)`."""
    return tuple(
        percentile_expr.order_by_arg
        for column in node.select_columns
        for function_expr in column.expr.lineage.function_exprs
        for percentile_expr in (function_expr.as_percentile_expression,)
        if percentile_expr
    )


def _have_same_groups(left: SqlSelectStatementNode, right: SqlSelectStatementNode) -> bool:
    """Whether both aggregate the same rows in the same way, so that they only differ in the columns that they return."""
    for node in (left, right):
        # Without a GROUP BY, there's a row for each input row unless there's an aggregate.
        if not node.group_bys and not all(x.expr.lineage.contains_aggregate_exprs for x in node.select_columns):
            return False
        if node.distinct or node.order_bys or node.limit is not None:
            return False
        if not all(_is_deterministic(x.expr) for x in node.select_columns):
            return False
    left_tables, right_tables = (
        tuple(source.as_sql_table_node for source in (node.from_source, *(x.right_source for x in node.join_descs)))
        for node in (left, right)
    )
    return (
        len(left_tables) == len(right_tables)
        and all(x and y and x.sql_table == y.sql_table for x, y in zip(left_tables, right_tables))
        and all(
            x.join_type is y.join_type and _match(x.on_condition, y.on_condition)
            for x, y in zip(left.join_descs, right.join_descs)
        )
        and _match(left.where, right.where)
        and len(left.group_bys) == len(right.group_bys)
        and all(
            x.column_alias == y.column_alias and _match(x.expr, y.expr) for x, y in zip(left.group_bys, right.group_bys)
        )
    )


class _SharedStepVisitor(SqlPlanNodeVisitor[SqlPlanNode]):
    """Goes through the CTEs in order, and replaces a CTE with an earlier one if that has or can have its columns."""

    def __init__(self, selects: Sequence[SqlSelectStatementNode], can_mix_percentile_values: bool) -> None:
        """Initializer.

        Args:
            selects: All SELECTs in the query.
            can_mix_percentile_values: See `SqlEngineFeatures`.
        """
        self._can_mix_percentile_values = can_mix_percentile_values
        # The names without a table in the SELECTs that read a CTE.
        self._cte_alias_to_fixed_names: defaultdict[str, set[str]] = defaultdict(set)
        for node in selects:
            for source in (node.from_source, *(join.right_source for join in node.join_descs)):
                if source.as_sql_table_node:
                    self._cte_alias_to_fixed_names[source.as_sql_table_node.sql_table.sql] |= _names_without_table(node)
        # These are by the alias of the CTE.
        self._cte_alias_to_select: dict[str, SqlPlanNode] = {}
        self._cte_alias_to_step_columns: dict[str, _StepColumns] = {}

    @property
    def found_shared_step(self) -> bool:
        """Whether there was a CTE that isn't needed."""
        return len(self._cte_alias_to_step_columns) > 0

    @staticmethod
    def _add_columns(
        columns: Sequence[SqlSelectColumn], node: SqlSelectStatementNode, fixed_names: Set[str]
    ) -> tuple[Sequence[SqlSelectColumn], Mapping[str, str]] | None:
        """Add the columns that `node` selects, unless there already is a column with the same expression.

        Returns: All columns and the names that the columns of `node` have there, or None if that isn't possible.
        """
        columns = list(columns)
        column_names = {}
        for column in node.select_columns:
            name = column.column_alias
            same_names = [x.column_alias for x in columns if _match(x.expr, column.expr)]
            if same_names and name not in same_names and name.lower() not in fixed_names:
                name = same_names[0]
            elif name not in same_names:
                if any(x.column_alias.lower() == name.lower() for x in columns):
                    return None
                columns.append(column)
            column_names[column.column_alias] = name
        return columns, column_names

    def _find_copied_cte(self, cte_alias: str, node: SqlSelectStatementNode) -> _StepColumns | None:
        """If all that the SELECT does is to return columns of a CTE, return where those are."""
        table = node.from_source.as_sql_table_node
        source = self._cte_alias_to_select.get(table.sql_table.sql) if table else None
        source_select = source.as_select_node if source else None
        references = tuple(x.expr.as_column_reference_expression for x in node.select_columns)
        column_names = {
            x.column_alias: ref.col_ref.column_name for x, ref in zip(node.select_columns, references) if ref
        }
        if (
            table is None
            or source_select is None
            or len(column_names) < len(node.select_columns)
            or node.join_descs
            or node.where
            or node.group_bys
            or node.order_bys
            or node.limit is not None
            or node.distinct
        ):
            return None
        fixed_names = self._cte_alias_to_fixed_names[cte_alias]
        if any(name != new_name and name.lower() in fixed_names for name, new_name in column_names.items()) or (
            not fixed_names.isdisjoint(_column_aliases(source_select) - _column_aliases(node))
        ):
            return None
        return _StepColumns(table.sql_table.table_name, column_names)

    def _find_shared_cte(self, cte_alias: str, node: SqlSelectStatementNode) -> _StepColumns | None:
        """If there's a CTE for the same groups, add the columns to it and return where those are."""
        for other_cte_alias, other_node in self._cte_alias_to_select.items():
            other_select = other_node.as_select_node
            if other_select is None or not _have_same_groups(other_select, node):
                continue
            group_names = {column.column_alias.lower() for column in node.group_bys}
            result = self._add_columns(
                other_select.select_columns, node, self._cte_alias_to_fixed_names[cte_alias] | group_names
            )
            if result is None:
                continue
            columns, column_names = result
            # A new column must not have the name of something else in a SELECT that reads one of the steps. An engine like
            # ClickHouse can also read a new column in the step itself.
            if any(
                not (self._cte_alias_to_fixed_names[alias] | _names_without_table(select)).isdisjoint(
                    {column.column_alias.lower() for column in columns} - _column_aliases(select)
                )
                for alias, select in ((cte_alias, node), (other_cte_alias, other_select))
            ):
                continue
            # DuckDB reads the rows twice for COUNT(DISTINCT) and another aggregate, so it's slower to add one.
            if len(columns) > len(other_select.select_columns) and (
                _counts_distinct(other_select) != _counts_distinct(node)
            ):
                continue
            if not self._can_mix_percentile_values and any(
                not _match(x, y) for x in _percentile_values(other_select) for y in _percentile_values(node)
            ):
                continue
            self._cte_alias_to_select[other_cte_alias] = dataclasses.replace(
                other_select.with_select_columns(columns),
                _description=f"{other_select.description}\n{node.description}",
            )
            return _StepColumns(other_cte_alias, column_names)
        return None

    @override
    def visit_cte_node(self, node: SqlCteNode) -> SqlPlanNode:
        new_node = node.select_statement.accept(self)
        select_node = new_node.as_select_node
        if select_node is not None:
            step_columns = self._find_copied_cte(node.cte_alias, select_node) or self._find_shared_cte(
                node.cte_alias, select_node
            )
            if step_columns is not None:
                self._cte_alias_to_fixed_names[step_columns.cte_alias] |= self._cte_alias_to_fixed_names[node.cte_alias]
                self._cte_alias_to_step_columns[node.cte_alias] = step_columns
                return node
        self._cte_alias_to_select[node.cte_alias] = new_node
        return node

    @override
    def visit_select_statement_node(self, node: SqlSelectStatementNode) -> SqlPlanNode:
        """Read from the CTEs that are left. Sources get the same alias in each SELECT, so that SELECTs can match."""
        for cte in node.cte_sources:
            cte.accept(self)

        sources = (
            (node.from_source_alias, node.from_source),
            *((join.right_source_alias, join.right_source) for join in node.join_descs),
        )
        new_sources = []
        old_to_new_source: dict[str, tuple[str, Mapping[str, str]]] = {}
        for i, (old_alias, source) in enumerate(sources):
            table = source.as_sql_table_node
            step_columns = self._cte_alias_to_step_columns.get(table.sql_table.sql) if table else None
            if step_columns is not None:
                source = SqlTableNode.create(SqlTable(schema_name=None, table_name=step_columns.cte_alias))
            new_sources.append(source.accept(self))
            old_to_new_source[old_alias] = (f"source_{i}", step_columns.column_names if step_columns else {})

        def rewrite(expr: SqlExpressionNode) -> SqlExpressionNode:
            replacements: dict[SqlColumnReference, SqlExpressionNode] = {}
            for reference in expr.lineage.column_reference_exprs:
                col_ref = reference.col_ref
                if col_ref.table_alias in old_to_new_source:
                    alias, column_names = old_to_new_source[col_ref.table_alias]
                    replacements[col_ref] = SqlColumnReferenceExpression.from_column_reference(
                        alias, column_names.get(col_ref.column_name, col_ref.column_name)
                    )
            # Names in raw SQL stay valid, as those columns keep their names.
            return expr.rewrite(SqlColumnReplacements(replacements, only_table_aliases=True))

        return SqlSelectStatementNode.create(
            description=node.description,
            select_columns=tuple(dataclasses.replace(x, expr=rewrite(x.expr)) for x in node.select_columns),
            from_source=new_sources[0],
            from_source_alias="source_0",
            cte_sources=tuple(SqlCteNode.create(x, cte_alias=alias) for alias, x in self._cte_alias_to_select.items())
            if node.cte_sources
            else (),
            join_descs=tuple(
                SqlJoinDescription(
                    right_source=source,
                    right_source_alias=f"source_{i}",
                    join_type=join.join_type,
                    on_condition=rewrite(join.on_condition) if join.on_condition else None,
                )
                for i, (join, source) in enumerate(zip(node.join_descs, new_sources[1:]), start=1)
            ),
            group_bys=tuple(dataclasses.replace(x, expr=rewrite(x.expr)) for x in node.group_bys),
            order_bys=tuple(dataclasses.replace(x, expr=rewrite(x.expr)) for x in node.order_bys),
            where=rewrite(node.where) if node.where else None,
            limit=node.limit,
            distinct=node.distinct,
        )

    @override
    def visit_table_node(self, node: SqlTableNode) -> SqlPlanNode:
        return node

    @override
    def visit_query_from_clause_node(self, node: SqlSelectTextNode) -> SqlPlanNode:
        return node


class SqlSharedStepOptimizer(SqlPlanOptimizer):
    """Computes a step once if several steps aggregate the same rows in the same way.

    This requires a query where the steps are CTEs of the outermost SELECT, which is what `SqlReadableNameOptimizer`
    returns. It also removes a CTE that only returns columns of another one.

    e.g. from

    WITH trips_by_day AS (SELECT day, SUM(trips) AS trips FROM rides GROUP BY day)
    , fare_by_day AS (SELECT day, AVG(fare) AS fare FROM rides GROUP BY day)

    to

    WITH trips_by_day AS (SELECT day, SUM(trips) AS trips, AVG(fare) AS fare FROM rides GROUP BY day)
    """

    def __init__(self, next_optimizers: tuple[SqlPlanOptimizer, ...], can_mix_percentile_values: bool = True) -> None:
        """Initializer.

        Args:
            next_optimizers: Applied to the result if there were steps to share.
            can_mix_percentile_values: See `SqlEngineFeatures`.
        """
        self._can_mix_percentile_values = can_mix_percentile_values
        self._next_optimizers = next_optimizers

    @override
    def optimize(self, node: SqlPlanNode) -> SqlPlanNode:
        selects = tuple(selects_in_query(node))
        if any(select.cte_sources for select in selects[1:]):
            return node
        visitor = _SharedStepVisitor(selects, self._can_mix_percentile_values)
        new_node = node.accept(visitor)
        if not visitor.found_shared_step:
            return node
        for optimizer in self._next_optimizers:
            new_node = optimizer.optimize(new_node)
        return new_node
