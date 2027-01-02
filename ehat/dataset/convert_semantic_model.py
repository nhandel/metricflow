from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from ehat_semantics.aggregation_properties import AggregationState
from ehat_semantics.dag.id_prefix import DynamicIdPrefix, StaticIdPrefix
from ehat_semantics.dag.sequential_id import SequentialIdGenerator
from ehat_semantics.instances import (
    DimensionInstance,
    EntityInstance,
    InstanceSet,
    MetadataInstance,
    SimpleMetricInputInstance,
    TimeDimensionInstance,
)
from ehat_semantics.model.semantic_manifest_lookup import SemanticManifestLookup
from ehat_semantics.model.semantics.semantic_model_helper import SemanticModelHelper
from ehat_semantics.semantic_graph.lookups.simple_metric_model_object_lookup import SimpleMetricModelObjectLookup
from ehat_semantics.semantic_graph.model_id import SemanticModelId
from ehat_semantics.specs.column_assoc import ColumnAssociationResolver
from ehat_semantics.specs.dimension_spec import DimensionSpec
from ehat_semantics.specs.entity_spec import EntitySpec
from ehat_semantics.specs.simple_metric_input_spec import SimpleMetricInputSpec
from ehat_semantics.specs.time_dimension_spec import DEFAULT_TIME_GRANULARITY, TimeDimensionSpec
from ehat_semantics.sql.reserved_words import RESERVED_WORDS_AND_USER
from ehat_semantics.sql.sql_exprs import (
    SqlAggregateFunctionExpression,
    SqlCaseExpression,
    SqlCastToDoubleExpression,
    SqlColumnReference,
    SqlColumnReferenceExpression,
    SqlComparison,
    SqlComparisonExpression,
    SqlDateTruncExpression,
    SqlExpressionNode,
    SqlExtractExpression,
    SqlFunction,
    SqlIntegerExpression,
    SqlIsNullExpression,
    SqlLogicalExpression,
    SqlLogicalOperator,
    SqlNullExpression,
    SqlPercentileExpression,
    SqlPercentileExpressionArgument,
    SqlPercentileFunctionType,
    SqlStringExpression,
    SqlWindowFunction,
    SqlWindowFunctionExpression,
    SqlWindowOrderByArgument,
)
from ehat_semantics.sql.sql_join_type import SqlJoinType
from ehat_semantics.sql.sql_table import SqlTable
from ehat_semantics.time.granularity import ExpandedTimeGranularity
from ehat_semantics.time.time_spine_source import TimeSpineSource
from ehat_semantics.toolkit.ehat_logging.lazy_formattable import LazyFormat

from ehat.dataset.semantic_model_adapter import SemanticModelDataSet
from ehat.dataset.sql_dataset import SqlDataSet
from ehat.protocols.sql_engine_features import SqlEngineFeatures
from ehat.sql.sql_plan import (
    SqlSelectColumn,
)
from ehat.sql.sql_select_node import SqlJoinDescription, SqlSelectStatementNode
from ehat.sql.sql_table_node import SqlTableNode
from ehat_semantic_interfaces.aggregated_dimensions import AggregatedDimension, find_row_key
from ehat_semantic_interfaces.enum_extension import assert_values_exhausted
from ehat_semantic_interfaces.protocols.dimension import Dimension, DimensionType
from ehat_semantic_interfaces.protocols.entity import Entity
from ehat_semantic_interfaces.protocols.measure import Measure
from ehat_semantic_interfaces.references import (
    EntityReference,
    SemanticModelElementReference,
    SemanticModelReference,
)
from ehat_semantic_interfaces.transformations.convert_count import ConvertCountMetricToSumRule
from ehat_semantic_interfaces.type_enums import AggregationType
from ehat_semantic_interfaces.type_enums.date_part import DatePart
from ehat_semantic_interfaces.type_enums.time_granularity import TimeGranularity

logger = logging.getLogger(__name__)


# Columns in the SQL for dimensions that are calculated from many rows.
_KEY_COLUMN_NAME = "ehat__key"
_ROW_NUMBER_COLUMN_NAME = "ehat__row_number"

_AGGREGATION_TO_SQL_FUNCTION = {
    AggregationType.ANY: SqlFunction.MAX,
    AggregationType.COUNT: SqlFunction.COUNT,
    AggregationType.COUNT_DISTINCT: SqlFunction.COUNT_DISTINCT,
    AggregationType.SUM: SqlFunction.SUM,
    AggregationType.AVERAGE: SqlFunction.AVERAGE,
    AggregationType.MIN: SqlFunction.MIN,
    AggregationType.MAX: SqlFunction.MAX,
}


def _get_value_column_name(dimension: Dimension) -> str:
    return f"ehat__value_{dimension.name}"


def _next_source_alias(name: str) -> str:
    return SequentialIdGenerator.create_next_id(DynamicIdPrefix(prefix=f"{name}_src")).str_value


@dataclass(frozen=True)
class DimensionConversionResult:
    """Helper class for returning the results of converting dimensions from a semantic model."""

    dimension_instances: Sequence[DimensionInstance]
    time_dimension_instances: Sequence[TimeDimensionInstance]
    select_columns: Sequence[SqlSelectColumn]


class SemanticModelToDataSetConverter:
    """Converts a semantic model in the model to a data set that can be used with the dataflow plan builder.

    Entity links generally refer to the entities used to join the simple-metric source to the dimension source. For
    example, the dimension name "user_id__device_id__platform" has entity links "user_id" and "device_id" and would
    mean that the simple-metric source was joined by "user_id" to an intermediate source, and then it was joined by
    "device_id" to the source containing the "platform" dimension.
    """

    # Regex for inferring whether an expression for an element is a column reference.
    _SQL_IDENTIFIER_REGEX = re.compile("^[a-zA-Z_][a-zA-Z_0-9]*$")

    def __init__(  # noqa: D107
        self,
        column_association_resolver: ColumnAssociationResolver,
        manifest_lookup: SemanticManifestLookup,
        engine_features: SqlEngineFeatures = SqlEngineFeatures(),
    ) -> None:
        self._column_association_resolver = column_association_resolver
        self._manifest_lookup = manifest_lookup
        self._engine_features = engine_features
        self._manifest_object_lookup = manifest_lookup.manifest_object_lookup

    def _create_dimension_instance(
        self,
        semantic_model_name: str,
        dimension: Dimension,
        entity_links: Tuple[EntityReference, ...],
    ) -> DimensionInstance:
        """Create a dimension instance from the dimension object in the model."""
        dimension_spec = DimensionSpec(
            element_name=dimension.reference.element_name,
            entity_links=entity_links,
        )
        return DimensionInstance(
            associated_columns=(self._column_association_resolver.resolve_spec(dimension_spec),),
            spec=dimension_spec,
            defined_from=(
                SemanticModelElementReference(
                    semantic_model_name=semantic_model_name,
                    element_name=dimension.reference.element_name,
                ),
            ),
        )

    def _create_time_dimension_instance(
        self,
        element_name: str,
        entity_links: Tuple[EntityReference, ...],
        time_granularity: Optional[ExpandedTimeGranularity] = None,
        date_part: Optional[DatePart] = None,
        semantic_model_name: Optional[str] = None,
    ) -> TimeDimensionInstance:
        """Create a time dimension instance from the dimension object from a semantic model in the model."""
        time_dimension_spec = TimeDimensionSpec(
            element_name=element_name,
            entity_links=entity_links,
            time_granularity=time_granularity,
            date_part=date_part,
        )

        return TimeDimensionInstance(
            associated_columns=(self._column_association_resolver.resolve_spec(time_dimension_spec),),
            spec=time_dimension_spec,
            defined_from=(
                (
                    SemanticModelElementReference(
                        semantic_model_name=semantic_model_name,
                        element_name=element_name,
                    ),
                )
                if semantic_model_name
                else ()
            ),
        )

    def _create_entity_instance(
        self,
        semantic_model_name: str,
        entity: Entity,
        entity_links: Tuple[EntityReference, ...],
    ) -> EntityInstance:
        """Create an entity instance from the entity object from a semantic modelin the model."""
        entity_spec = EntitySpec(
            element_name=entity.reference.element_name,
            entity_links=entity_links,
        )
        return EntityInstance(
            associated_columns=(self._column_association_resolver.resolve_spec(entity_spec),),
            spec=entity_spec,
            defined_from=(
                SemanticModelElementReference(
                    semantic_model_name=semantic_model_name,
                    element_name=entity.reference.element_name,
                ),
            ),
        )

    @staticmethod
    def _make_element_sql_expr(
        table_alias: str, element_name: str, element_expr: Optional[str] = None
    ) -> SqlExpressionNode:
        """Create an expression that can be used for reading the element from the semantic model's SQL."""
        if element_expr:
            if SemanticModelToDataSetConverter._SQL_IDENTIFIER_REGEX.match(
                element_expr
            ) and element_expr.upper() not in (
                "TRUE",
                "FALSE",
                "NULL",
            ):
                return SqlColumnReferenceExpression.create(
                    SqlColumnReference(
                        table_alias=table_alias,
                        column_name=element_expr,
                    )
                )
            count_match = ConvertCountMetricToSumRule.COUNT_CONVERSION_RE.match(element_expr)
            if count_match and count_match[1].lower() not in RESERVED_WORDS_AND_USER:
                return SqlStringExpression.create(
                    sql_expr=element_expr,
                    is_row_level=True,
                    text_around_columns=(element_expr[: count_match.start(1)], element_expr[count_match.end(1) :]),
                    columns=(
                        SqlColumnReferenceExpression.create(
                            SqlColumnReference(table_alias=table_alias, column_name=count_match[1]),
                            should_render_table_alias=False,
                        ),
                    ),
                )
            # Model elements are inputs at the source row grain. Metric aggregation happens above this projection.
            return SqlStringExpression.create(sql_expr=element_expr, is_row_level=True)

        return SqlColumnReferenceExpression.create(
            SqlColumnReference(
                table_alias=table_alias,
                column_name=element_name,
            )
        )

    def _convert_simple_metric_inputs(
        self,
        model_lookup: SimpleMetricModelObjectLookup,
        table_alias: str,
    ) -> Tuple[Sequence[SimpleMetricInputInstance], Sequence[SqlSelectColumn]]:
        # Convert the simple metrics associated with the given model.
        simple_metric_instances = []
        select_columns = []
        for (
            aggregation_configuration,
            simple_metric_inputs,
        ) in model_lookup.aggregation_configuration_to_simple_metric_inputs.items():
            for simple_metric_input in simple_metric_inputs:
                spec = SimpleMetricInputSpec(
                    element_name=simple_metric_input.name,
                    fill_nulls_with=None,
                )
                instance = SimpleMetricInputInstance(
                    associated_columns=(self._column_association_resolver.resolve_spec(spec),),
                    spec=spec,
                    defined_from=(
                        SemanticModelElementReference(
                            semantic_model_name=model_lookup.model_id.model_name,
                            element_name=simple_metric_input.name,
                        ),
                    ),
                    aggregation_state=AggregationState.NON_AGGREGATED,
                )
                simple_metric_instances.append(instance)
                select_columns.append(
                    SqlSelectColumn(
                        expr=SemanticModelToDataSetConverter._make_element_sql_expr(
                            table_alias=table_alias,
                            element_name=simple_metric_input.name,
                            element_expr=simple_metric_input.expr,
                        ),
                        column_alias=instance.associated_column.column_name,
                    )
                )

        return simple_metric_instances, select_columns

    def _convert_row_columns(
        self, model_lookup: SimpleMetricModelObjectLookup, table_alias: str
    ) -> Tuple[Sequence[MetadataInstance], Sequence[SqlSelectColumn]]:
        """Return the columns that say which rows the metrics use, e.g. for the `where` of a measure. See `RowColumn`."""
        row_columns = tuple(
            dict.fromkeys(
                row_column
                for simple_metric_inputs in model_lookup.aggregation_configuration_to_simple_metric_inputs.values()
                for simple_metric_input in simple_metric_inputs
                for row_column in (
                    simple_metric_input.where,
                    simple_metric_input.order_by,
                    simple_metric_input.row_key,
                )
                if row_column is not None
            )
        )
        instances = tuple(
            MetadataInstance(
                associated_columns=(self._column_association_resolver.resolve_spec(row_column.spec),),
                spec=row_column.spec,
            )
            for row_column in row_columns
        )
        return instances, tuple(
            SqlSelectColumn(
                expr=self._make_element_sql_expr(table_alias, row_column.sql, row_column.sql),
                column_alias=instance.associated_column.column_name,
            )
            for row_column, instance in zip(row_columns, instances)
        )

    def _convert_dimensions(
        self,
        semantic_model_name: str,
        dimensions: Sequence[Dimension],
        entity_links: Tuple[EntityReference, ...],
        table_alias: str,
    ) -> DimensionConversionResult:
        dimension_instances: List[DimensionInstance] = []
        time_dimension_instances: List[TimeDimensionInstance] = []
        select_columns: List[SqlSelectColumn] = []

        for dimension in dimensions or []:
            conversion_result = self._convert_dimension(
                semantic_model_name=semantic_model_name,
                dimension=dimension,
                entity_links=entity_links,
                dimension_select_expr=SemanticModelToDataSetConverter._make_element_sql_expr(
                    table_alias=table_alias,
                    element_name=dimension.reference.element_name,
                    element_expr=dimension.expr,
                ),
            )
            dimension_instances.extend(conversion_result.dimension_instances)
            time_dimension_instances.extend(conversion_result.time_dimension_instances)
            select_columns.extend(conversion_result.select_columns)

        return DimensionConversionResult(
            dimension_instances=dimension_instances,
            time_dimension_instances=time_dimension_instances,
            select_columns=select_columns,
        )

    def _convert_dimension(
        self,
        semantic_model_name: str,
        dimension: Dimension,
        entity_links: Tuple[EntityReference, ...],
        dimension_select_expr: SqlExpressionNode,
    ) -> DimensionConversionResult:
        if dimension.type is DimensionType.CATEGORICAL:
            dimension_instance = self._create_dimension_instance(
                semantic_model_name=semantic_model_name,
                dimension=dimension,
                entity_links=entity_links,
            )
            return DimensionConversionResult(
                dimension_instances=(dimension_instance,),
                time_dimension_instances=(),
                select_columns=(
                    SqlSelectColumn(
                        expr=dimension_select_expr,
                        column_alias=dimension_instance.associated_column.column_name,
                    ),
                ),
            )
        elif dimension.type is DimensionType.TIME:
            time_dimension_instances, select_columns = self._convert_time_dimension(
                dimension_select_expr=dimension_select_expr,
                dimension=dimension,
                semantic_model_name=semantic_model_name,
                entity_links=entity_links,
            )
            return DimensionConversionResult(
                dimension_instances=(),
                time_dimension_instances=time_dimension_instances,
                select_columns=select_columns,
            )
        else:
            assert_values_exhausted(dimension.type)

    def _convert_time_dimension(
        self,
        dimension_select_expr: SqlExpressionNode,
        dimension: Dimension,
        semantic_model_name: str,
        entity_links: Tuple[EntityReference, ...],
    ) -> Tuple[List[TimeDimensionInstance], List[SqlSelectColumn]]:
        """Converts Dimension objects with type TIME into the relevant DataSet columns.

        Time dimensions require special handling that includes adding additional instances
        and select column statements for each granularity and date part
        """
        time_dimension_instances: List[TimeDimensionInstance] = []
        select_columns: List[SqlSelectColumn] = []

        defined_time_granularity = DEFAULT_TIME_GRANULARITY
        if dimension.type_params and dimension.type_params.time_granularity:
            defined_time_granularity = dimension.type_params.time_granularity

        time_dimension_instance = self._create_time_dimension_instance(
            semantic_model_name=semantic_model_name,
            element_name=dimension.reference.element_name,
            entity_links=entity_links,
            time_granularity=ExpandedTimeGranularity.from_time_granularity(defined_time_granularity),
        )
        time_dimension_instances.append(time_dimension_instance)

        # Until we support minimal granularities, we cannot truncate for
        # any time dimension used as part of a validity window, since a validity window might
        # be stored in seconds while we would truncate to daily.
        if dimension.validity_params:
            select_columns.append(
                SqlSelectColumn(
                    expr=dimension_select_expr,
                    column_alias=time_dimension_instance.associated_column.column_name,
                )
            )
        else:
            select_columns.append(
                self._build_column_for_standard_time_granularity(
                    time_granularity=defined_time_granularity,
                    expr=dimension_select_expr,
                    column_alias=time_dimension_instance.associated_column.column_name,
                )
            )

        new_instances, new_columns = self._build_time_dimension_instances_and_columns(
            semantic_model_name=semantic_model_name,
            defined_time_granularity=defined_time_granularity,
            element_name=dimension.reference.element_name,
            entity_links=entity_links,
            dimension_select_expr=dimension_select_expr,
        )
        time_dimension_instances.extend(new_instances)
        select_columns.extend(new_columns)
        return (time_dimension_instances, select_columns)

    def _build_time_dimension_instances_and_columns(
        self,
        defined_time_granularity: TimeGranularity,
        element_name: str,
        entity_links: Tuple[EntityReference, ...],
        dimension_select_expr: SqlExpressionNode,
        semantic_model_name: Optional[str] = None,
    ) -> Tuple[List[TimeDimensionInstance], List[SqlSelectColumn]]:
        time_dimension_instances: List[TimeDimensionInstance] = []
        select_columns: List[SqlSelectColumn] = []
        # Add time dimensions with a larger granularity for ease in query resolution
        for time_granularity in TimeGranularity:
            if time_granularity.to_int() > defined_time_granularity.to_int():
                time_dimension_instance = self._create_time_dimension_instance(
                    semantic_model_name=semantic_model_name,
                    element_name=element_name,
                    entity_links=entity_links,
                    time_granularity=ExpandedTimeGranularity.from_time_granularity(time_granularity),
                )
                time_dimension_instances.append(time_dimension_instance)

                select_columns.append(
                    self._build_column_for_standard_time_granularity(
                        time_granularity=time_granularity,
                        expr=dimension_select_expr,
                        column_alias=time_dimension_instance.associated_column.column_name,
                    )
                )

        # Add all date part options for easy query resolution
        for date_part in DatePart:
            if date_part.to_int() >= defined_time_granularity.to_int():
                time_dimension_instance = self._create_time_dimension_instance(
                    semantic_model_name=semantic_model_name,
                    element_name=element_name,
                    entity_links=entity_links,
                    date_part=date_part,
                )
                time_dimension_instances.append(time_dimension_instance)

                select_columns.append(
                    SqlSelectColumn(
                        expr=SqlExtractExpression.create(date_part=date_part, arg=dimension_select_expr),
                        column_alias=time_dimension_instance.associated_column.column_name,
                    )
                )

        return (time_dimension_instances, select_columns)

    def _build_column_for_standard_time_granularity(
        self, time_granularity: TimeGranularity, expr: SqlExpressionNode, column_alias: str
    ) -> SqlSelectColumn:
        return SqlSelectColumn(
            expr=SqlDateTruncExpression.create(time_granularity=time_granularity, arg=expr), column_alias=column_alias
        )

    def _create_entity_instances(
        self,
        semantic_model_name: str,
        entities: Sequence[Entity],
        entity_links: Tuple[EntityReference, ...],
        table_alias: str,
    ) -> Tuple[Sequence[EntityInstance], Sequence[SqlSelectColumn]]:
        entity_instances = []
        select_columns = []
        for entity in entities or []:
            # We don't want to create something like user_id__user_id, so skip if the link is the same as the
            # entity.
            if len(entity_links) == 1 and entity.reference == entity_links[0]:
                continue

            entity_instance = self._create_entity_instance(
                semantic_model_name=semantic_model_name,
                entity=entity,
                entity_links=entity_links,
            )

            entity_instances.append(entity_instance)
            select_columns.append(
                SqlSelectColumn(
                    expr=SemanticModelToDataSetConverter._make_element_sql_expr(
                        table_alias=table_alias,
                        element_name=entity.name,
                        element_expr=entity.expr,
                    ),
                    column_alias=entity_instance.associated_column.column_name,
                )
            )
        return entity_instances, select_columns

    def join_aggregated_dimension(
        self,
        aggregated_dimension: AggregatedDimension,
        key_expr: SqlExpressionNode,
        entity_links: Tuple[EntityReference, ...],
    ) -> Tuple[SqlJoinDescription, DimensionConversionResult]:
        """Return the join for a dimension that is calculated from many rows, and its column.

        e.g. for items and `is_gift` with `{measure: gift_tags, entity: order}` in `tags`:

            LEFT OUTER JOIN (<the value for each order>) is_gift_src_5
            ON subq_2.order = is_gift_src_5.ehat__key
        """
        dimension = aggregated_dimension.dimension
        join_alias = _next_source_alias(dimension.name)
        joined_key_expr = SqlColumnReferenceExpression.from_column_reference(join_alias, _KEY_COLUMN_NAME)
        value_expr = self._make_value_sql_expr(
            aggregated_dimension.measure.agg,
            value_expr=SqlColumnReferenceExpression.from_column_reference(
                join_alias, _get_value_column_name(dimension)
            ),
            key_expr=key_expr,
            joined_key_expr=joined_key_expr,
        )
        return (
            SqlJoinDescription(
                right_source=self.select_value_for_each_entity(aggregated_dimension),
                right_source_alias=join_alias,
                join_type=SqlJoinType.LEFT_OUTER,
                on_condition=SqlComparisonExpression.create(
                    left_expr=key_expr, comparison=SqlComparison.EQUALS, right_expr=joined_key_expr
                ),
            ),
            self._convert_dimension(
                semantic_model_name=aggregated_dimension.semantic_model.name,
                dimension=dimension,
                entity_links=entity_links,
                dimension_select_expr=value_expr,
            ),
        )

    @staticmethod
    def _make_value_sql_expr(
        agg: AggregationType,
        value_expr: SqlExpressionNode,
        key_expr: SqlExpressionNode,
        joined_key_expr: SqlExpressionNode,
    ) -> SqlExpressionNode:
        """Return the value of a dimension that is calculated from many rows, also if the join doesn't find a row.

        Without any rows for the entity, a condition isn't true for any of them, and their number or sum is 0. In a row without
        an entity, a condition is false as well, and other values are NULL. A sum of only NULL values is NULL, so this has to
        check the key.
        """
        match agg:
            case AggregationType.ANY:
                return SqlCaseExpression.create(
                    {
                        SqlComparisonExpression.create(
                            value_expr, SqlComparison.EQUALS, SqlIntegerExpression.create(1)
                        ): SqlStringExpression.create("TRUE", used_columns=())
                    },
                    else_expr=SqlStringExpression.create("FALSE", used_columns=()),
                )
            case AggregationType.COUNT | AggregationType.COUNT_DISTINCT | AggregationType.SUM:
                return SqlCaseExpression.create(
                    {
                        SqlIsNullExpression.create(key_expr): SqlNullExpression.create(),
                        SqlIsNullExpression.create(joined_key_expr): SqlIntegerExpression.create(0),
                    },
                    else_expr=value_expr,
                )
            case (
                AggregationType.AVERAGE
                | AggregationType.MEDIAN
                | AggregationType.PERCENTILE
                | AggregationType.MIN
                | AggregationType.MAX
                | AggregationType.MIN_BY
                | AggregationType.MAX_BY
            ):
                return value_expr
            case AggregationType.SUM_BOOLEAN:
                raise RuntimeError(f"`{agg.value}` should have been an error in the validation.")
            case _:
                assert_values_exhausted(agg)

    def select_value_for_each_entity(self, aggregated_dimension: AggregatedDimension) -> SqlSelectStatementNode:
        """Calculate a dimension with a `measure` from the rows in its semantic model.

        The result has a row for each entity that has rows, with the columns `ehat__key` and `ehat__value_<name>`. e.g. for
        `is_gift` with `{measure: gift_tags, entity: order}` in `tags`, where the measure is `{agg: any, expr: tag_name = 'gift'}`:

            SELECT
              tags_src.order_id AS ehat__key
              , MAX(CASE WHEN tag_name = 'gift' THEN 1 ELSE 0 END) AS ehat__value_is_gift
            FROM tags tags_src
            GROUP BY tags_src.order_id

        This reads the table and not the data set of the semantic model, so the SQL in the definition can use all columns.
        """
        agg = aggregated_dimension.measure.agg
        if agg.uses_one_row:
            return self._select_first_rows(aggregated_dimension)
        if agg in (AggregationType.MEDIAN, AggregationType.PERCENTILE):
            return self._select_percentiles(aggregated_dimension)
        return self._select_aggregated_rows(aggregated_dimension)

    def _make_row_sql_expr(self, aggregated_dimension: AggregatedDimension, table_alias: str) -> SqlExpressionNode:
        """Return the value that the measure aggregates, which is `*` to count the rows."""
        measure = aggregated_dimension.measure
        if measure.agg is AggregationType.COUNT and measure.expr is None:
            return SqlStringExpression.create("*", requires_parenthesis=False, used_columns=())
        return self._make_element_sql_expr(table_alias, measure.name, measure.expr)

    def _select_aggregated_rows(self, aggregated_dimension: AggregatedDimension) -> SqlSelectStatementNode:
        """See `select_value_for_each_entity`."""
        semantic_model = aggregated_dimension.semantic_model
        entity = aggregated_dimension.entity
        dimension = aggregated_dimension.dimension
        measure = aggregated_dimension.measure
        alias = _next_source_alias(semantic_model.name)
        row_expr = self._make_row_sql_expr(aggregated_dimension, alias)
        if measure.agg is AggregationType.ANY:
            # Some engines have no `MAX` for a boolean.
            row_expr = SqlCaseExpression.create(
                {row_expr: SqlIntegerExpression.create(1)}, else_expr=SqlIntegerExpression.create(0)
            )
        key_column = SqlSelectColumn(self._make_element_sql_expr(alias, entity.name, entity.expr), _KEY_COLUMN_NAME)
        return SqlSelectStatementNode.create(
            description=f"Calculate '{dimension.name}' From the Rows of '{semantic_model.name}'",
            select_columns=(
                key_column,
                SqlSelectColumn(
                    SqlAggregateFunctionExpression.create(_AGGREGATION_TO_SQL_FUNCTION[measure.agg], (row_expr,)),
                    _get_value_column_name(dimension),
                ),
            ),
            from_source=SqlTableNode.create(SqlTable.from_string(semantic_model.node_relation.relation_name)),
            from_source_alias=alias,
            where=(SqlStringExpression.create(measure.where, is_row_level=True) if measure.where is not None else None),
            group_bys=(key_column,),
        )

    def _select_percentiles(self, aggregated_dimension: AggregatedDimension) -> SqlSelectStatementNode:
        """Similar to `_select_aggregated_rows`, with the exact percentile.

        BigQuery only has that as a window function, which returns the same value in every row of an entity:

            SELECT DISTINCT
              calls_src.station_id AS ehat__key
              , PERCENTILE_CONT(CAST(calls_src.seconds AS FLOAT64), 0.9) OVER (PARTITION BY calls_src.station_id)
                AS ehat__value_p90_seconds
            FROM calls calls_src
            WHERE calls_src.station_id IS NOT NULL
        """
        semantic_model = aggregated_dimension.semantic_model
        entity = aggregated_dimension.entity
        dimension = aggregated_dimension.dimension
        measure = aggregated_dimension.measure
        alias = _next_source_alias(semantic_model.name)
        key_expr = self._make_element_sql_expr(alias, entity.name, entity.expr)
        key_column = SqlSelectColumn(key_expr, _KEY_COLUMN_NAME)
        # In DuckDB, the median of the whole numbers 1 and 2 is 1 for a DECIMAL column.
        row_expr = SqlCastToDoubleExpression.create(self._make_row_sql_expr(aggregated_dimension, alias))
        percentile = 0.5
        if measure.agg is AggregationType.PERCENTILE:
            assert (
                measure.agg_params is not None and measure.agg_params.percentile is not None
            ), "Checked in the validation"
            percentile = measure.agg_params.percentile

        has_group_by = self._engine_features.has_percentile_for_group_by
        percentile_expr: SqlExpressionNode
        if has_group_by:
            percentile_expr = SqlPercentileExpression.create(
                row_expr, SqlPercentileExpressionArgument(percentile, SqlPercentileFunctionType.CONTINUOUS)
            )
        else:
            percentile_expr = SqlWindowFunctionExpression.create(
                sql_function=SqlWindowFunction.PERCENTILE_CONT,
                sql_function_args=(row_expr, SqlStringExpression.create(str(percentile), used_columns=())),
                partition_by_args=(key_expr,),
            )
        return SqlSelectStatementNode.create(
            description=f"Calculate '{dimension.name}' From the Rows of '{semantic_model.name}'",
            select_columns=(key_column, SqlSelectColumn(percentile_expr, _get_value_column_name(dimension))),
            from_source=SqlTableNode.create(SqlTable.from_string(semantic_model.node_relation.relation_name)),
            from_source_alias=alias,
            where=self._make_rows_filter(entity, key_expr, measure),
            group_bys=(key_column,) if has_group_by else (),
            distinct=not has_group_by,
        )

    @staticmethod
    def _make_rows_filter(entity: Entity, key_expr: SqlExpressionNode, measure: Measure) -> SqlExpressionNode:
        """Leave out rows without an entity. They aren't used, and sorting all of them as one group can be too much."""
        where: SqlExpressionNode = SqlStringExpression.create(
            f"{entity.expr or entity.name} IS NOT NULL", text_around_columns=("", " IS NOT NULL"), columns=(key_expr,)
        )
        if measure.where is not None:
            where = SqlLogicalExpression.create(
                SqlLogicalOperator.AND, (where, SqlStringExpression.create(measure.where, is_row_level=True))
            )
        return where

    def _select_first_rows(self, aggregated_dimension: AggregatedDimension) -> SqlSelectStatementNode:
        """Similar to `_select_aggregated_rows`, with the value of one row.

        e.g. for `latest_status` with a measure for `status`, `agg: max_by` and `order_by: shipped_at` in `shipments`:

            SELECT subq_1.ehat__key, subq_1.ehat__value_latest_status
            FROM (
              SELECT
                shipments_src.order_id AS ehat__key
                , shipments_src.status AS ehat__value_latest_status
                , ROW_NUMBER() OVER (
                    PARTITION BY shipments_src.order_id
                    ORDER BY
                      CASE WHEN shipments_src.shipped_at IS NULL THEN 1 ELSE 0 END ASC
                      , shipments_src.shipped_at DESC
                      , shipments_src.shipment_id DESC
                  ) AS ehat__row_number
              FROM shipments shipments_src
              WHERE shipments_src.order_id IS NOT NULL
            ) subq_1
            WHERE subq_1.ehat__row_number = 1

        The `MAX_BY` of a warehouse isn't used, as some skip rows where the value is NULL, and ties can have any result.
        """
        semantic_model = aggregated_dimension.semantic_model
        entity = aggregated_dimension.entity
        dimension = aggregated_dimension.dimension
        measure = aggregated_dimension.measure
        order_by = measure.agg_params.order_by if measure.agg_params is not None else None
        row_key = find_row_key(semantic_model)
        assert order_by is not None and row_key is not None, "Checked in the validation"
        alias = _next_source_alias(semantic_model.name)
        value_column_name = _get_value_column_name(dimension)
        key_expr = self._make_element_sql_expr(alias, entity.name, entity.expr)
        row_number_expr = SqlWindowFunctionExpression.create(
            sql_function=SqlWindowFunction.ROW_NUMBER,
            partition_by_args=(key_expr,),
            order_by_args=SqlWindowOrderByArgument.create_for_one_row(
                measure.agg,
                order_expr=self._make_element_sql_expr(alias, order_by, order_by),
                key_expr=self._make_element_sql_expr(alias, row_key.name, row_key.expr),
            ),
        )
        numbered_node = SqlSelectStatementNode.create(
            description=f"Number the Rows of '{semantic_model.name}'",
            select_columns=(
                SqlSelectColumn(key_expr, _KEY_COLUMN_NAME),
                SqlSelectColumn(self._make_row_sql_expr(aggregated_dimension, alias), value_column_name),
                SqlSelectColumn(row_number_expr, _ROW_NUMBER_COLUMN_NAME),
            ),
            from_source=SqlTableNode.create(SqlTable.from_string(semantic_model.node_relation.relation_name)),
            from_source_alias=alias,
            where=self._make_rows_filter(entity, key_expr, measure),
        )
        numbered_alias = SequentialIdGenerator.create_next_id(StaticIdPrefix.SUB_QUERY).str_value
        return SqlSelectStatementNode.create(
            description=f"Use One Row for '{dimension.name}'",
            select_columns=tuple(
                SqlSelectColumn(SqlColumnReferenceExpression.from_column_reference(numbered_alias, name), name)
                for name in (_KEY_COLUMN_NAME, value_column_name)
            ),
            from_source=numbered_node,
            from_source_alias=numbered_alias,
            where=SqlComparisonExpression.create(
                left_expr=SqlColumnReferenceExpression.from_column_reference(numbered_alias, _ROW_NUMBER_COLUMN_NAME),
                comparison=SqlComparison.EQUALS,
                right_expr=SqlIntegerExpression.create(1),
            ),
        )

    def create_sql_source_data_set(self, model_reference: SemanticModelReference) -> SemanticModelDataSet:
        """Create an SQL source data set from a semantic model in the model."""
        # Gather all instances and columns from all semantic models.
        all_simple_metric_input_instances: List[SimpleMetricInputInstance] = []
        all_dimension_instances: List[DimensionInstance] = []
        all_time_dimension_instances: List[TimeDimensionInstance] = []
        all_entity_instances: List[EntityInstance] = []
        row_column_instances: Sequence[MetadataInstance] = ()

        all_select_columns: List[SqlSelectColumn] = []
        model_name = model_reference.semantic_model_name
        from_source_alias = _next_source_alias(model_name)
        # Handle simple metrics
        model_lookup = self._manifest_object_lookup.model_id_to_simple_metric_model_lookup.get(
            SemanticModelId.get_instance(model_reference.semantic_model_name)
        )

        if model_lookup is not None:
            simple_metric_input_instances, select_columns = self._convert_simple_metric_inputs(
                model_lookup=model_lookup,
                table_alias=from_source_alias,
            )
            all_simple_metric_input_instances.extend(simple_metric_input_instances)
            all_select_columns.extend(select_columns)
            row_column_instances, select_columns = self._convert_row_columns(
                model_lookup=model_lookup, table_alias=from_source_alias
            )
            all_select_columns.extend(select_columns)

        # Group by items in the semantic model can be accessed though a subset of the entities defined in the model.
        possible_entity_links: List[Tuple[EntityReference, ...]] = [
            (),
        ]

        semantic_model = self._manifest_lookup.semantic_model_lookup.get_by_reference(model_reference)
        if semantic_model is None:
            raise RuntimeError(
                LazyFormat("Did not find a semantic model with the given reference", model_reference=model_reference)
            )
        for entity_link in SemanticModelHelper.entity_links_for_local_elements(semantic_model):
            possible_entity_links.append((entity_link,))

        # Handle dimensions
        dimensions = tuple(
            dimension
            for dimension in semantic_model.dimensions
            # Those aren't values of the rows, see `join_aggregated_dimension`.
            if dimension.measure is None
        )
        conversion_results = [
            self._convert_dimensions(
                semantic_model_name=semantic_model.name,
                dimensions=dimensions,
                entity_links=entity_links,
                table_alias=from_source_alias,
            )
            for entity_links in possible_entity_links
        ]

        all_dimension_instances.extend(
            [
                dimension_instance
                for conversion_result in conversion_results
                for dimension_instance in conversion_result.dimension_instances
            ]
        )

        all_time_dimension_instances.extend(
            [
                time_dimension_instance
                for conversion_result in conversion_results
                for time_dimension_instance in conversion_result.time_dimension_instances
            ]
        )

        all_select_columns.extend(
            [
                select_column
                for conversion_result in conversion_results
                for select_column in conversion_result.select_columns
            ]
        )

        # Handle entities
        for entity_links in possible_entity_links:
            entity_instances, select_columns = self._create_entity_instances(
                semantic_model_name=semantic_model.name,
                entities=semantic_model.entities,
                entity_links=entity_links,
                table_alias=from_source_alias,
            )
            all_entity_instances.extend(entity_instances)
            all_select_columns.extend(select_columns)

        # Generate the "from" clause depending on whether it's an SQL query or an SQL table.
        from_source = SqlTableNode.create(sql_table=SqlTable.from_string(semantic_model.node_relation.relation_name))

        select_statement_node = SqlSelectStatementNode.create(
            description=f"Read Elements From Semantic Model '{semantic_model.name}'",
            select_columns=tuple(all_select_columns),
            from_source=from_source,
            from_source_alias=from_source_alias,
        )

        return SemanticModelDataSet(
            semantic_model_reference=SemanticModelReference(semantic_model_name=semantic_model.name),
            instance_set=InstanceSet(
                simple_metric_input_instances=tuple(all_simple_metric_input_instances),
                dimension_instances=tuple(all_dimension_instances),
                time_dimension_instances=tuple(all_time_dimension_instances),
                entity_instances=tuple(all_entity_instances),
                metric_instances=(),
                metadata_instances=tuple(row_column_instances),
            ),
            sql_select_node=select_statement_node,
        )

    def build_time_spine_source_data_set(self, time_spine_source: TimeSpineSource) -> SqlDataSet:
        """Build data set for time spine."""
        from_source_alias = SequentialIdGenerator.create_next_id(StaticIdPrefix.TIME_SPINE_SOURCE).str_value
        base_granularity = time_spine_source.base_granularity
        base_column_name = time_spine_source.base_column

        time_dimension_instances: List[TimeDimensionInstance] = []
        select_columns: List[SqlSelectColumn] = []

        # Build base time dimension instances & columns
        base_time_dimension_instance = self._create_time_dimension_instance(
            element_name=base_column_name,
            entity_links=(),
            time_granularity=ExpandedTimeGranularity.from_time_granularity(base_granularity),
        )
        time_dimension_instances.append(base_time_dimension_instance)
        base_dimension_select_expr = SqlColumnReferenceExpression.from_column_reference(
            table_alias=from_source_alias, column_name=base_column_name
        )
        base_select_column = SqlSelectColumn(
            expr=base_dimension_select_expr, column_alias=base_time_dimension_instance.associated_column.column_name
        )
        select_columns.append(base_select_column)
        new_base_instances, new_base_columns = self._build_time_dimension_instances_and_columns(
            defined_time_granularity=base_granularity,
            element_name=base_column_name,
            entity_links=(),
            dimension_select_expr=base_dimension_select_expr,
        )
        time_dimension_instances.extend(new_base_instances)
        select_columns.extend(new_base_columns)

        # Build custom granularity time dimension instances & columns
        for custom_granularity in time_spine_source.custom_granularities:
            custom_time_dimension_instance = self._create_time_dimension_instance(
                # Use base column name here for ease in building metric_time elements in MetricTimeDimensionTransformNode.
                element_name=base_column_name,
                entity_links=(),
                time_granularity=ExpandedTimeGranularity(
                    name=custom_granularity.name, base_granularity=base_granularity
                ),
            )
            time_dimension_instances.append(custom_time_dimension_instance)
            custom_select_column = SqlSelectColumn(
                expr=SemanticModelToDataSetConverter._make_element_sql_expr(
                    table_alias=from_source_alias, element_name=custom_granularity.parsed_column_name
                ),
                column_alias=custom_time_dimension_instance.associated_column.column_name,
            )
            select_columns.append(custom_select_column)

        return SqlDataSet(
            instance_set=InstanceSet(time_dimension_instances=tuple(time_dimension_instances)),
            sql_select_node=SqlSelectStatementNode.create(
                description=time_spine_source.data_set_description,
                select_columns=tuple(select_columns),
                from_source=SqlTableNode.create(sql_table=time_spine_source.sql_table),
                from_source_alias=from_source_alias,
            ),
        )
