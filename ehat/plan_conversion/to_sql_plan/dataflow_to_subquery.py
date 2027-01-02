from __future__ import annotations

import datetime as dt
import logging
import re
from collections import OrderedDict, defaultdict
from dataclasses import replace
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

from ehat_semantics.aggregation_properties import AggregationState
from ehat_semantics.dag.id_prefix import StaticIdPrefix
from ehat_semantics.dag.sequential_id import SequentialIdGenerator
from ehat_semantics.errors.error_classes import EhatInternalError, SemanticManifestConfigurationError
from ehat_semantics.filters.time_constraint import TimeRangeConstraint
from ehat_semantics.instances import (
    DimensionInstance,
    GroupByMetricInstance,
    InstanceSet,
    InstanceSetTransform,
    MdoInstance,
    MetadataInstance,
    MetricInstance,
    TimeDimensionInstance,
    group_instances_by_type,
)
from ehat_semantics.model.semantic_manifest_lookup import SemanticManifestLookup
from ehat_semantics.naming.linkable_spec_name import DUNDER
from ehat_semantics.specs.column_assoc import ColumnAssociation, ColumnAssociationResolver
from ehat_semantics.specs.dimension_spec import DimensionSpec
from ehat_semantics.specs.entity_spec import EntitySpec
from ehat_semantics.specs.group_by_metric_spec import GroupByMetricSpec
from ehat_semantics.specs.instance_spec import InstanceSpec
from ehat_semantics.specs.metadata_spec import MetadataSpec
from ehat_semantics.specs.metric_spec import MetricSpec
from ehat_semantics.specs.spec_set import InstanceSpecSet
from ehat_semantics.specs.time_dimension_spec import TimeDimensionSpec
from ehat_semantics.specs.where_filter.exists_match import ExistsMatch
from ehat_semantics.specs.where_filter.where_filter_spec import WhereFilterSpec
from ehat_semantics.sql.reserved_words import mark_name_in_filter
from ehat_semantics.sql.sql_exprs import (
    NonPercentileAggregationType,
    SqlAddTimeExpression,
    SqlAggregateFunctionExpression,
    SqlArithmeticExpression,
    SqlArithmeticOperator,
    SqlBetweenExpression,
    SqlCaseExpression,
    SqlColumnReference,
    SqlColumnReferenceExpression,
    SqlColumnReplacements,
    SqlComparison,
    SqlComparisonExpression,
    SqlDateTruncExpression,
    SqlExpressionNode,
    SqlExtractExpression,
    SqlFunction,
    SqlFunctionExpression,
    SqlGenerateUuidExpression,
    SqlIntegerExpression,
    SqlIsNullExpression,
    SqlLogicalExpression,
    SqlLogicalOperator,
    SqlNullExpression,
    SqlRatioComputationExpression,
    SqlStringExpression,
    SqlStringLiteralExpression,
    SqlWindowFunction,
    SqlWindowFunctionExpression,
    SqlWindowOrderByArgument,
)
from ehat_semantics.sql.sql_join_type import SqlJoinType
from ehat_semantics.sql.sql_table import SqlTable
from ehat_semantics.time.granularity import ExpandedTimeGranularity
from ehat_semantics.time.time_constants import ISO8601_PYTHON_FORMAT, ISO8601_PYTHON_TS_FORMAT
from ehat_semantics.time.time_spine_source import TimeSpineSource
from ehat_semantics.toolkit.cache.lru_cache import LruCache
from ehat_semantics.toolkit.collections.ordered_set import FrozenOrderedSet
from ehat_semantics.toolkit.ehat_logging.lazy_formattable import LazyFormat
from ehat_semantics.toolkit.performance_helpers import ExecutionTimer

from ehat.dataflow.dataflow_plan import DataflowPlanNode
from ehat.dataflow.dataflow_plan_visitor import DataflowPlanNodeVisitor
from ehat.dataflow.nodes.add_generated_uuid import AddGeneratedUuidColumnNode
from ehat.dataflow.nodes.aggregate_simple_metric_inputs import AggregateSimpleMetricInputsNode
from ehat.dataflow.nodes.alias_specs import AliasSpecsNode
from ehat.dataflow.nodes.calculate_dimension import CalculateDimensionNode
from ehat.dataflow.nodes.combine_aggregated_outputs import CombineAggregatedOutputsNode
from ehat.dataflow.nodes.compute_conditional_simple_metrics import (
    ComputeConditionalSimpleMetricsNode,
)
from ehat.dataflow.nodes.compute_metrics import ComputeMetricsNode
from ehat.dataflow.nodes.constrain_time import ConstrainTimeRangeNode
from ehat.dataflow.nodes.filter_elements import SelectorNode
from ehat.dataflow.nodes.join_aggregated_dimensions import JoinAggregatedDimensionsNode
from ehat.dataflow.nodes.join_conversion_events import JoinConversionEventsNode
from ehat.dataflow.nodes.join_over_time import JoinOverTimeRangeNode
from ehat.dataflow.nodes.join_to_base import JoinOnEntitiesNode
from ehat.dataflow.nodes.join_to_custom_granularity import JoinToCustomGranularityNode
from ehat.dataflow.nodes.join_to_each import JoinToEachNode
from ehat.dataflow.nodes.join_to_time_spine import JoinToTimeSpineNode
from ehat.dataflow.nodes.metric_time_transform import MetricTimeDimensionTransformNode
from ehat.dataflow.nodes.min_max import MinMaxNode
from ehat.dataflow.nodes.offset_base_grain_by_custom_grain import OffsetBaseGrainByCustomGrainNode
from ehat.dataflow.nodes.offset_custom_granularity import OffsetCustomGranularityNode
from ehat.dataflow.nodes.order_by_limit import OrderByLimitNode
from ehat.dataflow.nodes.read_sql_source import ReadSqlSourceNode
from ehat.dataflow.nodes.semi_additive_join import SemiAdditiveJoinNode
from ehat.dataflow.nodes.where_filter import WhereFilterNode
from ehat.dataflow.nodes.window_reaggregation_node import WindowReaggregationNode
from ehat.dataflow.nodes.write_to_data_table import WriteToResultDataTableNode
from ehat.dataset.convert_semantic_model import DimensionConversionResult, SemanticModelToDataSetConverter
from ehat.dataset.dataset_classes import DataSet
from ehat.dataset.exists_match_sql import ExistsMatchSqlBuilder
from ehat.dataset.sql_dataset import AnnotatedSqlDataSet, SqlDataSet
from ehat.plan_conversion.instance_set_transforms.aggregated_simple_metric_input import (
    CreateAggregatedSimpleMetricInputsTransform,
    create_aggregation_expression,
)
from ehat.plan_conversion.instance_set_transforms.instance_converters import (
    AddGroupByMetric,
    AddMetadata,
    AddMetrics,
    ChangeAssociatedColumns,
    ChangeSimpleMetricInputAggregationState,
    ConvertToMetadata,
    CreateSelectColumnForCombineOutputNode,
    FilterLinkableInstancesWithLeadingLink,
    RemoveMetrics,
    RemoveSimpleMetricInputTransform,
    SelectElementsTransform,
    UpdateSimpleMetricInputFillNullsWith,
)
from ehat.plan_conversion.instance_set_transforms.select_columns import (
    CreateSelectColumnsForInstances,
    create_simple_select_columns_for_instance_sets,
)
from ehat.plan_conversion.select_column_gen import SelectColumnSet
from ehat.plan_conversion.spec_transforms import (
    CreateColumnAssociations,
    CreateSelectCoalescedColumnsForLinkableSpecs,
    SelectOnlyLinkableSpecs,
)
from ehat.plan_conversion.sql_expression_safety import split_at_columns
from ehat.plan_conversion.to_sql_plan.intermediate_metric_column_resolver import IntermediateMetricColumnResolver
from ehat.plan_conversion.to_sql_plan.output_column_orderer import OutputColumnOrderer
from ehat.plan_conversion.to_sql_plan.sql_join_builder import ColumnEqualityDescription, SqlPlanJoinBuilder
from ehat.plan_conversion.to_sql_plan.window_before_aggregation import WindowBeforeAggregationSqlBuilder
from ehat.protocols.sql_engine_features import SqlEngineFeatures
from ehat.sql.column_alias_renamer import ColumnAliasRenamer
from ehat.sql.sql_cte_node import SqlCteNode
from ehat.sql.sql_plan import (
    SqlPlanNode,
    SqlSelectColumn,
)
from ehat.sql.sql_select_node import SqlJoinDescription, SqlOrderByDescription, SqlSelectStatementNode
from ehat.sql.sql_table_node import SqlTableNode
from ehat_semantic_interfaces.enum_extension import assert_values_exhausted
from ehat_semantic_interfaces.implementations.time_spine import PydanticTimeSpineCustomGranularityColumn
from ehat_semantic_interfaces.references import (
    EntityReference,
    MetricModelReference,
    MetricReference,
    SemanticModelElementReference,
    TimeDimensionReference,
)
from ehat_semantic_interfaces.type_enums import (
    AggregationType,
    ConversionCalculationType,
    MetricType,
    PeriodAggregation,
    TimeGranularity,
)
from ehat_semantic_interfaces.validations.unique_valid_name import EhatReservedKeywords

logger = logging.getLogger(__name__)

# The functions that add up values that are already aggregated, in the order of a window.
_AGGREGATION_TYPE_TO_WINDOW_FUNCTION = {
    AggregationType.SUM: SqlWindowFunction.SUM,
    AggregationType.MIN: SqlWindowFunction.MIN,
    AggregationType.MAX: SqlWindowFunction.MAX,
}

DEFAULT_MAX_CACHED_OUTPUT_DATA_SETS = 1000


class DataflowNodeToSqlSubqueryVisitor(DataflowPlanNodeVisitor[SqlDataSet]):
    """Generates a SQL query plan by converting a node's parents to sub-queries.

    TODO: Split classes in this file to separate files.
    """

    def __init__(
        self,
        column_association_resolver: ColumnAssociationResolver,
        semantic_manifest_lookup: SemanticManifestLookup,
        output_column_orderer: Optional[OutputColumnOrderer] = None,
        _retained_output_data_set_cache: Optional[Dict[DataflowPlanNode, SqlDataSet]] = None,
        max_cached_output_data_sets: int = DEFAULT_MAX_CACHED_OUTPUT_DATA_SETS,
        engine_features: SqlEngineFeatures = SqlEngineFeatures(),
    ) -> None:
        """Initializer.

        Args:
            column_association_resolver: controls how columns for instances are generated and used between nested
            queries.
            semantic_manifest_lookup: Self-explanatory.
            output_column_orderer: Controls the order of output columns.
            _retained_output_data_set_cache: Previously pinned data sets to retain when copying the visitor.
            max_cached_output_data_sets: Maximum number of data sets in the LRU cache. Must be positive.
            engine_features: What the engine that runs the SQL can do.
        """
        if max_cached_output_data_sets < 1:
            raise ValueError("max_cached_output_data_sets must be positive")

        self._column_association_resolver = column_association_resolver
        self._semantic_manifest_lookup = semantic_manifest_lookup
        self._metric_lookup = semantic_manifest_lookup.metric_lookup
        self._semantic_model_lookup = semantic_manifest_lookup.semantic_model_lookup
        self._manifest_object_lookup = semantic_manifest_lookup.manifest_object_lookup
        self._time_spine_sources = TimeSpineSource.build_standard_time_spine_sources(
            semantic_manifest_lookup.semantic_manifest
        )
        self._custom_granularity_time_spine_sources = TimeSpineSource.build_custom_time_spine_sources(
            tuple(self._time_spine_sources.values())
        )
        self._retained_output_data_set_cache: Dict[DataflowPlanNode, SqlDataSet] = dict(
            _retained_output_data_set_cache or {}
        )
        self._max_cached_output_data_sets = max_cached_output_data_sets
        self._lru_output_data_set_cache = LruCache[DataflowPlanNode, SqlDataSet](max_cached_output_data_sets)
        self._output_column_orderer = output_column_orderer
        self._engine_features = engine_features

    @property
    def column_association_resolver(self) -> ColumnAssociationResolver:  # noqa: D102
        return self._column_association_resolver

    @property
    def semantic_manifest_lookup(self) -> SemanticManifestLookup:  # noqa: D102
        return self._semantic_manifest_lookup

    def _intermediate_column_resolver(self, instance_set: InstanceSet) -> IntermediateMetricColumnResolver:
        return IntermediateMetricColumnResolver(self._column_association_resolver, instance_set)

    def _next_unique_table_alias(self) -> str:
        """Return the next unique table alias to use in generating queries."""
        return SequentialIdGenerator.create_next_id(StaticIdPrefix.SUB_QUERY).str_value

    def _next_unique_cte_alias(self) -> str:
        """Return the next unique CTE alias to use in generating queries."""
        return SequentialIdGenerator.create_next_id(StaticIdPrefix.CTE).str_value

    def get_output_data_set(self, node: DataflowPlanNode) -> SqlDataSet:
        """Resolve the output data set, copying the SQL node on a cache hit."""
        cached = self._retained_output_data_set_cache.get(node)
        if cached is None:
            cached = self._lru_output_data_set_cache.get(node)
        if cached is not None:
            return cached.with_copied_sql_node()

        result = node.accept(self)
        self._lru_output_data_set_cache.set(node, result)
        return result

    def cache_output_data_sets(self, nodes: Sequence[DataflowPlanNode]) -> None:
        """Pin the output of the given nodes for the lifetime of this visitor."""
        with ExecutionTimer(f"cache_output_data_sets for {len(nodes)} nodes", duration_warning_threshold=5.0):
            for node in nodes:
                if node not in self._retained_output_data_set_cache:
                    cached = self._lru_output_data_set_cache.get(node)
                    self._retained_output_data_set_cache[node] = cached if cached is not None else node.accept(self)

    def copy(self) -> DataflowNodeToSqlSubqueryVisitor:
        """Copy the pinned data sets and cache limit, starting with an empty LRU."""
        return DataflowNodeToSqlSubqueryVisitor(
            column_association_resolver=self._column_association_resolver,
            semantic_manifest_lookup=self._semantic_manifest_lookup,
            output_column_orderer=self._output_column_orderer,
            _retained_output_data_set_cache=self._retained_output_data_set_cache,
            max_cached_output_data_sets=self._max_cached_output_data_sets,
            engine_features=self._engine_features,
        )

    # TODO: replace this with a dataflow plan node for cumulative metrics - SL-3324
    def _make_time_spine_data_set(
        self,
        agg_time_dimension_instances: Tuple[TimeDimensionInstance, ...],
        time_range_constraint: Optional[TimeRangeConstraint] = None,
        time_spine_where_constraints: Sequence[WhereFilterSpec] = (),
    ) -> SqlDataSet:
        """Returns a dataset with a datetime column for each agg_time_dimension granularity requested.

        Column alias will use 'metric_time' or the agg_time_dimension name depending on which the user requested.
        """
        time_spine_table_alias = self._next_unique_table_alias()

        queried_specs = [instance.spec for instance in agg_time_dimension_instances]
        queried_specs_set = set(queried_specs)
        specs_required_for_where_constraints = [
            spec
            for constraint in time_spine_where_constraints
            for spec in constraint.linkable_spec_set.time_dimension_specs
            if spec not in queried_specs_set
        ]
        required_specs = queried_specs + specs_required_for_where_constraints

        time_spine_sources = TimeSpineSource.choose_time_spine_sources(
            required_time_spine_specs=required_specs, time_spine_sources=self._time_spine_sources
        )
        if len(time_spine_sources) != 1:
            raise RuntimeError(
                LazyFormat(
                    "Unexpected number of time spine sources required for query - cumulative metrics should require exactly one.",
                    time_spine_sources=time_spine_sources,
                )
            )
        time_spine_source = time_spine_sources[0]
        time_spine_base_granularity = ExpandedTimeGranularity.from_time_granularity(time_spine_source.base_granularity)

        base_column_expr = SqlColumnReferenceExpression.from_column_reference(
            table_alias=time_spine_table_alias, column_name=time_spine_source.base_column
        )
        select_columns: Tuple[SqlSelectColumn, ...] = ()
        for agg_time_dimension_spec in required_specs:
            column_alias = self._column_association_resolver.resolve_spec(agg_time_dimension_spec).column_name
            agg_time_grain = agg_time_dimension_spec.time_granularity
            # If there is a date_part selected, apply an EXTRACT() to the base column.
            if agg_time_dimension_spec.date_part:
                expr: SqlExpressionNode = SqlExtractExpression.create(
                    date_part=agg_time_dimension_spec.date_part, arg=base_column_expr
                )
            else:
                assert (
                    agg_time_grain is not None
                ), f"No date part or time granularity specified for time dimension spec {agg_time_dimension_spec}"

                # If the requested granularity is the same as the granularity of the spine, do a direct select.
                if agg_time_grain == time_spine_base_granularity:
                    expr = base_column_expr
                # If the granularity is custom, select the appropriate custom granularity column.
                elif agg_time_grain.is_custom_granularity:
                    for custom_granularity in time_spine_source.custom_granularities:
                        expr = SqlColumnReferenceExpression.from_column_reference(
                            table_alias=time_spine_table_alias, column_name=custom_granularity.parsed_column_name
                        )
                # Otherwise, apply the requested standard granularity using a DATE_TRUNC() on the base column.
                else:
                    expr = SqlDateTruncExpression.create(
                        time_granularity=agg_time_grain.base_granularity, arg=base_column_expr
                    )
            select_columns += (SqlSelectColumn(expr=expr, column_alias=column_alias),)

        output_instance_set = InstanceSet(
            time_dimension_instances=tuple(
                [
                    TimeDimensionInstance(
                        defined_from=(
                            SemanticModelElementReference(
                                semantic_model_name=time_spine_source.sql_table.table_name,
                                element_name=spec.element_name,
                            ),
                        ),
                        associated_columns=(self._column_association_resolver.resolve_spec(spec),),
                        spec=spec,
                    )
                    for spec in queried_specs
                ]
            )
        )

        # A group by will be needed to ensure unique rows unless the time spine base grain is included.
        apply_group_by_in_inner_select_node = all(
            spec.time_granularity != time_spine_base_granularity for spec in required_specs
        )
        apply_group_by_in_outer_select_node = apply_group_by_in_inner_select_node is False and all(
            spec.time_granularity != time_spine_base_granularity for spec in queried_specs
        )

        inner_sql_select_node = SqlSelectStatementNode.create(
            description=time_spine_source.data_set_description,
            select_columns=select_columns,
            from_source=SqlTableNode.create(sql_table=time_spine_source.sql_table),
            from_source_alias=time_spine_table_alias,
            group_bys=select_columns if apply_group_by_in_inner_select_node else (),
            where=(
                DataflowNodeToSqlSubqueryVisitor._make_time_range_comparison_expr(
                    table_alias=time_spine_table_alias,
                    column_alias=time_spine_source.base_column,
                    source_granularity=time_spine_source.base_granularity,
                    time_range_constraint=time_range_constraint,
                )
                if time_range_constraint
                else None
            ),
        )

        # Where constraints must be applied in an outer query since they are using an alias (e.g., 'metric_time__day'),
        # and some engines do not support using an alias in the WHERE clause.
        if len(time_spine_where_constraints) == 0:
            return SqlDataSet(instance_set=output_instance_set, sql_select_node=inner_sql_select_node)

        # Build outer query to apply where constraints.
        inner_query_alias = self._next_unique_table_alias()
        complete_outer_where_filter = self._render_where_constraint_expr(
            time_spine_where_constraints, inner_query_alias
        )
        outer_query_output_instance_set = InstanceSet(time_dimension_instances=agg_time_dimension_instances)
        outer_query_select_columns = create_simple_select_columns_for_instance_sets(
            column_resolver=self._column_association_resolver,
            table_alias_to_instance_set=OrderedDict({inner_query_alias: outer_query_output_instance_set}),
        )

        return SqlDataSet(
            instance_set=output_instance_set,
            sql_select_node=SqlSelectStatementNode.create(
                description="Filter Time Spine",
                select_columns=outer_query_select_columns,
                from_source=inner_sql_select_node,
                from_source_alias=inner_query_alias,
                where=complete_outer_where_filter,
                group_bys=outer_query_select_columns if apply_group_by_in_outer_select_node else (),
            ),
        )

    def visit_source_node(self, node: ReadSqlSourceNode) -> SqlDataSet:
        """Generate the SQL to read from the source."""
        return SqlDataSet(
            # This visitor is assumed to create a unique SELECT node for each dataflow node, and since
            # `ReadSqlSourceNode` may be used multiple times in the plan, create a copy of the SELECT.
            # `SqlColumnPrunerOptimizer` relies on this assumption to keep track of what columns are required at each
            # node.
            sql_select_node=node.data_set.checked_sql_select_node.copy(),
            instance_set=node.data_set.instance_set,
        )

    def _select_last_time(self, time_spine_data_set: SqlDataSet, time_spec: TimeDimensionSpec) -> SqlDataSet:
        """Keep the row with the latest `time_spec`, or no rows if there are none.

        This does not use MAX() because ClickHouse returns 1970-01-01 instead of NULL for the MAX() of no rows.
        """
        alias = self._next_unique_table_alias()
        return SqlDataSet(
            instance_set=time_spine_data_set.instance_set,
            sql_select_node=SqlSelectStatementNode.create(
                description="Keep the Last Time",
                select_columns=create_simple_select_columns_for_instance_sets(
                    column_resolver=self._column_association_resolver,
                    table_alias_to_instance_set=OrderedDict({alias: time_spine_data_set.instance_set}),
                ),
                from_source=time_spine_data_set.checked_sql_select_node,
                from_source_alias=alias,
                order_bys=(
                    SqlOrderByDescription(
                        expr=SqlColumnReferenceExpression.from_column_reference(
                            table_alias=alias,
                            column_name=self._column_association_resolver.resolve_spec(time_spec).column_name,
                        ),
                        desc=True,
                    ),
                ),
                limit=1,
            ),
        )

    def _accumulate_simple_metric_inputs(
        self, data_set: SqlDataSet, time_spec: TimeDimensionSpec, all_time_specs: Sequence[TimeDimensionSpec]
    ) -> Tuple[SqlSelectStatementNode, str]:
        """Return the running totals of each group, and the name of the column with the time of the group's next row.

        The running totals of a row are those of its group from `time_spec` until that next time. The inputs must be
        aggregated by time and group, and have aggregation types that can be aggregated again.
        """
        alias = self._next_unique_table_alias()
        group_instances = data_set.instance_set.without_simple_metric_inputs().transform(
            SelectElementsTransform(exclude_specs=InstanceSpecSet(time_dimension_specs=tuple(all_time_specs)))
        )
        group_columns = group_instances.transform(
            CreateSelectColumnsForInstances(alias, self._column_association_resolver)
        ).get_columns()
        time_column = SqlSelectColumn.from_column_reference(
            table_alias=alias, column_name=self._column_association_resolver.resolve_spec(time_spec).column_name
        )
        next_time_column_name = self._column_association_resolver.resolve_spec(
            time_spec.with_window_functions((SqlWindowFunction.LEAD,))
        ).column_name

        def over_earlier_rows(function: SqlWindowFunction, column_name: str, column_alias: str) -> SqlSelectColumn:
            return SqlSelectColumn(
                expr=SqlWindowFunctionExpression.create(
                    sql_function=function,
                    sql_function_args=(SqlColumnReferenceExpression.from_column_reference(alias, column_name),),
                    partition_by_args=tuple(column.expr for column in group_columns),
                    order_by_args=(SqlWindowOrderByArgument(time_column.expr),),
                ),
                column_alias=column_alias,
            )

        running_totals = tuple(
            over_earlier_rows(
                _AGGREGATION_TYPE_TO_WINDOW_FUNCTION[
                    self._manifest_object_lookup.simple_metric_name_to_input[instance.spec.element_name].agg
                ],
                column_name=instance.associated_column.column_name,
                column_alias=instance.associated_column.column_name,
            )
            for instance in data_set.instance_set.simple_metric_input_instances
        )
        next_time = over_earlier_rows(SqlWindowFunction.LEAD, time_column.column_alias, next_time_column_name)
        select_node = SqlSelectStatementNode.create(
            description="Running Totals",
            select_columns=(time_column, *group_columns, *running_totals, next_time),
            from_source=data_set.checked_sql_select_node,
            from_source_alias=alias,
            # Rows without a time aren't in any total. Some engines would order them first.
            where=SqlStringExpression.create(
                sql_expr=f"{time_column.column_alias} IS NOT NULL", used_columns=(time_column.column_alias,)
            ),
        )
        return select_node, next_time_column_name

    def _match_first_times(
        self,
        node: JoinOverTimeRangeNode,
        time_spine_data_set: SqlDataSet,
        source_times_data_set: SqlDataSet,
        time_spec: TimeDimensionSpec,
    ) -> Tuple[SqlSelectStatementNode, str]:
        """Return the times that can have the first value of a period, and the name of a column with the times to add up.

        A period is one combination of the other times in the time spine. Without groups, its first value is at the first
        time that has rows in its time range. With groups, it is at the first time when a group has rows, or at the first
        time of the period if the time range has rows from before the period. An outer join returns both, as the times
        without rows are then a group too.
        """
        assert node.first_times_node is not None
        resolver = self._column_association_resolver
        spine = time_spine_data_set.annotate(alias=self._next_unique_table_alias(), metric_time_spec=time_spec)
        row_times_data_set = self.get_output_data_set(node.first_times_node)
        row_times = row_times_data_set.annotate(alias=self._next_unique_table_alias(), metric_time_spec=time_spec)
        time_column_name = spine.metric_time_column_name
        group_columns = tuple(
            column
            for column in create_simple_select_columns_for_instance_sets(
                resolver, OrderedDict({row_times.alias: row_times_data_set.instance_set})
            )
            if column.column_alias != time_column_name
        )
        period_columns = tuple(
            column
            for column in create_simple_select_columns_for_instance_sets(
                resolver, OrderedDict({spine.alias: time_spine_data_set.instance_set})
            )
            if column.column_alias != time_column_name
        )
        if group_columns:
            # Keep the times without rows apart from the group where all columns are NULL.
            group_columns += (
                SqlSelectColumn(
                    expr=SqlIsNullExpression.create(
                        SqlColumnReferenceExpression.from_column_reference(
                            table_alias=row_times.alias, column_name=time_column_name
                        )
                    ),
                    # Names in a model start with a letter, so this can't be the name of a group.
                    column_alias=resolver.resolve_spec(MetadataSpec(element_name="_has_no_rows")).column_name,
                ),
            )
            join_to_rows = SqlPlanJoinBuilder.make_column_equality_sql_join_description(
                right_source_node=row_times_data_set.checked_sql_select_node,
                left_source_alias=spine.alias,
                right_source_alias=row_times.alias,
                column_equality_descriptions=(
                    ColumnEqualityDescription(left_column_alias=time_column_name, right_column_alias=time_column_name),
                ),
                join_type=SqlJoinType.LEFT_OUTER,
            )
        else:
            join_to_rows = SqlPlanJoinBuilder.make_cumulative_metric_time_range_join_description(
                node=node, metric_data_set=row_times, time_spine_data_set=spine, engine_features=self._engine_features
            )
        first_times_select_node = SqlSelectStatementNode.create(
            description="Find the First Times of Each Period",
            select_columns=(
                SqlSelectColumn(
                    expr=SqlFunctionExpression.build_expression_for_non_percentile_aggregation(
                        aggregation_type=AggregationType.MIN,
                        sql_column_expression=SqlColumnReferenceExpression.from_column_reference(
                            table_alias=spine.alias, column_name=time_column_name
                        ),
                    ),
                    column_alias=time_column_name,
                ),
                *period_columns,
                # Some engines can only group by columns that are selected.
                *group_columns,
            ),
            from_source=time_spine_data_set.checked_sql_select_node,
            from_source_alias=spine.alias,
            join_descs=(join_to_rows,),
            group_bys=(*period_columns, *group_columns),
        )
        if group_columns:
            # Groups can have the same first time.
            alias = self._next_unique_table_alias()
            distinct_columns = create_simple_select_columns_for_instance_sets(
                resolver, OrderedDict({alias: time_spine_data_set.instance_set})
            )
            first_times_select_node = SqlSelectStatementNode.create(
                description="Remove Duplicate Times",
                select_columns=distinct_columns,
                from_source=first_times_select_node,
                from_source_alias=alias,
                group_bys=distinct_columns,
            )
        first_times = SqlDataSet(
            instance_set=time_spine_data_set.instance_set, sql_select_node=first_times_select_node
        ).annotate(alias=self._next_unique_table_alias(), metric_time_spec=time_spec)

        # The pairs of times are already distinct. Grouping them keeps engines from joining the rows by range first,
        # which is slow, because they can't tell how few times there are.
        source_times = source_times_data_set.annotate(alias=self._next_unique_table_alias(), metric_time_spec=time_spec)
        row_time_column_name = resolver.resolve_spec(MetadataSpec(element_name="row_time")).column_name
        select_columns = (
            *create_simple_select_columns_for_instance_sets(
                resolver, OrderedDict({first_times.alias: time_spine_data_set.instance_set})
            ),
            SqlSelectColumn(
                expr=SqlColumnReferenceExpression.from_column_reference(
                    table_alias=source_times.alias, column_name=source_times.metric_time_column_name
                ),
                column_alias=row_time_column_name,
            ),
        )
        return (
            SqlSelectStatementNode.create(
                description="Match the First Times to the Times of Rows",
                select_columns=select_columns,
                from_source=first_times.data_set.checked_sql_select_node,
                from_source_alias=first_times.alias,
                join_descs=(
                    SqlPlanJoinBuilder.make_cumulative_metric_time_range_join_description(
                        node=node,
                        metric_data_set=source_times,
                        time_spine_data_set=first_times,
                        engine_features=self._engine_features,
                    ),
                ),
                group_bys=select_columns,
            ),
            row_time_column_name,
        )

    def visit_join_over_time_range_node(self, node: JoinOverTimeRangeNode) -> SqlDataSet:
        """Generate time range join SQL."""
        table_alias_to_instance_set: OrderedDict[str, InstanceSet] = OrderedDict()
        parent_data_set = self.get_output_data_set(node.parent_node)
        parent_data_set_alias = self._next_unique_table_alias()

        # Assemble time_spine dataset with a column for each agg_time_dimension requested.
        agg_time_dimension_instances = parent_data_set.instances_for_time_dimensions(
            node.queried_agg_time_dimension_specs
        )
        time_spine_data_set_alias = self._next_unique_table_alias()
        time_spine_data_set = self._make_time_spine_data_set(
            agg_time_dimension_instances=agg_time_dimension_instances,
            time_range_constraint=node.time_range_constraint,
            time_spine_where_constraints=node.time_spine_filter_specs,
        )

        # Build the join description.
        source_times_data_set = self.get_output_data_set(node.source_times_node) if node.source_times_node else None
        join_spec = self._choose_instance_for_time_spine_join(
            source_times_data_set.instance_set.time_dimension_instances
            if source_times_data_set is not None
            else agg_time_dimension_instances
        ).spec
        if node.last_time_only:
            time_spine_data_set = self._select_last_time(time_spine_data_set, join_spec)
        time_spine_select_node = time_spine_data_set.checked_sql_select_node
        annotated_parent = parent_data_set.annotate(alias=parent_data_set_alias, metric_time_spec=join_spec)
        annotated_time_spine = time_spine_data_set.annotate(alias=time_spine_data_set_alias, metric_time_spec=join_spec)

        def join_parent_on_time(left_alias: str, left_column_name: str) -> SqlJoinDescription:
            return SqlPlanJoinBuilder.make_column_equality_sql_join_description(
                right_source_node=parent_data_set.checked_sql_select_node,
                left_source_alias=left_alias,
                right_source_alias=parent_data_set_alias,
                column_equality_descriptions=(
                    ColumnEqualityDescription(
                        left_column_alias=left_column_name,
                        right_column_alias=annotated_parent.metric_time_column_name,
                    ),
                ),
                join_type=SqlJoinType.INNER,
            )

        join_descs: Tuple[SqlJoinDescription, ...]
        if node.first_times_node is not None and source_times_data_set is not None:
            time_spine_select_node, row_time_column_name = self._match_first_times(
                node, time_spine_data_set, source_times_data_set, join_spec
            )
            join_descs = (join_parent_on_time(time_spine_data_set_alias, row_time_column_name),)
        elif source_times_data_set is not None:
            source_times = source_times_data_set.annotate(
                alias=self._next_unique_table_alias(), metric_time_spec=join_spec
            )
            join_descs = (
                SqlPlanJoinBuilder.make_cumulative_metric_time_range_join_description(
                    node=node,
                    metric_data_set=source_times,
                    time_spine_data_set=annotated_time_spine,
                    engine_features=self._engine_features,
                ),
                join_parent_on_time(source_times.alias, source_times.metric_time_column_name),
            )
        else:
            join_descs = (
                SqlPlanJoinBuilder.make_cumulative_metric_time_range_join_description(
                    node=node,
                    metric_data_set=annotated_parent,
                    time_spine_data_set=annotated_time_spine,
                    engine_features=self._engine_features,
                ),
            )
        if node.accumulate_first and self._engine_features.can_partition_by_any_type:
            running_totals, next_time_column_name = self._accumulate_simple_metric_inputs(
                parent_data_set, time_spec=join_spec, all_time_specs=node.queried_agg_time_dimension_specs
            )
            (join_to_earlier_rows,) = join_descs
            join_descs = (
                SqlPlanJoinBuilder.make_join_to_current_row(
                    join_to_earlier_rows, running_totals, next_time_column_name, annotated_time_spine
                ),
            )

        # Build select columns, replacing agg_time_dimensions from the parent node with columns from the time spine.
        table_alias_to_instance_set[time_spine_data_set_alias] = time_spine_data_set.instance_set
        table_alias_to_instance_set[parent_data_set_alias] = parent_data_set.instance_set.transform(
            SelectElementsTransform(
                exclude_specs=InstanceSpecSet(time_dimension_specs=node.queried_agg_time_dimension_specs)
            )
        )
        select_columns = create_simple_select_columns_for_instance_sets(
            column_resolver=self._column_association_resolver, table_alias_to_instance_set=table_alias_to_instance_set
        )

        return SqlDataSet(
            instance_set=parent_data_set.instance_set,  # The output instances are the same as the input instances.
            sql_select_node=SqlSelectStatementNode.create(
                description=node.description,
                select_columns=select_columns,
                from_source=time_spine_select_node,
                from_source_alias=time_spine_data_set_alias,
                join_descs=join_descs,
            ),
        )

    def visit_join_on_entities_node(self, node: JoinOnEntitiesNode) -> SqlDataSet:
        """Generates the query that realizes the behavior of the JoinOnEntitiesNode."""
        from_data_set = self.get_output_data_set(node.left_node)
        from_data_set_alias = self._next_unique_table_alias()

        if node.join_targets and node.join_targets[0].join_type is SqlJoinType.SEMI:
            # Existence is a filter. It preserves every left-hand column and its aggregation state.
            (target,) = node.join_targets
            left_node = from_data_set.checked_sql_select_node
            right_node = self.get_output_data_set(target.join_node).checked_sql_select_node
            # A filter can use columns of both sides, so it has to stay in one piece.
            exists_matches = self._get_exists_matches(target.existence_filters)
            right_column_names = {column.column_alias for column in right_node.select_columns}
            left_matches = tuple(
                match
                for match in exists_matches
                if self._column_association_resolver.resolve_spec(match.row_entity).column_name
                not in right_column_names
            )
            right_matches = tuple(match for match in exists_matches if match not in left_matches)
            return SqlDataSet(
                instance_set=from_data_set.instance_set,
                sql_select_node=SqlSelectStatementNode.create(
                    description="Require a matching dimension row",
                    select_columns=from_data_set.instance_set.transform(
                        CreateSelectColumnsForInstances(
                            from_data_set_alias, self._intermediate_column_resolver(from_data_set.instance_set)
                        )
                    ).get_columns(),
                    from_source=self._add_match_columns(left_node, left_matches),
                    from_source_alias=from_data_set_alias,
                    join_descs=(
                        SqlJoinDescription(
                            right_source=self._add_match_columns(right_node, right_matches),
                            right_source_alias=self._next_unique_table_alias(),
                            join_type=target.join_type,
                            on_condition=self._render_where_constraint_expr(
                                target.existence_filters,
                                exists_column_names=tuple(match.column_name for match in exists_matches),
                            ),
                        ),
                    ),
                ),
            )

        # Change the aggregation state for the simple-metric inputs to be partially aggregated if it was previously aggregated
        # since we removed the entities and added the dimensions. The dimensions could have the same value for
        # multiple rows, so we'll need to re-aggregate.
        from_data_set_output_instance_set = from_data_set.instance_set.transform(
            # TODO: is this filter doing anything? seems like no?
            SelectElementsTransform(include_specs=from_data_set.instance_set.spec_set)
        ).transform(
            ChangeSimpleMetricInputAggregationState(
                {
                    AggregationState.NON_AGGREGATED: AggregationState.NON_AGGREGATED,
                    AggregationState.COMPLETE: AggregationState.PARTIAL,
                    AggregationState.PARTIAL: AggregationState.PARTIAL,
                }
            )
        )
        instances_to_build_simple_select_columns_for = OrderedDict(
            {from_data_set_alias: from_data_set_output_instance_set}
        )

        # Build SQL join description, instance set, and select columns for each join target.
        output_instance_set = from_data_set_output_instance_set
        # The columns of joined tables, by whether the table has a validity window, and by how many others have to match.
        joined_columns: List[Tuple[Tuple[bool, int], SqlSelectColumn]] = []
        sql_join_descs: List[SqlJoinDescription] = []
        # After a FULL OUTER JOIN, a row can be missing on the left side, and then the joined table has its ID. Maps the
        # column of an ID to all columns that can have it, e.g. `notes.order` to `notes.order` and `orders.order`.
        left_column_to_equal_columns: Dict[SqlColumnReference, List[SqlExpressionNode]] = {}
        entities_with_unmatched_partition: Set[Optional[EntityReference]] = set()
        semantic_models = self._semantic_model_lookup.model_reference_to_model
        # A table with a validity window has no values for rows without a valid match, so other tables come first. That way,
        # they provide the names that both have, like a partition column.
        # In a FULL OUTER JOIN, the metric of a filter comes last. Its ID can be in any of the other tables, in several rows if
        # they have partitions, and each of those needs the value. e.g. for two titles of a page, from different days.
        # Only the calendar is joined after it, as the rows that are only in the metric's table need the dates too.
        has_metric_in_full_join = any(
            target.join_type is SqlJoinType.FULL_OUTER and target.is_metric for target in node.join_targets
        )
        for join_description in sorted(
            node.join_targets,
            key=lambda target: (
                has_metric_in_full_join and target.join_type is SqlJoinType.CROSS_JOIN,
                has_metric_in_full_join and target.is_metric,
                target.validity_window is not None,
            ),
        ):
            join_on_entity = join_description.join_on_entity
            right_node_to_join = join_description.join_node
            right_data_set: SqlDataSet = self.get_output_data_set(right_node_to_join)
            right_data_set_alias = self._next_unique_table_alias()

            # Build join description.
            annotated_left_data_set = AnnotatedSqlDataSet(data_set=from_data_set, alias=from_data_set_alias)
            annotated_right_data_set = AnnotatedSqlDataSet(data_set=right_data_set, alias=right_data_set_alias)
            sql_join_desc = SqlPlanJoinBuilder.make_base_output_join_description(
                left_data_set=annotated_left_data_set,
                right_data_set=annotated_right_data_set,
                join_description=join_description,
            )
            # If the left table doesn't have a partition of the joined table, e.g. a date, the join isn't on that partition.
            # The values of a metric are for all dates.
            partition_join_count = len(join_description.join_on_partition_dimensions) + len(
                join_description.join_on_partition_time_dimensions
            )
            has_unmatched_partition = not right_data_set.instance_set.group_by_metric_instances and any(
                len(semantic_models[instance.origin_semantic_model_reference.semantic_model_reference].partitions)
                > partition_join_count
                for instance in right_data_set.instance_set.entity_instances
            )
            # Two such tables can have different dates for the same ID, so their rows stay separate.
            can_mix_partitions = has_unmatched_partition and join_on_entity in entities_with_unmatched_partition
            if has_unmatched_partition:
                entities_with_unmatched_partition.add(join_on_entity)
            # Without this, a row that's in two joined tables but not in the left one would be repeated.
            if left_column_to_equal_columns and sql_join_desc.on_condition is not None and not can_mix_partitions:
                sql_join_desc = replace(
                    sql_join_desc,
                    on_condition=sql_join_desc.on_condition.rewrite(
                        self._coalesce_equal_columns(left_column_to_equal_columns)
                    ),
                )
            sql_join_descs.append(sql_join_desc)
            if join_description.join_type is SqlJoinType.FULL_OUTER:
                for equal_columns in SqlPlanJoinBuilder.find_equal_columns(
                    left_data_set=annotated_left_data_set,
                    right_data_set=annotated_right_data_set,
                    join_description=join_description,
                ):
                    # The left table can have the ID under two names, e.g. `order` and `note__order`.
                    left_entity_instances = from_data_set.instance_set.entity_instances
                    joined_entities = {
                        instance.defined_from
                        for instance in left_entity_instances
                        if instance.associated_column.column_name == equal_columns.left_column_alias
                    }
                    left_column_names = (equal_columns.left_column_alias,) + tuple(
                        instance.associated_column.column_name
                        for instance in left_entity_instances
                        if instance.defined_from in joined_entities
                    )
                    for left_column_name in dict.fromkeys(left_column_names):
                        left_column = SqlColumnReference(from_data_set_alias, left_column_name)
                        left_column_to_equal_columns.setdefault(
                            left_column, [SqlColumnReferenceExpression.create(left_column)]
                        ).append(
                            SqlColumnReferenceExpression.from_column_reference(
                                table_alias=right_data_set_alias, column_name=equal_columns.right_column_alias
                            )
                        )

            if join_on_entity:
                # Remove any instances that already have the join_on_entity as the leading link. This will prevent a duplicate
                # entity link when we add it in the next step.
                right_instance_set_filtered = FilterLinkableInstancesWithLeadingLink(join_on_entity).transform(
                    right_data_set.instance_set
                )

                # After the right data set is joined, update the entity links to indicate that joining on the entity was
                # required to reach the spec. If the "country" dimension was joined and "user_id" is the join_on_entity,
                # then the joined data set should have the "user__country" dimension.
                new_instances: Tuple[MdoInstance, ...] = ()
                group_by_metric_specs = right_instance_set_filtered.spec_set.group_by_metric_specs
                any_dimension_specs = self._get_any_dimension_specs(right_data_set.instance_set)
                for original_instance in right_instance_set_filtered.linkable_instances:
                    joined_instance = original_instance.with_entity_prefix(
                        join_on_entity, column_association_resolver=self._column_association_resolver
                    )
                    for new_instance in (
                        joined_instance,
                        *(
                            joined_instance.with_new_spec(
                                new_spec=asked_name.output_spec,
                                column_association_resolver=self._column_association_resolver,
                            )
                            for asked_name in join_description.asked_names
                            if asked_name.input_spec == joined_instance.spec
                        ),
                    ):
                        # Build new select column using the old column name as the expr and the new column name as the alias.
                        select_column = SqlSelectColumn(
                            expr=SqlColumnReferenceExpression.from_column_reference(
                                right_data_set_alias, original_instance.associated_column.column_name
                            ),
                            column_alias=new_instance.associated_column.column_name,
                        )
                        if original_instance.spec in any_dimension_specs:
                            select_column = self._fill_any_dimension_without_row(select_column)
                        if original_instance.spec in group_by_metric_specs:
                            (left_entity_column,) = from_data_set.column_associations_for_entity(join_on_entity)
                            (right_entity_column,) = right_data_set.column_associations_for_entity(
                                join_description.join_node_entity or join_on_entity
                            )
                            select_column = replace(
                                select_column,
                                expr=self._fill_metric_without_rows(
                                    metric_expr=select_column.expr,
                                    metric_reference=MetricReference(original_instance.spec.element_name),
                                    entity_expr=SqlColumnReferenceExpression.from_column_reference(
                                        table_alias=from_data_set_alias, column_name=left_entity_column.column_name
                                    ),
                                    joined_entity_expr=SqlColumnReferenceExpression.from_column_reference(
                                        table_alias=right_data_set_alias, column_name=right_entity_column.column_name
                                    ),
                                ),
                            )
                        new_instances += (new_instance,)
                        joined_columns.append(
                            (
                                (join_description.validity_window is not None, join_description.partition_match_count),
                                select_column,
                            )
                        )
                right_instance_set_after_join = group_instances_by_type(new_instances)
            else:
                right_instance_set_after_join = right_data_set.instance_set
                instances_to_build_simple_select_columns_for[right_data_set_alias] = right_instance_set_after_join

            # If both have the same name, describe the element from the joined table. See the columns below.
            spec_to_instance = {
                instance.spec: instance
                for instance in output_instance_set.as_tuple + right_instance_set_after_join.as_tuple
            }
            output_instance_set = group_instances_by_type(tuple(spec_to_instance.values()))

        # If a table is joined with one that has another partition, neither of them has a value. So for a name that is in
        # several joins, like the partition column of the first table, prefer a join that depends on fewer tables.
        select_columns: Tuple[SqlSelectColumn, ...] = tuple(
            column for _, column in sorted(joined_columns, key=lambda item: item[0])
        )
        select_columns += create_simple_select_columns_for_instance_sets(
            column_resolver=self._column_association_resolver,
            table_alias_to_instance_set=instances_to_build_simple_select_columns_for,
        )
        if left_column_to_equal_columns:
            # Also in the value of a metric that depends on the ID. See `_fill_metric_without_rows`.
            id_replacements = self._coalesce_equal_columns(left_column_to_equal_columns)
            select_columns = tuple(
                SqlSelectColumn(expr=column.expr.rewrite(id_replacements), column_alias=column.column_alias)
                for column in select_columns
            )
        # Multiple tables can provide the same name. Use the first one, as columns from joined tables come before those from
        # the left table. e.g. when joining `accounts` to `riders`, `account__country` is the country in `accounts`, even if
        # `riders` has the `account` entity and a `country` dimension as well.
        name_to_select_column: Dict[str, SqlSelectColumn] = {}
        for select_column in select_columns:
            name_to_select_column.setdefault(select_column.column_alias, select_column)

        return SqlDataSet(
            instance_set=output_instance_set,
            sql_select_node=SqlSelectStatementNode.create(
                description=node.description,
                select_columns=tuple(name_to_select_column.values()),
                from_source=from_data_set.checked_sql_select_node,
                from_source_alias=from_data_set_alias,
                join_descs=tuple(sql_join_descs),
            ),
        )

    @staticmethod
    def _fill_any_dimension_without_row(select_column: SqlSelectColumn) -> SqlSelectColumn:
        """Use false if an outer join doesn't find a row that a dimension with `agg: any` is for.

        An item without an order isn't from a gift order. This is never NULL for a row, so NULL means that there is none.
        """
        return replace(
            select_column,
            expr=SqlAggregateFunctionExpression.create(
                SqlFunction.COALESCE, (select_column.expr, SqlStringExpression.create("FALSE", used_columns=()))
            ),
        )

    def _fill_metric_without_rows(
        self,
        metric_expr: SqlExpressionNode,
        metric_reference: MetricReference,
        entity_expr: SqlExpressionNode,
        joined_entity_expr: SqlExpressionNode,
    ) -> SqlExpressionNode:
        """Return the metric's value for an entity, including for an entity that the metric has no rows for.

        e.g. the number of tags is 0 for an order without tags. It's still NULL in a row without an order, as the metric
        isn't about any entity then. A sum of only NULL values is NULL, so this checks if the join found a row.
        """
        value_without_rows = self._metric_lookup.get_value_without_rows(metric_reference)
        if value_without_rows is None:
            return metric_expr
        when_to_then_exprs: Dict[SqlExpressionNode, SqlExpressionNode] = {
            SqlIsNullExpression.create(entity_expr): SqlNullExpression.create()
        }
        value_expr = SqlIntegerExpression.create(value_without_rows)
        if self._metric_lookup.get_metric(metric_reference).type is MetricType.CONVERSION:
            # The join also finds a row for an entity that only has base events, e.g. visits without a purchase.
            fill_expr = SqlCaseExpression.create(when_to_then_exprs, else_expr=value_expr)
        else:
            when_to_then_exprs[SqlIsNullExpression.create(joined_entity_expr)] = value_expr
            fill_expr = SqlCaseExpression.create(when_to_then_exprs)
        return SqlAggregateFunctionExpression.create(
            sql_function=SqlFunction.COALESCE, sql_function_args=[metric_expr, fill_expr]
        )

    @staticmethod
    def _coalesce_equal_columns(
        column_to_equal_columns: Mapping[SqlColumnReference, Sequence[SqlExpressionNode]],
    ) -> SqlColumnReplacements:
        """Replace each column with the first of its equal columns that has a value."""
        return SqlColumnReplacements(
            {
                column: SqlAggregateFunctionExpression.create(
                    sql_function=SqlFunction.COALESCE, sql_function_args=equal_columns
                )
                for column, equal_columns in column_to_equal_columns.items()
            }
        )

    def _create_select_with_aggregates(
        self,
        description: str,
        select_columns: Sequence[SqlSelectColumn],
        from_source: SqlPlanNode,
        from_source_alias: str,
        group_bys: Sequence[SqlSelectColumn],
        where: Optional[SqlExpressionNode] = None,
    ) -> SqlSelectStatementNode:
        """Create a SELECT that aggregates the inputs of metrics, in a way that the engine can run."""
        select_node = SqlSelectStatementNode.create(
            description=description,
            select_columns=select_columns,
            from_source=from_source,
            from_source_alias=from_source_alias,
            group_bys=tuple(group_bys),
            where=where,
        )
        return WindowBeforeAggregationSqlBuilder(
            select_node, has_percentile_for_group_by=self._engine_features.has_percentile_for_group_by
        ).build()

    def visit_aggregate_simple_metric_inputs_node(self, node: AggregateSimpleMetricInputsNode) -> SqlDataSet:
        """Generates the query that realizes the behavior of `AggregateSimpleMetricInputsNode`.

        This will produce a query that aggregates all simple-metric inputs from a given input semantic model per the
        simple-metric spec

        In the event the input aggregations are applied to simple-metric inputs with aliases set, in case of, e.g.,
        a constraint applied to one instance of the simple metric but not another one, this method will
        apply the rename in the select statement for this node, and propagate that further along via an
        instance set transform to rename the simple-metric inputs.

        Any node operating on the output of this node will need to use the simple-metric aliases instead of
        the simple-metric names as references.

        """
        # Get the data from the parent, and change simple-metric input instances to the aggregated state.
        from_data_set: SqlDataSet = self.get_output_data_set(node.parent_node)
        aggregated_instance_set = from_data_set.instance_set.transform(
            ChangeSimpleMetricInputAggregationState(
                {
                    AggregationState.NON_AGGREGATED: AggregationState.COMPLETE,
                    AggregationState.COMPLETE: AggregationState.COMPLETE,
                    AggregationState.PARTIAL: AggregationState.COMPLETE,
                }
            )
        )
        # Also, the columns should always follow the resolver format.
        aggregated_instance_set = aggregated_instance_set.transform(
            ChangeAssociatedColumns(self._column_association_resolver)
        )

        # These are only for choosing a row, so they aren't a group or a part of the result.
        aggregated_instance_set = replace(aggregated_instance_set, metadata_instances=())

        # Add fill null property to corresponding simple-metric input spec
        aggregated_instance_set = aggregated_instance_set.transform(
            UpdateSimpleMetricInputFillNullsWith(null_fill_value_mapping=node.null_fill_value_mapping)
        )
        from_data_set_alias = self._next_unique_table_alias()

        # Convert the instance set into a set of select column statements with updated aliases
        # Note any simple-metric input with an alias requirement will be recast at this point, and
        # downstream consumers of the resulting node must therefore request aggregated simple-metric inputs
        # by their appropriate aliases
        create_columns_result = aggregated_instance_set.transform(
            CreateAggregatedSimpleMetricInputsTransform(
                table_alias=from_data_set_alias,
                column_resolver=self._column_association_resolver,
                manifest_object_lookup=self._manifest_object_lookup,
            )
        )

        return SqlDataSet(
            instance_set=aggregated_instance_set,
            sql_select_node=self._create_select_with_aggregates(
                description=node.description,
                # This will generate expressions with the appropriate aggregation functions e.g. SUM()
                select_columns=create_columns_result.select_column_set.columns_in_default_order,
                from_source=from_data_set.checked_sql_select_node,
                from_source_alias=from_data_set_alias,
                # This will generate expressions to group by the columns that don't correspond to a simple-metric input instance.
                group_bys=create_columns_result.group_by_column_set.columns_in_default_order,
            ),
        )

    def visit_compute_metrics_node(self, node: ComputeMetricsNode) -> SqlDataSet:
        """Generates the query that realizes the behavior of ComputeMetricsNode."""
        from_data_set: SqlDataSet = self.get_output_data_set(node.parent_node)
        from_data_set_alias = self._next_unique_table_alias()

        # TODO: Check that all simple-metric inputs for the metrics are in the input instance set
        # The desired output instance set has no simple-metric inputs, so create a copy with those removed.
        output_instance_set: InstanceSet = from_data_set.instance_set.transform(RemoveSimpleMetricInputTransform())

        resolver = self._intermediate_column_resolver(output_instance_set)
        output_instance_set = output_instance_set.transform(ChangeAssociatedColumns(resolver))
        output_instance_set = output_instance_set.transform(
            RemoveMetrics(retained_metric_specs=node.passthrough_metric_specs)
        )

        if node.output_group_by_metric_instances:
            assert (
                len(node.metric_specs) == 1 and len(output_instance_set.entity_instances) == 1
            ), "Group by metrics currently only support exactly one metric grouped by exactly one entity."

        non_metric_select_column_set: SelectColumnSet = output_instance_set.transform(
            CreateSelectColumnsForInstances(
                table_alias=from_data_set_alias,
                column_resolver=resolver,
            )
        ).select_column_set

        # Add select columns that would compute the metrics to the select columns.
        metric_select_columns = []
        metric_instances = []
        group_by_metric_instance: Optional[GroupByMetricInstance] = None
        simple_metric_input_element_name_to_instance = {
            instance.spec.element_name: instance
            for instance in from_data_set.instance_set.simple_metric_input_instances
        }
        group_by_aliases = {
            instance.associated_column.column_name for instance in output_instance_set.linkable_instances
        }
        swaps = resolver.metric_name_swaps()
        for metric_spec in node.computed_metric_specs:
            metric = self._metric_lookup.get_metric(metric_spec.reference)

            metric_expr: Optional[SqlExpressionNode] = None
            if metric.type is MetricType.RATIO:
                numerator = metric.type_params.numerator
                denominator = metric.type_params.denominator
                assert (
                    numerator is not None and denominator is not None
                ), "Missing numerator or denominator for ratio metric, this should have been caught in validation!"
                numerator_column_name = self._column_association_resolver.resolve_spec(
                    MetricSpec.from_reference(numerator.post_aggregation_reference)
                ).column_name
                denominator_column_name = self._column_association_resolver.resolve_spec(
                    MetricSpec.from_reference(denominator.post_aggregation_reference)
                ).column_name

                metric_expr = SqlRatioComputationExpression.create(
                    numerator=SqlColumnReferenceExpression.create(
                        SqlColumnReference(
                            table_alias=from_data_set_alias,
                            column_name=numerator_column_name,
                        )
                    ),
                    denominator=SqlColumnReferenceExpression.create(
                        SqlColumnReference(
                            table_alias=from_data_set_alias,
                            column_name=denominator_column_name,
                        )
                    ),
                )
            elif metric.type is MetricType.SIMPLE:
                metric_name = metric_spec.element_name
                simple_metric_input_instance = simple_metric_input_element_name_to_instance.get(metric_name)
                if simple_metric_input_instance is None:
                    raise EhatInternalError(
                        LazyFormat(
                            "Expected a simple metric instance with a element name matching the metric name to be"
                            " present in the input",
                            metric_name=metric_name,
                            input_instance_spec_set=from_data_set.instance_set.spec_set,
                        )
                    )
                metric_expr = self.__make_col_reference_or_coalesce_expr(
                    column_name=simple_metric_input_instance.associated_column.column_name,
                    null_fill_value=metric.type_params.fill_nulls_with,
                    from_data_set_alias=from_data_set_alias,
                )
            elif metric.type is MetricType.CUMULATIVE:
                cumulative_type_params = metric.type_params.cumulative_type_params
                assert cumulative_type_params is not None and cumulative_type_params.metric is not None, LazyFormat(
                    "A cumulative metric should have `cumulative_type_params.metric` set", metric=metric
                )
                metric_expr = self.__make_col_reference_or_coalesce_expr(
                    column_name=cumulative_type_params.metric.name,
                    null_fill_value=metric.type_params.fill_nulls_with,
                    from_data_set_alias=from_data_set_alias,
                )
            elif metric.type is MetricType.DERIVED:
                if metric.type_params.expr is None:
                    raise SemanticManifestConfigurationError(
                        "Derived metrics are required to have an `expr` in their YAML definition."
                    )
                source_columns = from_data_set.checked_sql_select_node.select_columns
                split_formula = split_at_columns(
                    metric.type_params.expr, column_names={column.column_alias for column in source_columns}
                )
                metric_expr = SqlStringExpression.create(
                    sql_expr=metric.type_params.expr,
                    used_columns=tuple(dict.fromkeys(split_formula[1::2])) or None,
                    text_around_columns=split_formula[::2],
                    columns=tuple(
                        SqlColumnReferenceExpression.create(
                            SqlColumnReference(table_alias=from_data_set_alias, column_name=column_name),
                            should_render_table_alias=False,
                        )
                        for column_name in split_formula[1::2]
                    ),
                )
            elif metric.type == MetricType.CONVERSION:
                conversion_type_params = metric.type_params.conversion_type_params
                assert (
                    conversion_type_params
                ), "A conversion metric should have type_params.conversion_type_params defined."
                input_base_metric = conversion_type_params.base_metric
                assert input_base_metric is not None, "A conversion metric must have a base metric."
                input_conversion_metric = conversion_type_params.conversion_metric
                assert input_conversion_metric is not None, "A conversion metric must have a conversion metric."

                base_input_metric_instance = simple_metric_input_element_name_to_instance.get(input_base_metric.name)
                conversion_input_metric_instance = simple_metric_input_element_name_to_instance.get(
                    input_conversion_metric.name
                )
                if conversion_input_metric_instance is None:
                    raise EhatInternalError(
                        LazyFormat(
                            "Missing the conversion input for a conversion metric",
                            input_metric=input_conversion_metric.name,
                            input_instance_spec_set=from_data_set.instance_set.spec_set,
                        )
                    )

                # The combine node applies the fill when opportunities are aggregated.
                # An ungrouped count bypasses that node, including on empty input.
                conversion_expr = self.__make_col_reference_or_coalesce_expr(
                    column_name=conversion_input_metric_instance.associated_column.column_name,
                    null_fill_value=(
                        conversion_input_metric_instance.spec.fill_nulls_with
                        if base_input_metric_instance is None
                        else None
                    ),
                    from_data_set_alias=from_data_set_alias,
                )
                if conversion_type_params.calculation == ConversionCalculationType.CONVERSION_RATE:
                    if base_input_metric_instance is None:
                        raise EhatInternalError(
                            LazyFormat(
                                "Missing the base input for a conversion rate", input_metric=input_base_metric.name
                            )
                        )
                    metric_expr = SqlRatioComputationExpression.create(
                        numerator=conversion_expr,
                        denominator=SqlColumnReferenceExpression.from_column_reference(
                            table_alias=from_data_set_alias,
                            column_name=base_input_metric_instance.associated_column.column_name,
                        ),
                    )
                elif conversion_type_params.calculation == ConversionCalculationType.CONVERSIONS:
                    metric_expr = conversion_expr
            else:
                assert_values_exhausted(metric.type)

            assert metric_expr

            defined_from = MetricModelReference(metric_name=metric_spec.element_name)

            if node.output_group_by_metric_instances:
                entity_spec = output_instance_set.entity_instances[0].spec
                group_by_metric_spec = GroupByMetricSpec(
                    element_name=metric_spec.element_name,
                    entity_links=(),
                    metric_subquery_entity_links=entity_spec.entity_links + (entity_spec.reference,),
                )
                output_column_association = self._column_association_resolver.resolve_spec(group_by_metric_spec)
                group_by_metric_instance = GroupByMetricInstance(
                    associated_columns=(output_column_association,),
                    defined_from=defined_from,
                    spec=group_by_metric_spec,
                )
            else:
                output_column_association = self._column_association_resolver.resolve_spec(metric_spec)
                # Keep any colliding metric separate from its grouping key until the final alias
                # projection, e.g. (geo, __geo) becomes (geo, total) for a derived metric as well.
                if output_column_association.column_name in group_by_aliases:
                    output_column_association = ColumnAssociation(DUNDER + output_column_association.column_name)
                metric_instances.append(
                    MetricInstance(
                        associated_columns=(output_column_association,),
                        defined_from=defined_from,
                        spec=metric_spec,
                    )
                )
            # Use the same temporary names for computed and retained columns. If the input alias,
            # metric and key are all geo, the key already occupies __geo here, so the result uses geo.
            output_name = output_column_association.column_name
            metric_select_columns.append(
                SqlSelectColumn(expr=metric_expr, column_alias=swaps.get(output_name, output_name))
            )

        transform_func: InstanceSetTransform = AddMetrics(metric_instances)
        if group_by_metric_instance:
            transform_func = AddGroupByMetric(group_by_metric_instance)

        output_instance_set = output_instance_set.transform(transform_func)

        # Metric expressions, including raw derived SQL, expect their inputs by metric name.
        # Temporarily exchange the conflicting names (geo key, __geo metric) for this SELECT.
        # Restore the key outside it so ClickHouse cannot capture a reference in the expression.
        source = from_data_set.checked_sql_select_node
        if swaps:
            source = self._swap_column_names(source, swaps)
            columns = tuple(
                SqlSelectColumn.from_column_reference(from_data_set_alias, swaps[column.column_alias])
                if column.column_alias in swaps
                else column
                for column in non_metric_select_column_set.columns_in_default_order
            ) + tuple(metric_select_columns)
        else:
            columns = non_metric_select_column_set.merge(
                SelectColumnSet.create(metric_columns=metric_select_columns)
            ).columns_in_default_order
        result = SqlSelectStatementNode.create(
            description=node.description,
            select_columns=columns,
            from_source=source,
            from_source_alias=from_data_set_alias,
        )
        return SqlDataSet(
            instance_set=output_instance_set,
            sql_select_node=self._swap_column_names(result, swaps) if swaps else result,
        )

    def _swap_column_names(
        self,
        source: SqlSelectStatementNode,
        swaps: Mapping[str, str],
        description: str = "Disambiguate metric and group-by columns",
    ) -> SqlSelectStatementNode:
        source_alias = self._next_unique_table_alias()
        return SqlSelectStatementNode.create(
            description=description,
            select_columns=tuple(
                SqlSelectColumn(
                    expr=column.reference_from(source_alias),
                    column_alias=swaps.get(column.column_alias, column.column_alias),
                )
                for column in source.select_columns
            ),
            from_source=source,
            from_source_alias=source_alias,
        )

    @staticmethod
    def _filter_spec_dedup_key(filter_spec: WhereFilterSpec) -> Tuple[str, Tuple[Tuple[str, Tuple[object, ...]], ...]]:
        """Build an order-independent, type-preserving deduplication key for a `WhereFilterSpec`."""
        sorted_items = sorted(filter_spec.bind_parameters.param_items, key=lambda item: item.key)
        return (
            filter_spec.where_sql,
            tuple(
                (
                    item.key,
                    (
                        item.value.str_value,
                        (type(item.value.int_value), item.value.int_value)
                        if item.value.int_value is not None
                        else None,
                        item.value.float_value,
                        item.value.datetime_value,
                        item.value.date_value,
                        (type(item.value.bool_value), item.value.bool_value)
                        if item.value.bool_value is not None
                        else None,
                    ),
                )
                for item in sorted_items
            ),
        )

    def visit_compute_conditional_simple_metrics_node(self, node: ComputeConditionalSimpleMetricsNode) -> SqlDataSet:
        """Generates a single-pass `SELECT ... AGG(CASE WHEN ... THEN col END) ... GROUP BY ...` query."""
        input_dataset: SqlDataSet = self.get_output_data_set(node.parent_node)

        # Retain the default `__` prefix on simple-metric input intermediate aliases (filters are barred from
        # referencing simple-metric inputs), preventing engines like ClickHouse from resolving an unqualified
        # measure column to a sibling aggregate output alias (e.g. `SUM(__booking_value) AS booking_value`).
        input_column_alias_to_intermediate_column_alias: Dict[str, str] = {}
        used_intermediate_aliases: Dict[str, str] = {}
        spec_to_intermediate_col: Dict[InstanceSpec, str] = {}
        simple_metric_input_name_to_intermediate_col: Dict[str, str] = {}

        for instance in input_dataset.instance_set.as_tuple:
            input_col = instance.associated_column.column_name
            intermediate_col = self._column_association_resolver.resolve_spec(instance.spec).column_name
            existing_target = input_column_alias_to_intermediate_column_alias.get(input_col)
            if existing_target is not None and existing_target != intermediate_col:
                raise EhatInternalError(
                    LazyFormat(
                        "Ambiguous intermediate alias mapping for input column",
                        input_col=input_col,
                        existing_target=existing_target,
                        intermediate_col=intermediate_col,
                    )
                )
            existing_source = used_intermediate_aliases.get(intermediate_col)
            if existing_source is not None and existing_source != input_col:
                raise EhatInternalError(
                    LazyFormat(
                        "Non-injective intermediate alias mapping in ComputeConditionalSimpleMetricsNode",
                        intermediate_col=intermediate_col,
                        existing_source=existing_source,
                        input_col=input_col,
                    )
                )
            input_column_alias_to_intermediate_column_alias[input_col] = intermediate_col
            used_intermediate_aliases[intermediate_col] = input_col
            spec_to_intermediate_col[instance.spec] = intermediate_col

        for smi_instance in input_dataset.instance_set.simple_metric_input_instances:
            simple_metric_input_name_to_intermediate_col[
                smi_instance.spec.element_name
            ] = self._column_association_resolver.resolve_spec(smi_instance.spec).column_name

        # Ensure every select column in the parent SQL statement has an entry for `ColumnAliasRenamer`.
        for select_col in input_dataset.checked_sql_select_node.select_columns:
            if select_col.column_alias not in input_column_alias_to_intermediate_column_alias:
                if select_col.column_alias in used_intermediate_aliases:
                    raise EhatInternalError(
                        LazyFormat(
                            "Extra parent SQL column alias collides with intermediate alias",
                            column_alias=select_col.column_alias,
                        )
                    )
                input_column_alias_to_intermediate_column_alias[select_col.column_alias] = select_col.column_alias
                used_intermediate_aliases[select_col.column_alias] = select_col.column_alias

        inner_query_alias = self._next_unique_table_alias()
        renamed_outer = ColumnAliasRenamer().rename_via_subquery(
            select_statement_node=input_dataset.checked_sql_select_node,
            previous_column_name_to_next_column_name=input_column_alias_to_intermediate_column_alias,
            description=node.description,
            inner_query_alias=inner_query_alias,
        )

        # Build output group-by instances and columns referencing `inner_query_alias`.
        output_non_metric_instance_set = input_dataset.instance_set.transform(
            SelectElementsTransform(node.group_by_specs)
        )
        output_non_metric_instance_set = output_non_metric_instance_set.transform(
            ChangeAssociatedColumns(self._column_association_resolver)
        )
        output_to_input_column_mapping: OrderedDict[str, str] = OrderedDict()
        for inst in output_non_metric_instance_set.as_tuple:
            output_col_name = self._column_association_resolver.resolve_spec(inst.spec).column_name
            output_to_input_column_mapping[output_col_name] = spec_to_intermediate_col[inst.spec]

        group_by_select_column_set = output_non_metric_instance_set.transform(
            CreateSelectColumnsForInstances(
                table_alias=inner_query_alias,
                column_resolver=self._column_association_resolver,
                output_to_input_column_mapping=output_to_input_column_mapping,
            )
        ).select_column_set
        group_by_columns = group_by_select_column_set.columns_in_default_order

        # Apply the shared filters to all rows. If each metric has other filters as well, leave out rows that no metric uses:
        # `WHERE (shared) AND ((filters_1) OR (filters_2) ...)`.
        where_expr = self._render_where_constraint_expr(node.shared_filter_specs, inner_query_alias)
        if all(cond_spec.filter_specs for cond_spec in node.conditional_metric_specs):
            filter_groups = {
                frozenset(self._filter_spec_dedup_key(fs) for fs in cond_spec.filter_specs): cond_spec.filter_specs
                for cond_spec in node.conditional_metric_specs
            }
            any_metric_expr = SqlLogicalExpression.create(
                operator=SqlLogicalOperator.OR,
                args=tuple(
                    group_expr
                    for filter_group in filter_groups.values()
                    if (group_expr := self._render_where_constraint_expr(filter_group, inner_query_alias))
                ),
            )
            where_expr = (
                SqlLogicalExpression.create(operator=SqlLogicalOperator.AND, args=(where_expr, any_metric_expr))
                if where_expr
                else any_metric_expr
            )

        # Build conditional aggregate select columns and output `MetricInstance`s.
        metric_select_columns: List[SqlSelectColumn] = []
        metric_instances: List[MetricInstance] = []
        for cond_spec in node.conditional_metric_specs:
            simple_metric_input = self._manifest_object_lookup.simple_metric_name_to_input[
                cond_spec.simple_metric_input_spec.element_name
            ]
            intermediate_measure_col = simple_metric_input_name_to_intermediate_col[
                cond_spec.simple_metric_input_spec.element_name
            ]
            measure_col_ref = SqlColumnReferenceExpression.create(
                SqlColumnReference(
                    table_alias=inner_query_alias,
                    column_name=intermediate_measure_col,
                )
            )
            if len(cond_spec.filter_specs) > 0:
                cond_expr = self._render_where_constraint_expr(cond_spec.filter_specs, inner_query_alias)
                assert cond_expr is not None, LazyFormat(
                    "Expected non-empty rendered filter expression for conditional metric",
                    cond_spec=cond_spec,
                )
                agg_arg_expr: SqlExpressionNode = SqlCaseExpression.create(
                    when_to_then_exprs={cond_expr: measure_col_ref},
                    else_expr=None,
                )
            else:
                agg_arg_expr = measure_col_ref

            metric_expr: SqlExpressionNode = create_aggregation_expression(simple_metric_input, agg_arg_expr)
            if cond_spec.null_fill_value is not None:
                metric_expr = SqlAggregateFunctionExpression.create(
                    sql_function=SqlFunction.COALESCE,
                    sql_function_args=(metric_expr, SqlIntegerExpression.create(cond_spec.null_fill_value)),
                )

            output_column_association = self._column_association_resolver.resolve_spec(cond_spec.metric_spec)
            metric_instances.append(
                MetricInstance(
                    associated_columns=(output_column_association,),
                    defined_from=MetricModelReference(metric_name=cond_spec.metric_spec.element_name),
                    spec=cond_spec.metric_spec,
                )
            )
            metric_select_columns.append(
                SqlSelectColumn(expr=metric_expr, column_alias=output_column_association.column_name)
            )

        output_instance_set = output_non_metric_instance_set.transform(AddMetrics(metric_instances))
        combined_select_column_set = group_by_select_column_set.merge(
            SelectColumnSet.create(metric_columns=metric_select_columns)
        )

        return SqlDataSet(
            instance_set=output_instance_set,
            sql_select_node=self._create_select_with_aggregates(
                description=node.description,
                select_columns=combined_select_column_set.columns_in_default_order,
                from_source=renamed_outer.from_source,
                from_source_alias=renamed_outer.from_source_alias,
                group_bys=group_by_columns,
                where=where_expr,
            ),
        )

    def __make_col_reference_or_coalesce_expr(
        self, column_name: str, null_fill_value: Optional[int], from_data_set_alias: str
    ) -> SqlExpressionNode:
        # Use a column reference to improve query optimization.
        metric_expr: SqlExpressionNode = SqlColumnReferenceExpression.create(
            SqlColumnReference(table_alias=from_data_set_alias, column_name=column_name)
        )
        # Coalesce nulls to requested integer value, if requested.
        if null_fill_value is not None:
            metric_expr = SqlAggregateFunctionExpression.create(
                sql_function=SqlFunction.COALESCE,
                sql_function_args=[metric_expr, SqlIntegerExpression.create(null_fill_value)],
            )
        return metric_expr

    def visit_order_by_limit_node(self, node: OrderByLimitNode) -> SqlDataSet:  # noqa: D102
        from_data_set: SqlDataSet = self.get_output_data_set(node.parent_node)
        output_instance_set = from_data_set.instance_set
        from_data_set_alias = self._next_unique_table_alias()

        resolver = self._intermediate_column_resolver(output_instance_set)
        output_instance_set = output_instance_set.transform(ChangeAssociatedColumns(resolver))

        order_by_descriptions = []
        for order_by_spec in node.order_by_specs:
            order_by_descriptions.append(
                SqlOrderByDescription(
                    expr=SqlColumnReferenceExpression.create(
                        col_ref=SqlColumnReference(
                            table_alias=from_data_set_alias,
                            column_name=resolver.resolve_spec(order_by_spec.instance_spec).column_name,
                        )
                    ),
                    desc=order_by_spec.descending,
                )
            )

        return SqlDataSet(
            instance_set=output_instance_set,
            sql_select_node=SqlSelectStatementNode.create(
                description=node.description,
                # This creates select expressions for all columns referenced in the instance set.
                select_columns=output_instance_set.transform(
                    CreateSelectColumnsForInstances(from_data_set_alias, resolver)
                ).get_columns(),
                from_source=from_data_set.checked_sql_select_node,
                from_source_alias=from_data_set_alias,
                order_bys=tuple(order_by_descriptions),
                limit=node.limit,
            ),
        )

    def visit_write_to_result_data_table_node(self, node: WriteToResultDataTableNode) -> SqlDataSet:  # noqa: D102
        input_data_set: SqlDataSet = self.get_output_data_set(node.parent_node)
        input_data_set_alias = self._next_unique_table_alias()
        transform_result = input_data_set.instance_set.transform(
            CreateSelectColumnsForInstances(
                table_alias=input_data_set_alias,
                column_resolver=self._column_association_resolver,
            )
        )

        return SqlDataSet(
            instance_set=input_data_set.instance_set,
            sql_select_node=input_data_set.checked_sql_select_node.project_output_columns(
                description=node.description,
                select_columns=transform_result.get_columns(self._output_column_orderer),
                source_alias=input_data_set_alias,
            ),
        )

    def visit_selector_node(self, node: SelectorNode) -> SqlDataSet:
        """Generates the query that realizes the behavior of SelectorNode."""
        from_data_set: SqlDataSet = self.get_output_data_set(node.parent_node)
        output_instance_set = from_data_set.instance_set.transform(SelectElementsTransform(node.include_specs))
        from_data_set_alias = self._next_unique_table_alias()

        resolver = self._intermediate_column_resolver(output_instance_set)
        output_instance_set = output_instance_set.transform(ChangeAssociatedColumns(resolver))

        # This creates select expressions for all columns referenced in the instance set.
        select_columns = output_instance_set.transform(
            CreateSelectColumnsForInstances(from_data_set_alias, resolver)
        ).get_columns()

        # If distinct values requested, group by all select columns.
        group_bys = select_columns if node.distinct else ()
        return SqlDataSet(
            instance_set=output_instance_set,
            sql_select_node=SqlSelectStatementNode.create(
                description=node.description,
                select_columns=select_columns,
                from_source=from_data_set.checked_sql_select_node,
                from_source_alias=from_data_set_alias,
                group_bys=group_bys,
            ),
        )

    def visit_where_constraint_node(self, node: WhereFilterNode) -> SqlDataSet:
        """Adds a `WHERE` clause to the SQL statement from parent / input node."""
        input_dataset: SqlDataSet = self.get_output_data_set(node.parent_node)

        resolver = self._intermediate_column_resolver(input_dataset.instance_set)
        output_instance_set = input_dataset.instance_set.transform(ChangeAssociatedColumns(resolver))
        input_to_filter_alias, filter_to_output_alias = resolver.filter_aliases(output_instance_set)

        # Expose the filter names in a subquery so WHERE can use them before the outer SELECT restores
        # the output names (e.g. SELECT subq.bookings AS __bookings FROM (...) subq WHERE bookings > 0).
        column_alias_renamer = ColumnAliasRenamer()
        inner_query_alias = self._next_unique_table_alias()
        outer_select_node = column_alias_renamer.rename_via_subquery(
            select_statement_node=input_dataset.checked_sql_select_node,
            previous_column_name_to_next_column_name=input_to_filter_alias,
            description="Constrain Output with WHERE",
            inner_query_alias=inner_query_alias,
        )
        row_filters, exists_filters = self._split_filters(node.filter_specs)
        outer_select_node = outer_select_node.with_where_clause(
            self._render_where_constraint_expr(row_filters, inner_query_alias)
        )
        outer_select_node = self._apply_exists_filters(outer_select_node, exists_filters)
        return SqlDataSet(
            instance_set=output_instance_set,
            sql_select_node=column_alias_renamer.rename(
                select_statement_node=outer_select_node,
                previous_column_alias_to_next_column_alias=filter_to_output_alias,
            ),
        )

    @staticmethod
    def _split_filters(
        filter_specs: Sequence[WhereFilterSpec],
    ) -> Tuple[Sequence[WhereFilterSpec], Sequence[WhereFilterSpec]]:
        """Split into filters that only need the columns of a row, and filters with an `EXISTS`."""
        return (
            tuple(filter_spec for filter_spec in filter_specs if len(filter_spec.exists_matches) == 0),
            tuple(filter_spec for filter_spec in filter_specs if len(filter_spec.exists_matches) > 0),
        )

    def _get_any_dimension_specs(self, instance_set: InstanceSet) -> Sequence[DimensionSpec]:
        """Return the dimensions that say if there's a row, e.g. `is_gift` with `agg: any`."""
        lookup = self._semantic_manifest_lookup.aggregated_dimension_lookup
        return tuple(
            instance.spec
            for instance in instance_set.dimension_instances
            for element in instance.defined_from
            if (aggregated_dimension := lookup.find_for_element(element)) is not None
            and aggregated_dimension.measure.agg is AggregationType.ANY
        )

    @staticmethod
    def _get_exists_matches(filter_specs: Sequence[WhereFilterSpec]) -> Sequence[ExistsMatch]:
        return tuple(dict.fromkeys(match for filter_spec in filter_specs for match in filter_spec.exists_matches))

    def _add_match_columns(
        self, select_node: SqlSelectStatementNode, exists_matches: Sequence[ExistsMatch]
    ) -> SqlSelectStatementNode:
        if len(exists_matches) == 0:
            return select_node
        return self._create_exists_match_sql_builder().add_match_columns(select_node, exists_matches)

    def _create_exists_match_sql_builder(self) -> ExistsMatchSqlBuilder:
        return ExistsMatchSqlBuilder(
            column_association_resolver=self._column_association_resolver,
            semantic_manifest_lookup=self._semantic_manifest_lookup,
            data_set_converter=self._create_data_set_converter(),
        )

    def _create_data_set_converter(self) -> SemanticModelToDataSetConverter:
        return SemanticModelToDataSetConverter(
            self._column_association_resolver, self._semantic_manifest_lookup, self._engine_features
        )

    def _apply_exists_filters(
        self, select_node: SqlSelectStatementNode, filter_specs: Sequence[WhereFilterSpec]
    ) -> SqlSelectStatementNode:
        """Apply filters with an `EXISTS`. See `ExistsMatchSqlBuilder` for an example."""
        exists_matches = self._get_exists_matches(filter_specs)
        if len(exists_matches) == 0:
            return select_node

        source_node = self._add_match_columns(select_node, exists_matches)
        source_alias = self._next_unique_table_alias()
        return SqlSelectStatementNode.create(
            description="Constrain Output with EXISTS",
            select_columns=tuple(
                SqlSelectColumn(expr=column.reference_from(source_alias), column_alias=column.column_alias)
                for column in select_node.select_columns
            ),
            from_source=source_node,
            from_source_alias=source_alias,
            where=self._render_where_constraint_expr(
                filter_specs, exists_column_names=tuple(match.column_name for match in exists_matches)
            ),
        )

    def _render_where_constraint_expr(
        self,
        filter_specs: Sequence[WhereFilterSpec],
        source_alias: Optional[str] = None,
        exists_column_names: Sequence[str] = (),
    ) -> Optional[SqlExpressionNode]:
        """Build SqlStringExpression from WhereFilterSpec.

        `source_alias` is the source with all of the columns in the filters, or `None` if there are several sources.
        If a filter has an `EXISTS`, the source of the query needs the column for it. See `ExistsMatchSqlBuilder`.
        """
        filter_key_to_string_expression: dict[tuple[str, tuple[tuple[str, object], ...]], SqlStringExpression] = {}
        for filter_spec in filter_specs:
            # Key deterministically on sorted bind-parameter items so identical parameter sets in different
            # declaration orders deduplicate consistently.
            filter_key = self._filter_spec_dedup_key(filter_spec)

            if filter_key in filter_key_to_string_expression:
                continue

            filter_exists_column_names = tuple(match.column_name for match in filter_spec.exists_matches)
            assert set(filter_exists_column_names).issubset(
                exists_column_names
            ), "The source has no column for an EXISTS"

            instance_spec_set = filter_spec.instance_spec_set
            column_associations_in_where_sql = CreateColumnAssociations(
                column_association_resolver=self._column_association_resolver
            ).transform(instance_spec_set)
            used_columns = tuple(
                column_association.column_name for column_association in column_associations_in_where_sql
            )
            sql_name_to_column = {mark_name_in_filter(column_name): column_name for column_name in used_columns}
            split_sql = filter_spec.where_sql_split_at_columns
            columns_are_known = source_alias is not None and set(split_sql[1::2]) == set(sql_name_to_column)
            filter_key_to_string_expression[filter_key] = SqlStringExpression.create(
                sql_expr=filter_spec.where_sql,
                used_columns=used_columns + filter_exists_column_names,
                text_around_columns=split_sql[::2] if columns_are_known else (),
                columns=tuple(
                    SqlColumnReferenceExpression.create(
                        SqlColumnReference(table_alias=source_alias, column_name=sql_name_to_column[sql_name]),
                        should_render_table_alias=False,
                    )
                    for sql_name in split_sql[1::2]
                )
                if source_alias is not None and columns_are_known
                else (),
                bind_parameter_set=filter_spec.bind_parameters,
                # Where-filter SQL is raw text, so require parenthesis to avoid operator precedence issues when combined
                # with other expressions.
                # e.g. `(booking__ds__day = '2020-01-01' OR booking__ds__day = '2020-01-02) AND ...`
                requires_parenthesis=True,
            )

        # Odd type-check inspection with just `tuple(filter_key_to_string_expression.values())`
        string_expressions = tuple(string_expression for string_expression in filter_key_to_string_expression.values())
        expression_count = len(string_expressions)

        if expression_count == 0:
            return None
        elif expression_count == 1:
            return string_expressions[0]
        else:
            return SqlLogicalExpression.create(operator=SqlLogicalOperator.AND, args=string_expressions)

    def visit_combine_aggregated_outputs_node(self, node: CombineAggregatedOutputsNode) -> SqlDataSet:
        """Join aggregated output datasets together to return a single dataset containing all metrics/simple-metric inputs.

        This node may exist in one of two situations: when metrics need to be combined in order to produce a single
        dataset with all required inputs for a metric (ie., derived metric), or when metrics need to be combined in order to
        produce a single dataset of output for downstream consumption by the end user.

        The join key will be a coalesced set of all previously seen dimension values. For example:
            FROM (
              ...
            ) subq_9
            FULL OUTER JOIN (
              ...
            ) subq_10
            ON
              subq_9.is_instant = subq_10.is_instant
              AND subq_9.ds = subq_10.ds
            FULL OUTER JOIN (
              ...
            ) subq_11
            ON
              COALESCE(subq_9.is_instant, subq_10.is_instant) = subq_11.is_instant
              AND COALESCE(subq_9.ds, subq_10.ds) = subq_11.ds

        Whenever these nodes are joined using a FULL OUTER JOIN, we must also do a subsequent re-aggregation pass to
        deduplicate the dimension value outputs across different metrics. This can happen if one or more of the
        dimensions contains a NULL value. In that case, the FULL OUTER JOIN condition will fail, because NULL = NULL
        returns NULL. Unfortunately, there's no way to do a robust NULL-safe comparison across engines in a FULL
        OUTER JOIN context, because many engines do not support complex ON conditions or other techniques we might
        use to apply a sentinel value for NULL to NULL comparisons.
        """
        assert (
            len(node.parent_nodes) > 1
        ), "Shouldn't have a CombineAggregatedOutputsNode in the dataflow plan if there's only 1 parent."

        parent_data_sets: List[AnnotatedSqlDataSet] = []
        table_alias_to_instance_set: OrderedDict[str, InstanceSet] = OrderedDict()

        for parent_node in node.parent_nodes:
            parent_sql_data_set = self.get_output_data_set(parent_node)
            table_alias = self._next_unique_table_alias()
            parent_data_sets.append(AnnotatedSqlDataSet(data_set=parent_sql_data_set, alias=table_alias))
            table_alias_to_instance_set[table_alias] = parent_sql_data_set.instance_set

        # When we create the components of the join that combines metrics it will be one of INNER, FULL OUTER,
        # or CROSS JOIN. Order doesn't matter for these join types, so we will use the first element in the FROM
        # clause and create join descriptions from the rest.
        from_data_set = parent_data_sets[0]
        join_data_sets = parent_data_sets[1:]

        # Sanity check that all parents have the same linkable specs before building the join descriptions.
        linkable_specs = from_data_set.data_set.instance_set.spec_set.linkable_specs
        if not all(
            [set(x.data_set.instance_set.spec_set.linkable_specs) == set(linkable_specs) for x in join_data_sets]
        ):
            raise EhatInternalError(
                LazyFormat(
                    "All join data sets should have the same set of linkable instances as the `from` dataset since all values"
                    " are coalesced.",
                    from_data_set_instance_set=from_data_set.data_set.instance_set,
                    join_data_set_instance_sets=[
                        join_data_set.data_set.instance_set for join_data_set in join_data_sets
                    ],
                )
            )

        linkable_spec_set = from_data_set.data_set.instance_set.spec_set.transform(SelectOnlyLinkableSpecs())
        join_type = SqlJoinType.CROSS_JOIN if len(linkable_spec_set.all_specs) == 0 else SqlJoinType.FULL_OUTER

        joins_descriptions: List[SqlJoinDescription] = []
        # TODO: refactor this loop into SqlQueryPlanJoinBuilder
        column_associations = tuple(
            self._column_association_resolver.resolve_spec(spec) for spec in linkable_spec_set.all_specs
        )
        column_names = tuple(association.column_name for association in column_associations)
        aliases_seen = [from_data_set.alias]
        for join_data_set in join_data_sets:
            joins_descriptions.append(
                SqlPlanJoinBuilder.make_join_description_for_combining_datasets(
                    from_data_set=from_data_set,
                    join_data_set=join_data_set,
                    join_type=join_type,
                    column_names=column_names,
                    table_aliases_for_coalesce=aliases_seen,
                )
            )
            aliases_seen.append(join_data_set.alias)

        # We can merge all parent instances since the common linkable instances will be de-duped.
        output_instance_set = InstanceSet.merge([x.data_set.instance_set for x in parent_data_sets])
        resolver = self._intermediate_column_resolver(output_instance_set)
        output_instance_set = output_instance_set.transform(ChangeAssociatedColumns(resolver))

        aggregated_select_columns = SelectColumnSet.create()
        for table_alias, instance_set in table_alias_to_instance_set.items():
            aggregated_select_columns = aggregated_select_columns.merge(
                instance_set.transform(
                    CreateSelectColumnForCombineOutputNode(
                        table_alias=table_alias,
                        column_resolver=resolver,
                        metric_lookup=self._metric_lookup,
                    )
                )
            )
        linkable_select_column_set = linkable_spec_set.transform(
            CreateSelectCoalescedColumnsForLinkableSpecs(
                column_association_resolver=self._column_association_resolver,
                table_aliases=[x.alias for x in parent_data_sets],
            )
        )
        combined_select_column_set = linkable_select_column_set.merge(aggregated_select_columns)

        return SqlDataSet(
            instance_set=output_instance_set,
            sql_select_node=SqlSelectStatementNode.create(
                description=node.description,
                select_columns=combined_select_column_set.columns_in_default_order,
                from_source=from_data_set.data_set.checked_sql_select_node,
                from_source_alias=from_data_set.alias,
                join_descs=tuple(joins_descriptions),
                group_bys=linkable_select_column_set.columns_in_default_order,
            ),
        )

    def visit_constrain_time_range_node(self, node: ConstrainTimeRangeNode) -> SqlDataSet:
        """Convert ConstrainTimeRangeNode to a SqlDataSet by building the time constraint comparison.

        Use the smallest time granularity to build the comparison since that's what was used in the semantic model
        definition and it wouldn't have a DATE_TRUNC() in the expression. We want to build this:

            ds >= '2020-01-01' AND ds <= '2020-02-01'

        instead of this: DATE_TRUNC('month', ds) >= '2020-01-01' AND DATE_TRUNC('month', ds <= '2020-02-01')

        Since time range constraints are always bound by a range of standard date/time values, this conversion
        cannot use custom granularities.
        """
        from_data_set: SqlDataSet = self.get_output_data_set(node.parent_node)
        from_data_set_alias = self._next_unique_table_alias()

        time_dimension_instance_for_metric_time = from_data_set.metric_time_instance_for_time_constraint

        # Build an expression like "ds >= CAST('2020-01-01' AS TIMESTAMP) AND ds <= CAST('2020-01-02' AS TIMESTAMP)"
        constrain_metric_time_column_condition = DataflowNodeToSqlSubqueryVisitor._make_time_range_comparison_expr(
            table_alias=from_data_set_alias,
            column_alias=time_dimension_instance_for_metric_time.associated_column.column_name,
            source_granularity=time_dimension_instance_for_metric_time.spec.base_granularity,
            time_range_constraint=node.time_range_constraint,
        )

        output_instance_set = from_data_set.instance_set
        resolver = self._intermediate_column_resolver(output_instance_set)
        output_instance_set = output_instance_set.transform(ChangeAssociatedColumns(resolver))

        return SqlDataSet(
            instance_set=output_instance_set,
            sql_select_node=SqlSelectStatementNode.create(
                description=node.description,
                # This creates select expressions for all columns referenced in the instance set.
                select_columns=output_instance_set.transform(
                    CreateSelectColumnsForInstances(from_data_set_alias, resolver)
                ).get_columns(),
                from_source=from_data_set.checked_sql_select_node,
                from_source_alias=from_data_set_alias,
                where=constrain_metric_time_column_condition,
            ),
        )

    def visit_metric_time_dimension_transform_node(self, node: MetricTimeDimensionTransformNode) -> SqlDataSet:
        """Implement the behavior of the MetricTimeDimensionTransformNode.

        This node will create an output data set that is similar to the input data set, but the simple metric instances it
        contains is a subset of the input data set. Only simple-metric instances that have an aggregation time dimension
        matching the one defined in the node will be passed. In addition, an additional time dimension instance for
        "metric time" will be included. See DataSet.metric_time_dimension_reference().
        """
        input_data_set: SqlDataSet = self.get_output_data_set(node.parent_node)

        # Find which simple-metric inputs have an aggregation time dimension that is the same as the one specified in the node.
        # Only these simple-metric inputs will be in the output data set.
        output_simple_metric_input_instances = []
        for simple_metric_input_instance in input_data_set.instance_set.simple_metric_input_instances:
            simple_metric_input = self._manifest_object_lookup.simple_metric_name_to_input[
                simple_metric_input_instance.spec.element_name
            ]
            aggregation_time_dimension_for_measure = TimeDimensionReference(simple_metric_input.agg_time_dimension_name)

            if aggregation_time_dimension_for_measure == node.aggregation_time_dimension_reference:
                output_simple_metric_input_instances.append(simple_metric_input_instance)

        # Find time dimension instances that refer to the same dimension as the one specified in the node.
        matching_time_dimension_instances: List[TimeDimensionInstance] = []
        for time_dimension_instance in input_data_set.instance_set.time_dimension_instances:
            # The specification for the time dimension to use for aggregation is the local one.
            if (
                len(time_dimension_instance.spec.entity_links) == 0
                and time_dimension_instance.spec.reference == node.aggregation_time_dimension_reference
            ):
                matching_time_dimension_instances.append(time_dimension_instance)

        output_time_dimension_instances: List[TimeDimensionInstance] = []
        output_time_dimension_instances.extend(input_data_set.instance_set.time_dimension_instances)
        output_column_to_input_column: OrderedDict[str, str] = OrderedDict()

        # For those matching time dimension instances, create the analog metric time dimension instances for the output.
        for matching_time_dimension_instance in matching_time_dimension_instances:
            metric_time_dimension_spec = DataSet.metric_time_dimension_spec(
                time_granularity=matching_time_dimension_instance.spec.time_granularity,
                date_part=matching_time_dimension_instance.spec.date_part,
            )
            metric_time_dimension_column_association = self._column_association_resolver.resolve_spec(
                metric_time_dimension_spec
            )
            output_time_dimension_instances.append(
                TimeDimensionInstance(
                    defined_from=matching_time_dimension_instance.defined_from,
                    associated_columns=(self._column_association_resolver.resolve_spec(metric_time_dimension_spec),),
                    spec=metric_time_dimension_spec,
                )
            )
            output_column_to_input_column[
                metric_time_dimension_column_association.column_name
            ] = matching_time_dimension_instance.associated_column.column_name

        output_instance_set = InstanceSet(
            simple_metric_input_instances=tuple(output_simple_metric_input_instances),
            dimension_instances=input_data_set.instance_set.dimension_instances,
            time_dimension_instances=tuple(output_time_dimension_instances),
            entity_instances=input_data_set.instance_set.entity_instances,
            metric_instances=input_data_set.instance_set.metric_instances,
            metadata_instances=input_data_set.instance_set.metadata_instances,
        )
        output_instance_set = ChangeAssociatedColumns(self._column_association_resolver).transform(output_instance_set)

        from_data_set_alias = self._next_unique_table_alias()

        return SqlDataSet(
            instance_set=output_instance_set,
            sql_select_node=SqlSelectStatementNode.create(
                description=node.description,
                # This creates select expressions for all columns referenced in the instance set.
                select_columns=CreateSelectColumnsForInstances(
                    column_resolver=self._column_association_resolver,
                    table_alias=from_data_set_alias,
                    output_to_input_column_mapping=output_column_to_input_column,
                )
                .transform(output_instance_set)
                .get_columns(),
                from_source=input_data_set.checked_sql_select_node,
                from_source_alias=from_data_set_alias,
            ),
        )

    def visit_semi_additive_join_node(self, node: SemiAdditiveJoinNode) -> SqlDataSet:
        """Keep rows at the chosen time within each entity and queried time partition.

        The chosen time is a window function rather than a join to a GROUP BY, so a NULL partition key keeps its rows.
        """
        from_data_set: SqlDataSet = self.get_output_data_set(node.parent_node)
        source_alias = self._next_unique_table_alias()
        window_alias = self._next_unique_table_alias()
        output_instance_set = from_data_set.instance_set.transform(
            ChangeAssociatedColumns(self._column_association_resolver)
        )

        time_column_name = self._column_association_resolver.resolve_spec(node.time_dimension_spec).column_name
        chosen_time_column_name = self._column_association_resolver.resolve_spec(
            node.time_dimension_spec.with_aggregation_state(AggregationState.COMPLETE),
        ).column_name
        partition_specs = (
            tuple(EntitySpec.create_from_reference(ref) for ref in node.entity_references)
            + node.queried_time_dimension_specs
        )
        chosen_time_column = SqlSelectColumn(
            expr=SqlWindowFunctionExpression.create(
                sql_function=SqlWindowFunction.get_window_function_for_window_choice(node.agg_by_function),
                sql_function_args=(
                    SqlColumnReferenceExpression.from_column_reference(
                        table_alias=source_alias, column_name=time_column_name
                    ),
                ),
                partition_by_args=tuple(
                    SqlColumnReferenceExpression.from_column_reference(
                        table_alias=source_alias,
                        column_name=self._column_association_resolver.resolve_spec(spec).column_name,
                    )
                    for spec in partition_specs
                ),
            ),
            column_alias=chosen_time_column_name,
        )
        window_select_node = SqlSelectStatementNode.create(
            description=f"Find {node.agg_by_function.name}({time_column_name}) in each partition",
            select_columns=output_instance_set.transform(
                CreateSelectColumnsForInstances(source_alias, self._column_association_resolver)
            ).get_columns()
            + (chosen_time_column,),
            from_source=from_data_set.checked_sql_select_node,
            from_source_alias=source_alias,
        )
        return SqlDataSet(
            instance_set=output_instance_set,
            sql_select_node=SqlSelectStatementNode.create(
                description=node.description,
                select_columns=output_instance_set.transform(
                    CreateSelectColumnsForInstances(window_alias, self._column_association_resolver)
                ).get_columns(),
                from_source=window_select_node,
                from_source_alias=window_alias,
                where=SqlComparisonExpression.create(
                    left_expr=SqlColumnReferenceExpression.from_column_reference(
                        table_alias=window_alias, column_name=time_column_name
                    ),
                    comparison=SqlComparison.EQUALS,
                    right_expr=SqlColumnReferenceExpression.from_column_reference(
                        table_alias=window_alias, column_name=chosen_time_column_name
                    ),
                ),
            ),
        )

    def _choose_instance_for_time_spine_join(
        self, agg_time_dimension_instances: Sequence[TimeDimensionInstance]
    ) -> TimeDimensionInstance:
        """Find the agg_time_dimension instance with the smallest grain to use for the time spine join."""
        # We can't use a date part spec to join to the time spine, so filter those out.
        agg_time_dimension_instances = [
            instance for instance in agg_time_dimension_instances if not instance.spec.date_part
        ]
        assert len(agg_time_dimension_instances) > 0, (
            "No appropriate agg_time_dimension was found to join to the time spine. "
            "This indicates that the dataflow plan was configured incorrectly."
        )
        agg_time_dimension_instances.sort(key=lambda instance: (instance.spec.base_granularity_sort_key))
        return agg_time_dimension_instances[0]

    def visit_join_to_time_spine_node(self, node: JoinToTimeSpineNode) -> SqlDataSet:  # noqa: D102
        parent_data_set = self.get_output_data_set(node.metric_source_node)
        parent_alias = self._next_unique_table_alias()
        time_spine_data_set = self.get_output_data_set(node.time_spine_node)
        time_spine_alias = self._next_unique_table_alias()

        requested_agg_time_dimension_specs = FrozenOrderedSet(node.requested_agg_time_dimension_specs)
        time_dimension_specs_to_pass_from_time_spine = requested_agg_time_dimension_specs.union(
            (*node.join_on_time_dimension_specs, *node.filter_time_dimension_specs)
        )

        join_columns = tuple(
            ColumnEqualityDescription(
                left_column_alias=(
                    time_spine_data_set.instance_for_time_dimension(node.period_start_spec)
                    if node.period_start_spec
                    else time_spine_data_set.instance_from_time_dimension_grain_and_date_part(
                        time_granularity_name=spec.time_granularity_name, date_part=spec.date_part
                    )
                ).associated_column.column_name,
                right_column_alias=self._column_association_resolver.resolve_spec(spec).column_name,
                # An hour can exist on both sides even when its daily calendar mapping is missing.
                treat_nulls_as_equal=spec.has_custom_grain and len(node.join_on_time_dimension_specs) > 1,
            )
            for spec in node.join_on_time_dimension_specs
        )
        for value_spec in node.period_value_specs:
            alias = self._column_association_resolver.resolve_spec(value_spec).column_name
            join_columns += (
                ColumnEqualityDescription(left_column_alias=alias, right_column_alias=alias, treat_nulls_as_equal=True),
            )
        # For a week split across calendar periods, use the start of the intersection.
        # Jan 2 belongs to the week of Dec 30, but the January portion starts on Jan 1.
        calendar_boundary = None
        if node.period_start_spec and node.period_start_spec.base_granularity is TimeGranularity.WEEK:
            calendar_specs = tuple(
                spec
                for spec in requested_agg_time_dimension_specs
                if spec.base_granularity and spec.base_granularity > TimeGranularity.WEEK
            )
            if calendar_specs:
                boundary = min(calendar_specs, key=lambda spec: spec.base_granularity_sort_key)
                calendar_boundary = self._column_association_resolver.resolve_spec(boundary).column_name
        join_description = SqlPlanJoinBuilder.make_join_to_time_spine_join_description(
            node=node,
            time_spine_alias=time_spine_alias,
            join_columns=join_columns,
            calendar_boundary=calendar_boundary,
            parent_sql_select_node=parent_data_set.checked_sql_select_node,
            parent_alias=parent_alias,
        )

        # Build new instances and columns.
        output_parent_instance_set = parent_data_set.instance_set.transform(
            SelectElementsTransform(
                exclude_specs=InstanceSpecSet.create_from_specs(
                    tuple(
                        spec
                        for spec in time_dimension_specs_to_pass_from_time_spine
                        if spec in parent_data_set.instance_set.spec_set.time_dimension_specs
                    )
                )
            )
        )
        output_time_spine_instances: Tuple[TimeDimensionInstance, ...] = ()
        output_time_spine_columns: Tuple[SqlSelectColumn, ...] = ()
        for old_instance in time_spine_data_set.instance_set.time_dimension_instances:
            new_spec = old_instance.spec.with_window_functions(())

            if new_spec not in time_dimension_specs_to_pass_from_time_spine:
                continue

            if old_instance.spec.window_functions:
                new_instance = old_instance.with_new_spec(
                    new_spec=new_spec, column_association_resolver=self._column_association_resolver
                )
                column = SqlSelectColumn(
                    expr=SqlColumnReferenceExpression.from_column_reference(
                        table_alias=time_spine_alias, column_name=old_instance.associated_column.column_name
                    ),
                    column_alias=new_instance.associated_column.column_name,
                )
            else:
                new_instance = old_instance
                column = SqlSelectColumn.from_column_reference(
                    table_alias=time_spine_alias, column_name=old_instance.associated_column.column_name
                )
            output_time_spine_instances += (new_instance,)
            output_time_spine_columns += (column,)

        output_instance_set = InstanceSet.merge(
            [output_parent_instance_set, InstanceSet(time_dimension_instances=output_time_spine_instances)]
        )
        select_columns = output_time_spine_columns + create_simple_select_columns_for_instance_sets(
            self._intermediate_column_resolver(output_parent_instance_set),
            OrderedDict({parent_alias: output_parent_instance_set}),
        )

        # If offset_to_grain is used, will need to filter down to rows that match selected granularities.
        # Does not apply if one of the granularities selected matches the time spine column granularity.
        where_filter: Optional[SqlExpressionNode] = None
        need_where_filter = (
            node.offset_to_grain
            and not node.period_start_spec
            and node.join_on_time_dimension_specs[0] not in requested_agg_time_dimension_specs
        )

        # Filter down to one row per granularity period requested in the group by. Any other granularities
        # included here will be filtered out before aggregation and so should not be included in where filter.
        if need_where_filter:
            join_column_expr = SqlColumnReferenceExpression.from_column_reference(
                table_alias=time_spine_alias, column_name=join_columns[0].right_column_alias
            )
            for requested_spec in node.requested_agg_time_dimension_specs:
                if requested_spec.date_part:
                    continue
                column_name = self._column_association_resolver.resolve_spec(requested_spec).column_name
                column_to_filter_expr = SqlColumnReferenceExpression.from_column_reference(
                    table_alias=time_spine_alias, column_name=column_name
                )
                new_where_filter = SqlComparisonExpression.create(
                    left_expr=column_to_filter_expr, comparison=SqlComparison.EQUALS, right_expr=join_column_expr
                )
                where_filter = (
                    SqlLogicalExpression.create(operator=SqlLogicalOperator.OR, args=(where_filter, new_where_filter))
                    if where_filter
                    else new_where_filter
                )

        return SqlDataSet(
            instance_set=output_instance_set,
            sql_select_node=SqlSelectStatementNode.create(
                description=node.description,
                select_columns=select_columns,
                from_source=time_spine_data_set.checked_sql_select_node,
                from_source_alias=time_spine_alias,
                join_descs=(join_description,),
                where=where_filter,
            ),
        )

    def _get_time_spine_for_custom_granularity(self, custom_granularity_name: str) -> TimeSpineSource:
        time_spine_source = self._custom_granularity_time_spine_sources.get(custom_granularity_name)
        assert time_spine_source, (
            f"Custom granularity {custom_granularity_name} does not not exist in time spine sources. "
            f"Available custom granularities: {list(self._custom_granularity_time_spine_sources.keys())}"
        )
        return time_spine_source

    def _get_custom_granularity_column_name(self, custom_granularity_name: str) -> str:
        time_spine_source = self._get_time_spine_for_custom_granularity(custom_granularity_name)
        custom_granularity: Optional[PydanticTimeSpineCustomGranularityColumn] = None
        for custom_granularity in time_spine_source.custom_granularities:
            if custom_granularity.name == custom_granularity_name:
                return custom_granularity.parsed_column_name

        raise RuntimeError(
            f"Custom granularity {custom_granularity} not found. This indicates internal misconfiguration."
        )

    def visit_alias_specs_node(self, node: AliasSpecsNode) -> SqlDataSet:  # noqa: D102
        parent_data_set = self.get_output_data_set(node.parent_node)
        parent_alias = self._next_unique_table_alias()

        input_specs_to_output_specs: Dict[InstanceSpec, List[InstanceSpec]] = defaultdict(list)
        for change_spec in node.change_specs:
            input_specs_to_output_specs[change_spec.input_spec].append(change_spec.output_spec)

        # Build output instances & select columns.
        output_instances: Tuple[MdoInstance, ...] = ()
        output_select_columns: Tuple[SqlSelectColumn, ...] = ()
        for parent_instance in parent_data_set.instance_set.as_tuple:
            parent_spec = parent_instance.spec.without_filter_specs()
            if parent_spec in input_specs_to_output_specs:
                # If an alias was requested, build new instance & select column to match requested spec.
                new_specs = input_specs_to_output_specs[parent_spec]
                for new_spec in new_specs:
                    new_instance = parent_instance.with_new_spec(
                        new_spec=new_spec, column_association_resolver=self._column_association_resolver
                    )
                    new_select_column = SqlSelectColumn(
                        expr=SqlColumnReferenceExpression.from_column_reference(
                            table_alias=parent_alias, column_name=parent_instance.associated_column.column_name
                        ),
                        column_alias=new_instance.associated_column.column_name,
                    )
                    output_instances += (new_instance,)
                    output_select_columns += (new_select_column,)
            else:
                # Keep the instance the same and build a column that just references the parent column.
                output_instances += (parent_instance,)
                column_name = parent_instance.associated_column.column_name
                output_select_columns += (
                    SqlSelectColumn(
                        expr=SqlColumnReferenceExpression.from_column_reference(
                            table_alias=parent_alias, column_name=column_name
                        ),
                        column_alias=column_name,
                    ),
                )

        return SqlDataSet(
            instance_set=group_instances_by_type(output_instances),
            sql_select_node=parent_data_set.checked_sql_select_node.project_output_columns(
                description=node.description,
                select_columns=output_select_columns,
                source_alias=parent_alias,
            ),
        )

    def visit_join_to_custom_granularity_node(self, node: JoinToCustomGranularityNode) -> SqlDataSet:  # noqa: D102
        parent_data_set = self.get_output_data_set(node.parent_node)

        # New dataset will be joined to parent dataset without a subquery, so use the same FROM alias as the parent node.
        parent_alias = parent_data_set.checked_sql_select_node.from_source_alias
        parent_time_dimension_instance = parent_data_set.instance_for_time_dimension(
            node.time_dimension_spec.with_base_grain()
        )
        parent_column: Optional[SqlSelectColumn] = None
        for select_column in parent_data_set.checked_sql_select_node.select_columns:
            if select_column.column_alias == parent_time_dimension_instance.associated_column.column_name:
                parent_column = select_column
                break
        assert parent_column, (
            "JoinToCustomGranularityNode's expected time_dimension_spec not found in parent columns. "
            f"This indicates internal misconfiguration. Expected: "
            f"{parent_time_dimension_instance.associated_column.column_name}; Got: "
            f"{[column.column_alias for column in parent_data_set.checked_sql_select_node.select_columns]}"
        )

        # Build join expression.
        time_spine_alias = self._next_unique_table_alias()
        custom_granularity_name = node.time_dimension_spec.time_granularity_name
        assert custom_granularity_name, "Got no custom granularity name for JoinToCustomGranularityNode."

        time_spine_source = self._get_time_spine_for_custom_granularity(custom_granularity_name)
        join_description = SqlJoinDescription(
            right_source=SqlTableNode.create(sql_table=time_spine_source.sql_table),
            right_source_alias=time_spine_alias,
            on_condition=SqlComparisonExpression.create(
                left_expr=parent_column.expr,
                comparison=SqlComparison.EQUALS,
                right_expr=SqlColumnReferenceExpression.from_column_reference(
                    table_alias=time_spine_alias, column_name=time_spine_source.base_column
                ),
            ),
            join_type=SqlJoinType.LEFT_OUTER,
        )

        # Build output time spine instances and columns.
        time_spine_instance = TimeDimensionInstance(
            defined_from=parent_time_dimension_instance.defined_from,
            associated_columns=(self._column_association_resolver.resolve_spec(node.time_dimension_spec),),
            spec=node.time_dimension_spec,
        )
        time_spine_instance_set = InstanceSet(time_dimension_instances=(time_spine_instance,))
        time_spine_select_columns = (
            SqlSelectColumn(
                expr=SqlColumnReferenceExpression.from_column_reference(
                    table_alias=time_spine_alias,
                    column_name=self._get_custom_granularity_column_name(custom_granularity_name),
                ),
                column_alias=time_spine_instance.associated_column.column_name,
            ),
        )
        return SqlDataSet(
            instance_set=InstanceSet.merge([time_spine_instance_set, parent_data_set.instance_set]),
            sql_select_node=SqlSelectStatementNode.create(
                description=parent_data_set.checked_sql_select_node.description + "\n" + node.description,
                select_columns=parent_data_set.checked_sql_select_node.select_columns + time_spine_select_columns,
                from_source=parent_data_set.checked_sql_select_node.from_source,
                from_source_alias=parent_alias,
                cte_sources=parent_data_set.checked_sql_select_node.cte_sources,
                join_descs=parent_data_set.checked_sql_select_node.join_descs + (join_description,),
                where=parent_data_set.checked_sql_select_node.where,
                group_bys=parent_data_set.checked_sql_select_node.group_bys,
                order_bys=parent_data_set.checked_sql_select_node.order_bys,
                limit=parent_data_set.checked_sql_select_node.limit,
                distinct=parent_data_set.checked_sql_select_node.distinct,
            ),
        )

    def visit_join_aggregated_dimensions_node(self, node: JoinAggregatedDimensionsNode) -> SqlDataSet:
        """Joins the values to the key in each row.

        e.g. for `order__is_gift` in items:

            SELECT
              subq_2.item
              , subq_2.order
              , CASE WHEN is_gift_src_5.ehat__value_is_gift = 1 THEN TRUE ELSE FALSE END AS order__is_gift
            FROM (<items>) subq_2
            LEFT OUTER JOIN (<the value for each order that has tags>) is_gift_src_5
            ON subq_2.order = is_gift_src_5.ehat__key
        """
        parent_data_set = self.get_output_data_set(node.parent_node)
        parent_alias = self._next_unique_table_alias()
        reference_to_key_instance = {
            instance.spec.reference: instance
            for instance in parent_data_set.instance_set.entity_instances
            if len(instance.spec.entity_links) == 0
        }
        converter = self._create_data_set_converter()
        join_descs: List[SqlJoinDescription] = []
        conversion_results: List[DimensionConversionResult] = []
        for join in node.joins:
            aggregated_dimension = self._semantic_manifest_lookup.aggregated_dimension_lookup.find_for_element(
                join.element_reference
            )
            assert aggregated_dimension is not None, f"{join} isn't for a dimension with a measure"
            key_instance = reference_to_key_instance[join.entity_reference]
            join_desc, result = converter.join_aggregated_dimension(
                aggregated_dimension,
                key_expr=SqlColumnReferenceExpression.from_column_reference(
                    parent_alias, key_instance.associated_column.column_name
                ),
                # Always with the entity. A plain `latest_status` could be the one of an order or an invoice in the same row.
                entity_links=(join.entity_reference,),
            )
            join_descs.append(join_desc)
            conversion_results.append(result)
        parent_select_node = parent_data_set.checked_sql_select_node
        return SqlDataSet(
            instance_set=InstanceSet.merge(
                [
                    parent_data_set.instance_set,
                    *(
                        InstanceSet(
                            dimension_instances=tuple(result.dimension_instances),
                            time_dimension_instances=tuple(result.time_dimension_instances),
                        )
                        for result in conversion_results
                    ),
                ]
            ),
            sql_select_node=SqlSelectStatementNode.create(
                description=node.description,
                select_columns=(
                    *(
                        SqlSelectColumn(column.reference_from(parent_alias), column.column_alias)
                        for column in parent_select_node.select_columns
                    ),
                    *(column for result in conversion_results for column in result.select_columns),
                ),
                from_source=parent_select_node,
                from_source_alias=parent_alias,
                join_descs=tuple(join_descs),
            ),
        )

    def visit_calculate_dimension_node(self, node: CalculateDimensionNode) -> SqlDataSet:
        """Calculates the value from columns that have the names in the expression, and nothing else has one of its words.

        e.g. for `order__order_kind`, if the rows have an item with a `status` as well:

            SELECT
              subq_3.order
              , subq_3.order__order_kind
              , subq_3.ehat__other_status AS status
            FROM (
              SELECT
                subq_2.order
                , subq_2.ehat__other_status
                , CASE WHEN subq_2.order IS NULL THEN NULL ELSE CASE WHEN is_gift THEN 'gift' ELSE status END END
                  AS order__order_kind
              FROM (
                SELECT
                  subq_1.order
                  , subq_1.status AS ehat__other_status
                  , subq_1.order__is_gift AS is_gift
                  , subq_1.order__status AS status
                FROM (<items>) subq_1
              ) subq_2
            ) subq_3

        A metric is joined where the names are changed, so that its column has no other name that something else can have. e.g. for
        the `revenue` of a customer:

            SELECT
              subq_1.customer
              , COALESCE(
                subq_4.revenue, CASE WHEN subq_1.customer IS NULL THEN NULL WHEN subq_4.customer IS NULL THEN 0 END
              ) AS revenue
            FROM (<items>) subq_1
            LEFT OUTER JOIN (<the revenue for each customer>) subq_4
            ON subq_1.customer = subq_4.customer
        """
        calculation = node.calculation
        parent_data_set = self.get_output_data_set(node.parent_node)
        parent_select_node = parent_data_set.checked_sql_select_node
        input_names = tuple(spec.element_name for spec in (*calculation.input_specs, *calculation.metric_specs))
        # All words of the expression, as a warehouse could read any of them as a column, e.g. the unit in
        # `DATE_TRUNC(mm, signup)`. Names without quotes aren't case-sensitive in most warehouses.
        words = frozenset(re.findall(r"\w+", calculation.expr.lower()))
        other_names = {
            column.column_alias: f"ehat__other_{column.column_alias}"
            for column in parent_select_node.select_columns
            if column.column_alias.lower() in words.union(input_names)
        }

        parent_alias = self._next_unique_table_alias()
        other_columns = tuple(
            SqlSelectColumn(
                expr=column.reference_from(parent_alias),
                column_alias=other_names.get(column.column_alias, column.column_alias),
            )
            for column in parent_select_node.select_columns
        )
        (key_column_name,) = (
            instance.associated_column.column_name
            for instance in parent_data_set.instance_set.entity_instances
            if instance.spec == calculation.key_spec
        )
        metric_exprs_and_joins = tuple(
            self._join_metric_by_key(
                metric_spec,
                metric_node,
                SqlColumnReferenceExpression.from_column_reference(parent_alias, key_column_name),
            )
            for metric_spec, metric_node in zip(calculation.metric_specs, node.metric_nodes, strict=True)
        )
        input_exprs = (
            *(
                SqlColumnReferenceExpression.from_column_reference(
                    parent_alias, parent_data_set.column_association_for_dimension(spec).column_name
                )
                for spec in calculation.input_specs
            ),
            *(metric_expr for metric_expr, _ in metric_exprs_and_joins),
        )
        renamed_source = SqlSelectStatementNode.create(
            description="Use the names in the expression",
            select_columns=(
                *other_columns,
                *(
                    SqlSelectColumn(expr=input_expr, column_alias=input_name)
                    for input_expr, input_name in zip(input_exprs, input_names, strict=True)
                ),
            ),
            from_source=parent_select_node,
            from_source_alias=parent_alias,
            join_descs=tuple(join_desc for _, join_desc in metric_exprs_and_joins),
        )
        renamed_source_alias = self._next_unique_table_alias()
        key_is_null = SqlIsNullExpression.create(
            SqlColumnReferenceExpression.from_column_reference(
                renamed_source_alias, other_names.get(key_column_name, key_column_name)
            )
        )
        output_column = self._column_association_resolver.resolve_spec(calculation.output_spec)
        result = SqlSelectStatementNode.create(
            description=node.description,
            select_columns=(
                *(
                    SqlSelectColumn.from_column_reference(renamed_source_alias, column.column_alias)
                    for column in other_columns
                ),
                SqlSelectColumn(
                    expr=SqlCaseExpression.create(
                        when_to_then_exprs={key_is_null: SqlNullExpression.create()},
                        else_expr=SqlStringExpression.create(sql_expr=calculation.expr, used_columns=input_names),
                    ),
                    column_alias=output_column.column_name,
                ),
            ),
            from_source=renamed_source,
            from_source_alias=renamed_source_alias,
        )
        output_instance = DimensionInstance(
            associated_columns=(output_column,),
            # No semantic model has it.
            defined_from=(),
            spec=calculation.output_spec,
        )
        return SqlDataSet(
            instance_set=InstanceSet.merge(
                [parent_data_set.instance_set, InstanceSet(dimension_instances=(output_instance,))]
            ),
            sql_select_node=self._swap_column_names(
                result,
                {other_name: name for name, other_name in other_names.items()},
                description="Restore the other names",
            )
            if other_names
            else result,
        )

    def _join_metric_by_key(
        self, metric_spec: GroupByMetricSpec, metric_node: DataflowPlanNode, key_expr: SqlExpressionNode
    ) -> Tuple[SqlExpressionNode, SqlJoinDescription]:
        """Return the value of a metric for the key in each row, and the join for it. The join never adds rows."""
        metric_data_set = self.get_output_data_set(metric_node)
        metric_alias = self._next_unique_table_alias()
        (metric_instance,) = metric_data_set.instance_set.metric_instances
        (entity_instance,) = metric_data_set.instance_set.entity_instances
        joined_key_expr = SqlColumnReferenceExpression.from_column_reference(
            metric_alias, entity_instance.associated_column.column_name
        )
        metric_expr = self._fill_metric_without_rows(
            metric_expr=SqlColumnReferenceExpression.from_column_reference(
                metric_alias, metric_instance.associated_column.column_name
            ),
            metric_reference=MetricReference(metric_spec.element_name),
            entity_expr=key_expr,
            joined_entity_expr=joined_key_expr,
        )
        join_desc = SqlJoinDescription(
            right_source=metric_data_set.checked_sql_select_node,
            right_source_alias=metric_alias,
            on_condition=SqlComparisonExpression.create(key_expr, SqlComparison.EQUALS, joined_key_expr),
            join_type=SqlJoinType.LEFT_OUTER,
        )
        return metric_expr, join_desc

    def visit_join_to_each_node(self, node: JoinToEachNode) -> SqlDataSet:
        """Joins the groups of an `EACH(...)`. See `ExistsMatchSqlBuilder.add_each_columns` for an example."""
        parent_data_set = self.get_output_data_set(node.parent_node)
        name_to_field = {field.name: field for field in node.each.rows.fields}
        each_instances = tuple(
            DimensionInstance(
                associated_columns=(self._column_association_resolver.resolve_spec(spec),),
                defined_from=(
                    SemanticModelElementReference(
                        semantic_model_name=name_to_field[field_name].model_reference.semantic_model_name,
                        element_name=name_to_field[field_name].element_name,
                    ),
                ),
                spec=spec,
            )
            for spec, field_name in zip(node.each.specs, node.each.field_names, strict=True)
        )
        return SqlDataSet(
            instance_set=InstanceSet.merge(
                [parent_data_set.instance_set, InstanceSet(dimension_instances=each_instances)]
            ),
            sql_select_node=self._create_exists_match_sql_builder().add_each_columns(
                parent_data_set.checked_sql_select_node, node.each
            ),
        )

    def visit_min_max_node(self, node: MinMaxNode) -> SqlDataSet:  # noqa: D102
        parent_data_set = self.get_output_data_set(node.parent_node)
        parent_table_alias = self._next_unique_table_alias()
        assert (
            len(parent_data_set.checked_sql_select_node.select_columns) == 1
        ), "MinMaxNode supports exactly one parent select column."
        parent_column_alias = parent_data_set.checked_sql_select_node.select_columns[0].column_alias

        select_columns: List[SqlSelectColumn] = []
        metadata_instances: List[MetadataInstance] = []
        agg_types: Tuple[NonPercentileAggregationType, ...] = (AggregationType.MIN, AggregationType.MAX)
        for agg_type in agg_types:
            metadata_spec = MetadataSpec(element_name=parent_column_alias, agg_type=agg_type)
            output_column_association = self._column_association_resolver.resolve_spec(metadata_spec)
            select_columns.append(
                SqlSelectColumn(
                    expr=SqlFunctionExpression.build_expression_for_non_percentile_aggregation(
                        aggregation_type=agg_type,
                        sql_column_expression=SqlColumnReferenceExpression.create(
                            SqlColumnReference(table_alias=parent_table_alias, column_name=parent_column_alias)
                        ),
                    ),
                    column_alias=output_column_association.column_name,
                )
            )
            metadata_instances.append(
                MetadataInstance(associated_columns=(output_column_association,), spec=metadata_spec)
            )

        return SqlDataSet(
            instance_set=parent_data_set.instance_set.transform(ConvertToMetadata(metadata_instances)),
            sql_select_node=SqlSelectStatementNode.create(
                description=node.description,
                select_columns=tuple(select_columns),
                from_source=parent_data_set.checked_sql_select_node,
                from_source_alias=parent_table_alias,
            ),
        )

    def visit_add_generated_uuid_column_node(self, node: AddGeneratedUuidColumnNode) -> SqlDataSet:
        """Implements the behaviour of AddGeneratedUuidColumnNode.

        Builds a new dataset that is the same as the output dataset, but with an additional column
        that contains a randomly generated UUID.
        """
        input_data_set: SqlDataSet = self.get_output_data_set(node.parent_node)
        input_data_set_alias = self._next_unique_table_alias()

        gen_uuid_spec = MetadataSpec(EhatReservedKeywords.MF_INTERNAL_UUID.value)
        output_column_association = self._column_association_resolver.resolve_spec(gen_uuid_spec)
        output_instance_set = input_data_set.instance_set.transform(
            AddMetadata(
                (
                    MetadataInstance(
                        associated_columns=(output_column_association,),
                        spec=gen_uuid_spec,
                    ),
                )
            )
        )
        gen_uuid_sql_select_column = SqlSelectColumn(
            expr=SqlGenerateUuidExpression.create(), column_alias=output_column_association.column_name
        )

        return SqlDataSet(
            instance_set=output_instance_set,
            sql_select_node=SqlSelectStatementNode.create(
                description="Add column with generated UUID",
                select_columns=input_data_set.instance_set.transform(
                    CreateSelectColumnsForInstances(input_data_set_alias, self._column_association_resolver)
                ).get_columns()
                + (gen_uuid_sql_select_column,),
                from_source=input_data_set.checked_sql_select_node,
                from_source_alias=input_data_set_alias,
            ),
        )

    def visit_join_conversion_events_node(self, node: JoinConversionEventsNode) -> SqlDataSet:
        """Builds a resulting data set with all valid conversion events.

        This node takes the conversion and base data set and joins them against an entity and
        a valid time range to get successful conversions. It then numbers the opportunities of each
        conversion, and keeps the first one, which is the closest to the conversion. Then it returns
        a data set with each row representing a successful conversion. Duplication may exist in the result due to a single base event
        being able to link to multiple conversion events.
        """
        base_data_set: SqlDataSet = self.get_output_data_set(node.base_node)
        base_data_set_alias = self._next_unique_table_alias()

        conversion_data_set: SqlDataSet = self.get_output_data_set(node.conversion_node)
        conversion_data_set_alias = self._next_unique_table_alias()

        base_time_dimension_column_name = self._column_association_resolver.resolve_spec(
            node.base_time_dimension_spec
        ).column_name
        conversion_time_dimension_column_name = self._column_association_resolver.resolve_spec(
            node.conversion_time_dimension_spec
        ).column_name
        entity_column_name = self._column_association_resolver.resolve_spec(node.entity_spec).column_name

        constant_property_column_names: List[Tuple[str, str]] = []
        for constant_property in node.constant_properties or []:
            base_property_col_name = self._column_association_resolver.resolve_spec(
                constant_property.base_spec
            ).column_name
            conversion_property_col_name = self._column_association_resolver.resolve_spec(
                constant_property.conversion_spec
            ).column_name
            constant_property_column_names.append((base_property_col_name, conversion_property_col_name))

        # Builds the join conditions that is required for a successful conversion
        sql_join_description = SqlPlanJoinBuilder.make_join_conversion_join_description(
            node=node,
            base_data_set=AnnotatedSqlDataSet(
                data_set=base_data_set,
                alias=base_data_set_alias,
                _metric_time_column_name=base_time_dimension_column_name,
            ),
            conversion_data_set=AnnotatedSqlDataSet(
                data_set=conversion_data_set,
                alias=conversion_data_set_alias,
                _metric_time_column_name=conversion_time_dimension_column_name,
            ),
            column_equality_descriptions=(
                ColumnEqualityDescription(
                    left_column_alias=entity_column_name,
                    right_column_alias=entity_column_name,
                ),
            )
            + tuple(
                ColumnEqualityDescription(left_column_alias=base_col, right_column_alias=conversion_col)
                for base_col, conversion_col in constant_property_column_names
            ),
        )

        unique_conversion_col_names = tuple(
            self._column_association_resolver.resolve_spec(spec).column_name for spec in node.unique_identifier_keys
        )
        # Use the finest available time to find the latest opportunity. Opportunities can still have the same time, e.g. two
        # visits on the day of a purchase. Order them by the other columns so that queries with the same columns always use
        # the same one. Dates based on the opportunity time are the same for all of them.
        base_spec_set = base_data_set.instance_set.spec_set
        finest_base_time_spec = min(
            (
                spec
                for spec in base_spec_set.time_dimension_specs
                if spec.reference == node.base_time_dimension_spec.reference
                and spec.date_part is None
                and not spec.has_custom_grain
            ),
            key=lambda spec: spec.base_granularity_sort_key,
        )
        base_time_specs = {
            time_dimension_spec
            for input_spec in base_spec_set.simple_metric_input_specs
            for time_dimension_spec in self._metric_lookup.get_aggregation_time_dimension_specs(
                MetricReference(input_spec.element_name)
            )
        }
        tie_breaker_column_names = sorted(
            self._column_association_resolver.resolve_spec(spec).column_name
            for spec in base_spec_set.linkable_specs
            if spec not in base_time_specs and spec != node.entity_spec
        )
        base_order_by_args = tuple(
            SqlWindowOrderByArgument(
                expr=SqlColumnReferenceExpression.create(
                    SqlColumnReference(table_alias=base_data_set_alias, column_name=column_name)
                ),
                descending=descending,
            )
            for column_name, descending in (
                (self._column_association_resolver.resolve_spec(finest_base_time_spec).column_name, True),
                *((column_name, None) for column_name in tie_breaker_column_names),
            )
        )
        # e.g. ROW_NUMBER() OVER (PARTITION BY mf_internal_uuid ORDER BY visit_time DESC) AS mf_internal_uuid__row_number
        row_number_column_name = f"{'__'.join(unique_conversion_col_names)}__row_number"
        row_number_column = SqlSelectColumn(
            expr=SqlWindowFunctionExpression.create(
                sql_function=SqlWindowFunction.ROW_NUMBER,
                partition_by_args=tuple(
                    SqlColumnReferenceExpression.create(
                        SqlColumnReference(table_alias=conversion_data_set_alias, column_name=column_name)
                    )
                    for column_name in unique_conversion_col_names
                ),
                order_by_args=base_order_by_args,
            ),
            column_alias=row_number_column_name,
        )

        conversion_data_set_output_instance_set = conversion_data_set.instance_set.transform(
            SelectElementsTransform(
                include_specs=InstanceSpecSet(simple_metric_input_specs=(node.conversion_input_metric_spec,))
            )
        )

        numbered_sql_select_node = SqlSelectStatementNode.create(
            description="Number the base events of each conversion, starting with the latest one",
            select_columns=base_data_set.instance_set.transform(
                CreateSelectColumnsForInstances(base_data_set_alias, self._column_association_resolver)
            ).get_columns()
            + conversion_data_set_output_instance_set.transform(
                CreateSelectColumnsForInstances(conversion_data_set_alias, self._column_association_resolver)
            ).get_columns()
            + (row_number_column,),
            from_source=base_data_set.checked_sql_select_node,
            from_source_alias=base_data_set_alias,
            join_descs=(sql_join_description,),
        )

        # Returns the original dataset with all the successful conversion
        output_data_set_alias = self._next_unique_table_alias()
        output_instance_set = ChangeAssociatedColumns(self._column_association_resolver).transform(
            InstanceSet.merge([conversion_data_set_output_instance_set, base_data_set.instance_set])
        )
        return SqlDataSet(
            instance_set=output_instance_set,
            sql_select_node=SqlSelectStatementNode.create(
                description=node.description,
                select_columns=output_instance_set.transform(
                    CreateSelectColumnsForInstances(output_data_set_alias, self._column_association_resolver)
                ).get_columns(),
                from_source=numbered_sql_select_node,
                from_source_alias=output_data_set_alias,
                where=SqlComparisonExpression.create(
                    left_expr=SqlColumnReferenceExpression.create(
                        SqlColumnReference(table_alias=output_data_set_alias, column_name=row_number_column_name)
                    ),
                    comparison=SqlComparison.EQUALS,
                    right_expr=SqlIntegerExpression.create(1),
                ),
            ),
        )

    def visit_window_reaggregation_node(self, node: WindowReaggregationNode) -> SqlDataSet:  # noqa: D102
        from_data_set = self.get_output_data_set(node.parent_node)
        parent_instance_set = from_data_set.instance_set
        parent_data_set_alias = self._next_unique_table_alias()

        metric_instance = None
        order_by_instance = None
        partition_by_instances: Tuple[MdoInstance, ...] = ()
        for instance in parent_instance_set.as_tuple:
            if instance.spec == node.metric_spec:
                metric_instance = instance
            elif instance.spec == node.order_by_spec:
                order_by_instance = instance
            elif instance.spec in node.partition_by_specs:
                partition_by_instances += (instance,)
        expected_specs: Set[InstanceSpec] = {node.metric_spec, node.order_by_spec}.union(node.partition_by_specs)
        assert metric_instance and order_by_instance and partition_by_instances, (
            "Did not receive appropriate instances to render SQL for WindowReaggregationNode. Expected instances matching "
            f"specs: {expected_specs}. Got: {parent_instance_set.as_tuple}."
        )

        cumulative_type_params = self._metric_lookup.get_metric(
            metric_instance.spec.reference
        ).type_params.cumulative_type_params
        sql_window_function = SqlWindowFunction.get_window_function_for_period_agg(
            cumulative_type_params.period_agg
            if cumulative_type_params and cumulative_type_params.period_agg
            else PeriodAggregation.FIRST
        )
        order_by_args = []
        if sql_window_function.requires_ordering:
            order_by_args.append(
                SqlWindowOrderByArgument(
                    expr=SqlColumnReferenceExpression.from_column_reference(
                        table_alias=parent_data_set_alias,
                        column_name=order_by_instance.associated_column.column_name,
                    ),
                )
            )
        metric_select_column = SqlSelectColumn(
            expr=SqlWindowFunctionExpression.create(
                sql_function=sql_window_function,
                sql_function_args=[
                    SqlColumnReferenceExpression.from_column_reference(
                        table_alias=parent_data_set_alias, column_name=metric_instance.associated_column.column_name
                    )
                ],
                partition_by_args=[
                    SqlColumnReferenceExpression.from_column_reference(
                        table_alias=parent_data_set_alias,
                        column_name=partition_by_instance.associated_column.column_name,
                    )
                    for partition_by_instance in partition_by_instances
                ],
                order_by_args=order_by_args,
            ),
            column_alias=metric_instance.associated_column.column_name,
        )

        # Order by instance should not be included in the output dataset because it was not requested in the query.
        output_instance_set = parent_instance_set.transform(
            SelectElementsTransform(exclude_specs=InstanceSpecSet(time_dimension_specs=(order_by_instance.spec,)))
        )

        resolver = self._intermediate_column_resolver(output_instance_set)
        select_columns = output_instance_set.transform(
            SelectElementsTransform(exclude_specs=InstanceSpecSet(metric_specs=(metric_instance.spec,)))
        ).transform(CreateSelectColumnsForInstances(parent_data_set_alias, resolver)).get_columns() + (
            metric_select_column,
        )
        return SqlDataSet(
            instance_set=output_instance_set,
            sql_select_node=SqlSelectStatementNode.create(
                description="Window Function for Metric Re-aggregation",
                select_columns=select_columns,
                from_source=from_data_set.checked_sql_select_node,
                from_source_alias=parent_data_set_alias,
                # Each row of a period has the same value.
                distinct=True,
            ),
        )

    @staticmethod
    def _make_time_range_comparison_expr(
        table_alias: str,
        column_alias: str,
        source_granularity: Optional[TimeGranularity],
        time_range_constraint: TimeRangeConstraint,
    ) -> SqlExpressionNode:
        """Filter source buckets through the last second of the inclusive range."""
        column = SqlColumnReferenceExpression.from_column_reference(table_alias, column_alias)
        start = time_range_constraint.start_time
        end = time_range_constraint.end_time
        if source_granularity is not None and source_granularity < TimeGranularity.SECOND:
            # Use the last source bucket (e.g. 23:59:59.999) without rounding into the next second.
            # Literal bounds let each dialect match the column type, including BigQuery TIMESTAMP and DATETIME.
            fractional_digits = {
                TimeGranularity.MILLISECOND: 3,
                TimeGranularity.MICROSECOND: 6,
                TimeGranularity.NANOSECOND: 9,
            }[source_granularity]
            start_literal = start.isoformat(sep=" ")
            end_literal = end.strftime(ISO8601_PYTHON_TS_FORMAT) + "." + "9" * fractional_digits
        elif source_granularity is not None and TimeGranularity.DAY.is_smaller_than_or_equal(source_granularity):
            # Calendar buckets start at midnight. A partial first day excludes that midnight.
            # Keep both literals date-only for date columns such as ClickHouse Date32.
            first_date = start.date()
            if start.time() != dt.time.min:
                first_date += dt.timedelta(days=1)
            start_literal = first_date.isoformat()
            end_literal = end.date().isoformat()
        else:
            # Date literals suffice only when both endpoints are midnight.
            time_format = (
                ISO8601_PYTHON_FORMAT if start.time() == end.time() == dt.time.min else ISO8601_PYTHON_TS_FORMAT
            )
            start_literal = start.strftime(time_format)
            end_literal = end.strftime(time_format)

        return SqlBetweenExpression.create(
            column_arg=column,
            start_expr=SqlStringLiteralExpression.create(start_literal),
            end_expr=SqlStringLiteralExpression.create(end_literal),
        )

    def visit_offset_base_grain_by_custom_grain_node(self, node: OffsetBaseGrainByCustomGrainNode) -> SqlDataSet:
        """Builds a query to implement an offset window that uses a custom grain.

        The query implements the offset window by offsetting the custom grain's base grain by the requested number of custom
        grain periods. This offset column will later be joined to the non-offset base grain column in order to offset the
        metric values. The query built by this node will look something like this:

        WITH cte AS (
          SELECT
            ds AS ds__day
            , alien_day AS ds__alien_day
            , FIRST_VALUE(ds) OVER (PARTITION BY alien_day ORDER BY ds) AS ds__alien_day__first_value
            , LAST_VALUE(ds) OVER (PARTITION BY alien_day ORDER BY ds) AS ds__alien_day__last_value
            , ROW_NUMBER() OVER (PARTITION BY alien_day ORDER BY ds) AS ds__day__row_number
          FROM mf_time_spine
        )

        SELECT
          ds__day
          , DATE_TRUNC('day', ds__day__lead) AS booking__ds__day  -- if standard grain was requested
          , EXTRACT(year FROM ds__day__lead) AS metric_time__extract_year  -- if date part was requested
        FROM (
          SELECT
            cte.ds__day AS ds__day
            , CASE
              WHEN ds__alien_day__first_value__offset + INTERVAL (ds__day__row_number - 1) day <= ds__alien_day__last_value__offset
              THEN ds__alien_day__first_value__offset + INTERVAL (ds__day__row_number - 1) day
              ELSE NULL
            END AS ds__day__lead
          FROM cte
          INNER JOIN (
            SELECT
              ds__alien_day
              , LEAD(ds__alien_day__first_value, 1) OVER (ORDER BY ds__alien_day) AS ds__alien_day__first_value__offset
              , LEAD(ds__alien_day__last_value, 1) OVER (ORDER BY ds__alien_day) AS ds__alien_day__last_value__offset
            FROM (
              SELECT
                ds__alien_day
                , ds__alien_day__first_value
                , ds__alien_day__last_value
              FROM cte
              GROUP BY
                ds__alien_day
                , ds__alien_day__first_value
                , ds__alien_day__last_value
            ) a
          ) b
          ON cte.ds__alien_day = b.ds__alien_day
        )
        """
        time_spine_data_set = self.get_output_data_set(node.time_spine_node)
        time_spine_alias = self._next_unique_table_alias()
        offset_window = node.offset_window
        custom_grain_name = offset_window.granularity
        base_grain = ExpandedTimeGranularity.from_time_granularity(
            self._get_time_spine_for_custom_granularity(custom_grain_name).base_granularity
        )
        time_spine = self._get_time_spine_for_custom_granularity(custom_grain_name)
        custom_grain_instance = time_spine_data_set.instance_from_time_dimension_grain_and_date_part(
            time_granularity_name=custom_grain_name, date_part=None
        )
        custom_grain_column_name = custom_grain_instance.associated_column.column_name
        base_grain_instance = time_spine_data_set.instance_from_time_dimension_grain_and_date_part(
            time_granularity_name=time_spine.base_granularity.value, date_part=None
        )
        base_grain_column_name = base_grain_instance.associated_column.column_name

        # Build columns that get start and end of the custom grain period.
        # Ex: FIRST_VALUE(ds) OVER (PARTITION BY fiscal_quarter ORDER BY ds) AS ds__fiscal_quarter__first_value
        new_select_columns: Tuple[SqlSelectColumn, ...] = ()
        bounds_columns: Tuple[SqlSelectColumn, ...] = ()
        bounds_instances: Tuple[TimeDimensionInstance, ...] = ()
        custom_column_expr = SqlColumnReferenceExpression.from_column_reference(
            table_alias=time_spine_alias, column_name=custom_grain_column_name
        )
        base_column_expr = SqlColumnReferenceExpression.from_column_reference(
            table_alias=time_spine_alias, column_name=base_grain_column_name
        )
        for window_func in (SqlWindowFunction.FIRST_VALUE, SqlWindowFunction.LAST_VALUE):
            bounds_instance = custom_grain_instance.with_new_spec(
                new_spec=custom_grain_instance.spec.with_window_functions((window_func,)),
                column_association_resolver=self._column_association_resolver,
            )
            select_column = SqlSelectColumn(
                expr=SqlWindowFunctionExpression.create(
                    sql_function=window_func,
                    sql_function_args=(base_column_expr,),
                    partition_by_args=(custom_column_expr,),
                    order_by_args=(SqlWindowOrderByArgument(base_column_expr),),
                ),
                column_alias=bounds_instance.associated_column.column_name,
            )
            bounds_instances += (bounds_instance,)
            bounds_columns += (select_column,)
            new_select_columns += (select_column,)

        # Build a column that tracks the row number for the base grain column within the custom grain period.
        # This will be offset by 1 to represent the number of base grain periods since the start of the custom grain period.
        # Ex: ROW_NUMBER() OVER (PARTITION BY fiscal_quarter ORDER BY ds) AS ds__day__row_number
        row_number_column = SqlSelectColumn(
            expr=SqlWindowFunctionExpression.create(
                sql_function=SqlWindowFunction.ROW_NUMBER,
                partition_by_args=(custom_column_expr,),
                order_by_args=(SqlWindowOrderByArgument(base_column_expr),),
            ),
            column_alias=self._column_association_resolver.resolve_spec(
                base_grain_instance.spec.with_window_functions((SqlWindowFunction.ROW_NUMBER,))
            ).column_name,
        )
        new_select_columns += (row_number_column,)

        # Built a CTE for the new select statement.
        cte_alias = self._next_unique_cte_alias()
        cte = SqlCteNode.create(
            SqlSelectStatementNode.create(
                description="Get Custom Granularity Bounds",
                select_columns=(
                    SqlSelectColumn(expr=base_column_expr, column_alias=base_grain_column_name),
                    SqlSelectColumn(expr=custom_column_expr, column_alias=custom_grain_column_name),
                )
                + new_select_columns,
                from_source=time_spine_data_set.checked_sql_select_node,
                from_source_alias=time_spine_alias,
            ),
            cte_alias=cte_alias,
        )

        # Create a subquery that gets unique rows for the custom grain and bounds columns.
        # Ex: SELECT first_value, last_value, custom_grain FROM cte GROUP BY first_value, last_value, custom_grain
        unique_rows_columns = tuple(
            SqlSelectColumn.from_column_reference(column_name=column_name, table_alias=cte_alias)
            for column_name in ([custom_grain_column_name] + [col.column_alias for col in bounds_columns])
        )
        unique_rows_alias = self._next_unique_table_alias()
        unique_rows_subquery = SqlSelectStatementNode.create(
            description="Get Unique Rows for Custom Granularity Bounds",
            select_columns=unique_rows_columns,
            from_source=SqlTableNode.create(sql_table=SqlTable(schema_name=None, table_name=cte_alias)),
            from_source_alias=cte_alias,
            group_bys=unique_rows_columns,
        )

        # Build a subquery that offsets the first and last value columns.
        # Order by the first physical date. Fiscal labels need not sort chronologically.
        custom_grain_column = SqlSelectColumn.from_column_reference(
            column_name=custom_grain_column_name, table_alias=unique_rows_alias
        )
        offset_bounds_columns: Tuple[SqlSelectColumn, ...] = ()
        for i in range(len(bounds_columns)):
            bounds_instance = bounds_instances[i]
            bounds_column = bounds_columns[i]
            offset_bounds_instance = bounds_instance.with_new_spec(
                bounds_instance.spec.with_window_functions(
                    (bounds_instance.spec.window_functions + (SqlWindowFunction.LEAD,))
                ),
                column_association_resolver=self._column_association_resolver,
            )
            offset_bounds_columns += (
                SqlSelectColumn(
                    expr=SqlWindowFunctionExpression.create(
                        sql_function=SqlWindowFunction.LEAD,
                        sql_function_args=(
                            bounds_column.reference_from(unique_rows_alias),
                            SqlIntegerExpression.create(node.offset_window.count),
                        ),
                        order_by_args=(SqlWindowOrderByArgument(bounds_columns[0].reference_from(unique_rows_alias)),),
                    ),
                    column_alias=offset_bounds_instance.associated_column.column_name,
                ),
            )
        first_value_offset_column, last_value_offset_column = offset_bounds_columns
        offset_bounds_subquery_alias = self._next_unique_table_alias()
        offset_bounds_subquery = SqlSelectStatementNode.create(
            description="Offset Custom Granularity Bounds",
            select_columns=(custom_grain_column, first_value_offset_column, last_value_offset_column),
            from_source=unique_rows_subquery,
            from_source_alias=unique_rows_alias,
        )

        # Offset the base column by the requested window. If offset date is not within the offset grain period, use NULL. Ex:
        # CASE
        #   WHEN DATEADD(day, (ds__day__row_number - 1), ds__fiscal_quarter__first_value__offset)
        #     <= ds__fiscal_quarter__last_value__offset
        #   THEN DATEADD(day, (ds__day__row_number - 1), ds__fiscal_quarter__first_value__offset)
        # ELSE NULL
        offset_base_grain_expr = SqlAddTimeExpression.create(
            arg=first_value_offset_column.reference_from(offset_bounds_subquery_alias),
            count_expr=SqlArithmeticExpression.create(
                left_expr=row_number_column.reference_from(cte_alias),
                operator=SqlArithmeticOperator.SUBTRACT,
                right_expr=SqlIntegerExpression.create(1),
            ),
            granularity=base_grain.base_granularity,
        )
        is_below_last_value_expr = SqlComparisonExpression.create(
            left_expr=offset_base_grain_expr,
            comparison=SqlComparison.LESS_THAN_OR_EQUALS,
            right_expr=last_value_offset_column.reference_from(offset_bounds_subquery_alias),
        )
        # LEAD isn't quite accurate here, but this will differentiate the offset instance (and column) from the original one.
        offset_base_column_name = self._column_association_resolver.resolve_spec(
            base_grain_instance.spec.with_window_functions((SqlWindowFunction.LEAD,))
        ).column_name
        offset_base_column = SqlSelectColumn(
            expr=SqlCaseExpression.create(
                when_to_then_exprs={is_below_last_value_expr: offset_base_grain_expr},
                else_expr=SqlNullExpression.create(),
            ),
            column_alias=offset_base_column_name,
        )
        original_base_grain_column = SqlSelectColumn.from_column_reference(
            column_name=base_grain_column_name, table_alias=cte_alias
        )
        join_desc = SqlJoinDescription(
            right_source=offset_bounds_subquery,
            right_source_alias=offset_bounds_subquery_alias,
            join_type=SqlJoinType.INNER,
            on_condition=SqlComparisonExpression.create(
                left_expr=custom_grain_column.reference_from(cte_alias),
                comparison=SqlComparison.EQUALS,
                right_expr=custom_grain_column.reference_from(offset_bounds_subquery_alias),
            ),
        )
        offset_base_grain_subquery = SqlSelectStatementNode.create(
            description=node.description,
            select_columns=(original_base_grain_column, offset_base_column),
            from_source=SqlTableNode.create(sql_table=SqlTable(schema_name=None, table_name=cte_alias)),
            cte_sources=(cte,),
            from_source_alias=cte_alias,
            join_descs=(join_desc,),
            where=self._period_exists(first_value_offset_column),
        )
        offset_base_grain_subquery_alias = self._next_unique_table_alias()

        # Apply standard grains & date parts requested in the query. Use base grain for any custom grains.
        requested_instances: Tuple[TimeDimensionInstance, ...] = ()
        requested_columns: Tuple[SqlSelectColumn, ...] = ()
        offset_base_column_ref = offset_base_column.reference_from(offset_base_grain_subquery_alias)
        for spec in node.required_time_spine_specs:
            new_instance = base_grain_instance.with_new_spec(
                new_spec=spec, column_association_resolver=self._column_association_resolver
            )
            expr = self._custom_offset_expression(spec, offset_base_column_ref, base_grain)
            requested_columns += (SqlSelectColumn(expr=expr, column_alias=new_instance.associated_column.column_name),)
            requested_instances += (new_instance,)

        # Need to keep the non-offset base grain column in the output. This will be used to join to the metric source data set.
        non_offset_base_grain_column = SqlSelectColumn.from_column_reference(
            column_name=base_grain_column_name, table_alias=offset_base_grain_subquery_alias
        )

        return SqlDataSet(
            instance_set=InstanceSet(time_dimension_instances=(base_grain_instance,) + requested_instances),
            sql_select_node=SqlSelectStatementNode.create(
                description="Apply Requested Granularities",
                select_columns=(non_offset_base_grain_column,) + requested_columns,
                from_source=offset_base_grain_subquery,
                from_source_alias=offset_base_grain_subquery_alias,
            ),
        )

    @staticmethod
    def _period_exists(shifted_column: SqlSelectColumn) -> SqlExpressionNode:
        """Drop dates shifted past the last period in the calendar, as a standard offset does."""
        column_name = shifted_column.column_alias
        return SqlStringExpression.create(sql_expr=f"{column_name} IS NOT NULL", used_columns=(column_name,))

    @staticmethod
    def _custom_offset_expression(
        spec: TimeDimensionSpec, shifted_date: SqlExpressionNode, base_grain: ExpandedTimeGranularity
    ) -> SqlExpressionNode:
        """Derive standard grains and date parts from a temporal key, never a display name."""
        if spec.date_part:
            return SqlExtractExpression.create(date_part=spec.date_part, arg=shifted_date)
        if spec.time_granularity == base_grain:
            return shifted_date
        assert spec.base_granularity is not None
        return SqlDateTruncExpression.create(time_granularity=spec.base_granularity, arg=shifted_date)

    def visit_offset_custom_granularity_node(self, node: OffsetCustomGranularityNode) -> SqlDataSet:  # noqa: D102
        """Shift entire periods in physical calendar order, retaining the source date for the fact join."""
        cte_data_set = self.get_output_data_set(node.time_spine_node)
        cte_alias = self._next_unique_cte_alias()
        cte_node = SqlCteNode.create(select_statement=cte_data_set.checked_sql_select_node, cte_alias=cte_alias)
        custom_grain_name = node.offset_window.granularity
        custom_grain_instance = cte_data_set.instance_from_time_dimension_grain_and_date_part(
            time_granularity_name=custom_grain_name, date_part=None
        )

        spine = self._get_time_spine_for_custom_granularity(custom_grain_name)
        base_grain = ExpandedTimeGranularity.from_time_granularity(spine.base_granularity)
        base_grain_instance = cte_data_set.instance_from_time_dimension_grain_and_date_part(
            time_granularity_name=base_grain.name
        )
        base_grain_column = SqlSelectColumn.from_column_reference(
            table_alias=cte_alias, column_name=base_grain_instance.associated_column.column_name
        )
        custom_grain_column = SqlSelectColumn.from_column_reference(
            table_alias=cte_alias, column_name=custom_grain_instance.associated_column.column_name
        )
        period_start = SqlAggregateFunctionExpression.create(SqlFunction.MIN, (base_grain_column.expr,))

        def shift(instance: TimeDimensionInstance, value: SqlExpressionNode) -> SqlSelectColumn:
            return SqlSelectColumn(
                expr=SqlWindowFunctionExpression.create(
                    sql_function=SqlWindowFunction.LEAD,
                    sql_function_args=(value, SqlIntegerExpression.create(node.offset_window.count)),
                    order_by_args=(SqlWindowOrderByArgument(period_start),),
                )
                if node.offset_window.count
                else value,
                column_alias=self._column_association_resolver.resolve_spec(
                    instance.spec.with_window_functions((SqlWindowFunction.LEAD,))
                ).column_name,
            )

        offset_column = shift(custom_grain_instance, custom_grain_column.expr)
        offset_start = shift(base_grain_instance, period_start)
        period_columns: tuple[SqlSelectColumn, ...] = (custom_grain_column, offset_column)
        if any(not spec.has_custom_grain for spec in node.required_time_spine_specs):
            period_columns += (offset_start,)
        subquery = SqlSelectStatementNode.create(
            description="Offset Custom Granularity",
            select_columns=period_columns,
            from_source=SqlTableNode.create(sql_table=SqlTable(schema_name=None, table_name=cte_alias)),
            from_source_alias=cte_alias,
            group_bys=(custom_grain_column,),
        )
        subquery_alias = self._next_unique_table_alias()

        # Build join condition.
        join_desc = SqlJoinDescription(
            right_source=subquery,
            right_source_alias=subquery_alias,
            join_type=SqlJoinType.INNER,
            on_condition=SqlComparisonExpression.create(
                left_expr=custom_grain_column.expr,
                comparison=SqlComparison.EQUALS,
                right_expr=custom_grain_column.reference_from(subquery_alias),
            ),
        )

        offset_column_ref_expr = offset_column.reference_from(subquery_alias)
        table = spine.sql_table
        # Dialects without an expression type function need the source column's catalog identity.
        source_names = (
            table.db_name or "",
            table.schema_name or "",
            table.table_name,
            self._get_custom_granularity_column_name(custom_grain_name),
        )
        period_date = SqlAggregateFunctionExpression.create(
            SqlFunction.CUSTOM_PERIOD_DATE,
            (
                offset_column_ref_expr,
                offset_start.reference_from(subquery_alias),
                *(SqlStringLiteralExpression.create(name.strip('"').replace("'", "''")) for name in source_names),
            ),
        )
        requested_columns: Tuple[SqlSelectColumn, ...] = ()
        requested_instances: Tuple[TimeDimensionInstance, ...] = ()
        for required_spec in node.required_time_spine_specs:
            new_instance = custom_grain_instance.with_new_spec(
                new_spec=required_spec, column_association_resolver=self._column_association_resolver
            )
            requested_instances += (new_instance,)
            requested_columns += (
                SqlSelectColumn(
                    expr=offset_column_ref_expr
                    if required_spec.has_custom_grain
                    else self._custom_offset_expression(required_spec, period_date, base_grain),
                    column_alias=new_instance.associated_column.column_name,
                ),
            )
        return SqlDataSet(
            instance_set=InstanceSet(time_dimension_instances=(base_grain_instance,) + requested_instances),
            sql_select_node=SqlSelectStatementNode.create(
                description="Join Offset Custom Granularity to Base Granularity",
                select_columns=(base_grain_column,) + requested_columns,
                from_source=SqlTableNode.create(sql_table=SqlTable(schema_name=None, table_name=cte_alias)),
                from_source_alias=cte_alias,
                join_descs=(join_desc,),
                cte_sources=(cte_node,),
                where=self._period_exists(offset_column) if node.offset_window.count else None,
            ),
        )
