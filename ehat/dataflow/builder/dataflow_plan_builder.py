from __future__ import annotations

import datetime
import itertools
import logging
import time
from dataclasses import replace
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple, Union

from ehat_semantics.dag.ehat_dag import DagId
from ehat_semantics.dag.id_prefix import StaticIdPrefix
from ehat_semantics.errors.custom_grain_not_supported import error_if_not_standard_grain
from ehat_semantics.errors.error_classes import (
    EhatInternalError,
    InvalidManifestException,
    UnableToSatisfyQueryError,
)
from ehat_semantics.filters.time_constraint import TimeRangeConstraint
from ehat_semantics.model.semantic_manifest_lookup import SemanticManifestLookup
from ehat_semantics.model.semantics.element_filter import GroupByItemSetFilter
from ehat_semantics.model.semantics.metric_lookup import MetricLookup
from ehat_semantics.model.semantics.simple_metric_input import SimpleMetricInput
from ehat_semantics.naming.linkable_spec_name import StructuredLinkableSpecName
from ehat_semantics.query.group_by_item.filter_spec_resolution.filter_location import WhereFilterLocation
from ehat_semantics.query.group_by_item.filter_spec_resolution.filter_spec_lookup import (
    FilterSpecResolutionLookUp,
)
from ehat_semantics.specs.column_assoc import ColumnAssociationResolver
from ehat_semantics.specs.constant_property_spec import ConstantPropertySpec
from ehat_semantics.specs.each_group_by import EachGroupBy
from ehat_semantics.specs.entity_spec import EntitySpec
from ehat_semantics.specs.group_by_metric_spec import GroupByMetricSpec
from ehat_semantics.specs.instance_spec import InstanceSpec, LinkableInstanceSpec
from ehat_semantics.specs.linkable_spec_set import LinkableSpecSet
from ehat_semantics.specs.metadata_spec import MetadataSpec
from ehat_semantics.specs.metric_spec import MetricSpec
from ehat_semantics.specs.non_additive_dimension_spec import NonAdditiveDimensionSpec
from ehat_semantics.specs.order_by_spec import OrderBySpec
from ehat_semantics.specs.query_spec import EhatQuerySpec
from ehat_semantics.specs.simple_metric_input_spec import (
    CumulativeDescription,
    JoinToTimeSpineDescription,
    SimpleMetricInputSpec,
    SimpleMetricRecipe,
)
from ehat_semantics.specs.spec_set import InstanceSpecSet, group_specs_by_type
from ehat_semantics.specs.time_dimension_spec import TimeDimensionSpec
from ehat_semantics.specs.time_window import TimeWindow
from ehat_semantics.specs.where_filter.where_filter_spec import WhereFilterSpec
from ehat_semantics.specs.where_filter.where_filter_spec_factory import WhereFilterSpecFactory
from ehat_semantics.sql.sql_join_type import SqlJoinType
from ehat_semantics.time.dateutil_adjuster import DateutilTimePeriodAdjuster
from ehat_semantics.time.granularity import ExpandedTimeGranularity
from ehat_semantics.time.time_spine_source import TimeSpineSource
from ehat_semantics.toolkit.cache.result_cache import ResultCache
from ehat_semantics.toolkit.collections.ordered_set import FrozenOrderedSet, OrderedSet
from ehat_semantics.toolkit.ehat_graph.path_finding.pathfinder import EhatPathfinder
from ehat_semantics.toolkit.ehat_graph.path_finding.weight_function import EdgeCountWeightFunction
from ehat_semantics.toolkit.ehat_logging.lazy_formattable import LazyFormat
from ehat_semantics.toolkit.ehat_logging.pretty_print import ehat_pformat
from ehat_semantics.toolkit.performance_helpers import ExecutionTimer, ehat_log_duration
from ehat_semantics.toolkit.string_helpers import ehat_indent
from typing_extensions import override

from ehat.dataflow.builder import conversion_offset
from ehat.dataflow.builder.aggregated_dimension_joiner import AggregatedDimensionJoiner
from ehat.dataflow.builder.aggregation_helper import NullFillValueMapping
from ehat.dataflow.builder.builder_cache import (
    DataflowPlanBuilderCache,
    DataflowPlanOptionSet,
    FindSourceNodeRecipeInput,
    FindSourceNodeRecipeResult,
)
from ehat.dataflow.builder.conversion import conversion_aggregation_recipes
from ehat.dataflow.builder.custom_calendar import CustomOffsetProjection, build_period_offset, custom_mappings
from ehat.dataflow.builder.dimension_calculator import DimensionCalculator
from ehat.dataflow.builder.node_evaluator import (
    LinkableInstanceSatisfiabilityEvaluation,
    NodeEvaluatorForLinkableInstances,
)
from ehat.dataflow.builder.offset_input_plan import ShiftedInput, input_offset_stages, offset_input_constraint
from ehat.dataflow.builder.offset_spine_filter import OffsetSpineFilter
from ehat.dataflow.builder.simple_metric_input_spec_properties import SimpleMetricInputSpecProperties
from ehat.dataflow.builder.source_node import SourceNodeBuilder, SourceNodeSet
from ehat.dataflow.builder.source_node_recipe import DimensionCalculationRecipe, SourceNodeRecipe
from ehat.dataflow.builder.time_spine_projection import alias_time_spine, time_spine_projection
from ehat.dataflow.dataflow_plan import (
    DataflowPlan,
    DataflowPlanNode,
)
from ehat.dataflow.nodes.add_generated_uuid import AddGeneratedUuidColumnNode
from ehat.dataflow.nodes.aggregate_simple_metric_inputs import AggregateSimpleMetricInputsNode
from ehat.dataflow.nodes.alias_specs import AliasSpecsNode, SpecToAlias
from ehat.dataflow.nodes.combine_aggregated_outputs import CombineAggregatedOutputsNode
from ehat.dataflow.nodes.compute_metrics import ComputeMetricsNode
from ehat.dataflow.nodes.constrain_time import ConstrainTimeRangeNode
from ehat.dataflow.nodes.filter_elements import SelectorNode
from ehat.dataflow.nodes.join_aggregated_dimensions import AggregatedDimensionJoin, JoinAggregatedDimensionsNode
from ehat.dataflow.nodes.join_conversion_events import JoinConversionEventsNode
from ehat.dataflow.nodes.join_over_time import JoinOverTimeRangeNode
from ehat.dataflow.nodes.join_to_base import JoinDescription, JoinOnEntitiesNode
from ehat.dataflow.nodes.join_to_custom_granularity import JoinToCustomGranularityNode
from ehat.dataflow.nodes.join_to_each import JoinToEachNode
from ehat.dataflow.nodes.join_to_time_spine import JoinToTimeSpineNode
from ehat.dataflow.nodes.metric_time_transform import MetricTimeDimensionTransformNode
from ehat.dataflow.nodes.min_max import MinMaxNode
from ehat.dataflow.nodes.offset_base_grain_by_custom_grain import OffsetBaseGrainByCustomGrainNode
from ehat.dataflow.nodes.order_by_limit import OrderByLimitNode
from ehat.dataflow.nodes.read_sql_source import ReadSqlSourceNode
from ehat.dataflow.nodes.semi_additive_join import SemiAdditiveJoinNode
from ehat.dataflow.nodes.where_filter import WhereFilterNode
from ehat.dataflow.nodes.window_reaggregation_node import WindowReaggregationNode
from ehat.dataflow.nodes.write_to_data_table import WriteToResultDataTableNode
from ehat.dataflow.optimizer.dataflow_optimizer_factory import (
    DataflowPlanOptimization,
    DataflowPlanOptimizerFactory,
)
from ehat.dataset.dataset_classes import DataSet
from ehat.metric_evaluation.dfs_me_planner import DepthFirstSearchMetricEvaluationPlanner
from ehat.metric_evaluation.me_plan_table_formatter import MetricEvaluationPlanTableFormatter
from ehat.metric_evaluation.metric_query_helper import MetricQueryHelper, OffsetInputAlignment
from ehat.metric_evaluation.metric_query_planner import MetricEvaluationPlanner
from ehat.metric_evaluation.passthrough.passthrough_me_planner import PassThroughMetricEvaluationPlanner
from ehat.metric_evaluation.plan.me_edges import MetricQueryDependencyEdge
from ehat.metric_evaluation.plan.me_labels import TopLevelQueryLabel
from ehat.metric_evaluation.plan.me_nodes import (
    ConversionMetricQueryNode,
    CumulativeMetricQueryNode,
    DerivedMetricsQueryNode,
    MetricQueryNode,
    MetricQueryNodeVisitor,
    SimpleMetricsQueryNode,
    TopLevelQueryNode,
)
from ehat.metric_evaluation.plan.me_path import MutableMetricEvaluationPath
from ehat.metric_evaluation.plan.me_plan import (
    MetricEvaluationPlan,
)
from ehat.metric_evaluation.plan.query_element import MetricQueryElement, MetricQueryPropertySet
from ehat.plan_conversion.node_processor import (
    PredicateInputType,
    PredicatePushdownState,
    PreJoinNodeProcessor,
)
from ehat.plan_conversion.to_sql_plan.dataflow_to_subquery import DataflowNodeToSqlSubqueryVisitor
from ehat.protocols.sql_engine_features import SqlEngineFeatures
from ehat_semantic_interfaces import type_enums
from ehat_semantic_interfaces.protocols.metric import (
    ConstantPropertyInput,
    ConversionTypeParams,
    MetricType,
)
from ehat_semantic_interfaces.references import EntityReference, MetricReference
from ehat_semantic_interfaces.type_enums.aggregation_type import AggregationType
from ehat_semantic_interfaces.type_enums.time_granularity import TimeGranularity
from ehat_semantic_interfaces.validations.unique_valid_name import EhatReservedKeywords

logger = logging.getLogger(__name__)


class DataflowPlanBuilder:
    """Builds a dataflow plan to satisfy a given query."""

    def __init__(  # noqa: D107
        self,
        source_node_set: SourceNodeSet,
        semantic_manifest_lookup: SemanticManifestLookup,
        node_output_resolver: DataflowNodeToSqlSubqueryVisitor,
        column_association_resolver: ColumnAssociationResolver,
        source_node_builder: SourceNodeBuilder,
        dataflow_plan_builder_cache: Optional[DataflowPlanBuilderCache] = None,
        engine_features: SqlEngineFeatures = SqlEngineFeatures(),
    ) -> None:
        self._engine_features = engine_features
        self._semantic_manifest_lookup = semantic_manifest_lookup
        self._semantic_model_lookup = semantic_manifest_lookup.semantic_model_lookup
        self._metric_lookup = semantic_manifest_lookup.metric_lookup
        self._manifest_object_lookup = semantic_manifest_lookup.manifest_object_lookup

        self._metric_time_dimension_reference = DataSet.metric_time_dimension_reference()
        self._source_node_set = source_node_set
        self._column_association_resolver = column_association_resolver
        self._node_data_set_resolver = node_output_resolver
        self._aggregated_dimension_joiner = AggregatedDimensionJoiner(semantic_manifest_lookup, node_output_resolver)
        self._dimension_calculator = DimensionCalculator(semantic_manifest_lookup.top_level_dimension_lookup)
        self._source_node_builder = source_node_builder
        self._time_period_adjuster = DateutilTimePeriodAdjuster()
        self._cache = dataflow_plan_builder_cache or DataflowPlanBuilderCache()
        self._metric_evaluation_plan_formatter = MetricEvaluationPlanTableFormatter()
        self._query_helper = MetricQueryHelper(metric_lookup=semantic_manifest_lookup.metric_lookup)

    def build_plan(
        self,
        query_spec: EhatQuerySpec,
        output_selection_specs: Optional[InstanceSpecSet] = None,
        optimizations: FrozenSet[DataflowPlanOptimization] = DataflowPlanOptimization.all_optimizations(),
        me_plan_override: Optional[MetricEvaluationPlan] = None,
    ) -> DataflowPlan:
        """Generate a plan for reading the results of a query with the given spec into a data_table.

        All optimizations are applied by default. Pass an empty set to get the plan as built, e.g. to trace which source
        rows feed an output row.
        """
        option_set = DataflowPlanOptionSet(
            optimizations=frozenset(optimizations),
            output_group_by_metric_instances=False,
        )
        metrics_output_node = self._build_query_output_node(
            query_spec=query_spec,
            option_set=option_set,
            me_plan_override=me_plan_override,
        )

        if output_selection_specs is not None:
            metrics_output_node = SelectorNode.create(
                parent_node=metrics_output_node, include_specs=output_selection_specs
            )

        sink_node = DataflowPlanBuilder.build_sink_node(
            parent_node=metrics_output_node,
            desired_output_metric_specs=query_spec.metric_specs,
            desired_output_group_by_item_specs=(
                query_spec.dimension_specs + query_spec.time_dimension_specs + query_spec.entity_specs
            ),
            order_by_specs=query_spec.order_by_specs,
            limit=query_spec.limit,
        )

        plan_id = DagId.from_id_prefix(StaticIdPrefix.DATAFLOW_PLAN_PREFIX)
        plan = DataflowPlan(sink_nodes=[sink_node], plan_id=plan_id)
        optimized_plan = self._optimize_plan(plan=plan, option_set=option_set)
        logger.debug(
            LazyFormat(
                "Generated final plan",
                node_count=optimized_plan.node_count,
                sink_node_id=optimized_plan.sink_node.node_id,
            )
        )
        return optimized_plan

    def _build_query_output_node(
        self,
        query_spec: EhatQuerySpec,
        option_set: DataflowPlanOptionSet,
        me_plan_override: Optional[MetricEvaluationPlan] = None,
    ) -> DataflowPlanNode:
        """Build SQL output node from query inputs. May be used to build query DFP or source node.

        If `me_plan_override` is provided, it's used instead of generating one (for testing).
        """
        for metric_spec in query_spec.metric_specs:
            if (
                len(metric_spec.where_filter_specs) > 0
                or metric_spec.offset_to_grain is not None
                or metric_spec.offset_window is not None
            ):
                raise ValueError(
                    f"The metric specs in the query spec should not contain any metric modifiers. Got: {metric_spec}"
                )

        filter_spec_factory = WhereFilterSpecFactory(
            column_association_resolver=self._column_association_resolver,
            spec_resolution_lookup=query_spec.filter_spec_resolution_lookup,
            custom_grain_names=self._semantic_model_lookup.custom_granularity_names,
        )

        query_level_filter_specs = tuple(
            filter_spec_factory.create_from_where_filter_intersection(
                filter_location=WhereFilterLocation.for_query(
                    tuple(metric_spec.reference for metric_spec in query_spec.metric_specs)
                ),
                filter_intersection=query_spec.filter_intersection,
            )
        )

        option_set = replace(
            option_set, query_filter_specs=query_level_filter_specs, each_group_bys=query_spec.each_group_bys
        )
        predicate_pushdown_state = PredicatePushdownState.create(
            time_range_constraint=query_spec.time_range_constraint,
            where_filter_specs=(),
            pushdown_enabled_types=frozenset({PredicateInputType.TIME_RANGE_CONSTRAINT}),
        )

        metric_specs = tuple(
            MetricSpec.create(
                element_name=metric_spec.element_name,
                where_filter_specs=query_level_filter_specs,
            )
            for metric_spec in query_spec.metric_specs
        )

        group_by_item_specs_without_aliases = query_spec.linkable_specs.without_aliases

        if me_plan_override is None:
            me_planner: MetricEvaluationPlanner
            if DataflowPlanOptimization.PASSTHROUGH_METRIC_EVALUATION in option_set.optimizations:
                me_planner = PassThroughMetricEvaluationPlanner(
                    manifest_object_lookup=self._manifest_object_lookup,
                    metric_lookup=self._metric_lookup,
                    column_association_resolver=self._column_association_resolver,
                )
            else:
                me_planner = DepthFirstSearchMetricEvaluationPlanner(
                    manifest_object_lookup=self._manifest_object_lookup,
                    metric_lookup=self._metric_lookup,
                    column_association_resolver=self._column_association_resolver,
                )

            me_plan_override = me_planner.build_plan(
                metric_specs=metric_specs,
                group_by_item_specs=group_by_item_specs_without_aliases.as_tuple,
                predicate_pushdown_state=predicate_pushdown_state,
                filter_spec_factory=filter_spec_factory,
            )
            logger.debug(
                LazyFormat(
                    "Generated metric evaluation plan",
                    planner_class=me_planner.__class__.__name__,
                    me_plan=lambda: self._metric_evaluation_plan_formatter.format_plan(me_plan_override),
                )
            )
        else:
            logger.debug(
                LazyFormat(
                    "Using provided metric evaluation plan",
                    me_plan=lambda: self._metric_evaluation_plan_formatter.format_plan(me_plan_override),
                )
            )
        # To convert the metric evaluation plan to a dataflow plan, visit the nodes in the metric evaluation plan in
        # DFS order i.e. for a given evaluation plan node A, convert the sources of A to the corresponding dataflow,
        # then use those converted nodes as inputs to build the dataflow that corresponds to A.
        top_level_query_node = me_plan_override.node_with_label(TopLevelQueryLabel.get_instance())
        # On visit, the metric evaluation plan node is mapped to a dataflow branch and stored here.
        query_node_to_dataflow_node: dict[MetricQueryNode, DataflowPlanNode] = {}

        # Handling of `output_group_by_metric_instances` is currently odd because the flag only applies to the direct
        # source nodes of the query node. This needs to be simplified by changing how
        # `output_group_by_metric_instances` is implemented to use a dedicated dataflow node.
        nodes_to_output_group_by_metric_instances: set[MetricQueryNode] = set()
        if option_set.output_group_by_metric_instances:
            nodes_to_output_group_by_metric_instances.update(me_plan_override.successors(top_level_query_node))

        simple_metric_node_cache: ResultCache[MetricQueryElement, DataflowPlanNode] = ResultCache()
        # Instead of the pathfinder, this could also be handled using a recursive function, but having the path can
        # aid debugging.
        pathfinder: EhatPathfinder[
            MetricQueryNode, MetricQueryDependencyEdge, MutableMetricEvaluationPath
        ] = EhatPathfinder()
        weight_function: EdgeCountWeightFunction[
            MetricQueryNode, MetricQueryDependencyEdge, MutableMetricEvaluationPath
        ] = EdgeCountWeightFunction()

        mutable_path = MutableMetricEvaluationPath.create(top_level_query_node)
        for path in pathfinder.find_paths_dfs(
            graph=me_plan_override,
            initial_path=mutable_path,
            target_nodes=None,
            weight_function=weight_function,
            max_path_weight=MetricEvaluationPlan.MAX_METRIC_DEFINITION_RECURSION_DEPTH,
        ):
            if len(path.nodes) == 0:
                raise EhatInternalError(LazyFormat("DFS traversal should have yielded non-empty paths", path=path))
            current_query_node = path.nodes[-1]

            if current_query_node in query_node_to_dataflow_node:
                continue

            input_dataflow_plan_nodes: list[DataflowPlanNode] = []
            for source_query_node in me_plan_override.source_nodes(current_query_node):
                input_dataflow_plan_node = query_node_to_dataflow_node.get(source_query_node)
                if input_dataflow_plan_node is None:
                    raise EhatInternalError(
                        LazyFormat(
                            "A dataflow node has not been generated for given metric evaluation node. This indicates an"
                            " error in traversal.",
                            source_query_node=source_query_node,
                            valid_nodes=query_node_to_dataflow_node.keys(),
                        )
                    )
                input_dataflow_plan_nodes.append(input_dataflow_plan_node)

            dataflow_plan_node = current_query_node.accept(
                DataflowPlanBuilder._EvaluationNodeToDataflowNodeConverter(
                    dataflow_plan_builder=self,
                    filter_spec_factory=filter_spec_factory,
                    input_dataflow_plan_nodes=input_dataflow_plan_nodes,
                    option_set=option_set.with_output_group_by_metric_instances(
                        current_query_node in nodes_to_output_group_by_metric_instances
                    ),
                    simple_metric_node_cache=simple_metric_node_cache,
                )
            )
            query_node_to_dataflow_node[current_query_node] = dataflow_plan_node

        output_node = query_node_to_dataflow_node.get(top_level_query_node)

        if output_node is None:
            raise RuntimeError(
                LazyFormat(
                    "A dataflow plan node was not created for the top level query node."
                    " This indicates an error in graph traversal.",
                    top_level_query_node=top_level_query_node,
                    mapped_query_nodes=list(query_node_to_dataflow_node),
                )
            )

        # A source query can also have metrics that are only inputs for other source queries.
        requested_metric_specs = top_level_query_node.output_metric_specs
        if any(
            metric_spec not in requested_metric_specs
            for source_query_node in me_plan_override.source_nodes(top_level_query_node)
            for metric_spec in source_query_node.output_metric_specs
        ):
            output_spec_set = self._node_data_set_resolver.get_output_data_set(output_node).instance_set.spec_set
            output_node = SelectorNode.create(
                parent_node=output_node,
                include_specs=replace(
                    output_spec_set,
                    metric_specs=tuple(spec for spec in output_spec_set.metric_specs if spec in requested_metric_specs),
                ),
            )

        return output_node

    def _optimize_plan(self, plan: DataflowPlan, option_set: DataflowPlanOptionSet) -> DataflowPlan:
        optimizer_factory = DataflowPlanOptimizerFactory(
            node_data_set_resolver=self._node_data_set_resolver,
            semantic_manifest_lookup=self._semantic_manifest_lookup,
            column_association_resolver=self._column_association_resolver,
            engine_features=self._engine_features,
        )
        for optimizer in optimizer_factory.get_optimizers(option_set.optimizations):
            logger.debug(LazyFormat(lambda: f"Applying optimizer: {optimizer.__class__.__name__}"))
            try:
                plan = optimizer.optimize(plan)
                logger.debug(
                    LazyFormat(
                        "Applied optimizer to dataflow plan",
                        optimizer=optimizer.__class__.__name__,
                        node_count=plan.node_count,
                        sink_node_id=plan.sink_node.node_id,
                    )
                )
            except Exception:
                logger.exception(f"Got an exception applying {optimizer.__class__.__name__}")

        return plan

    def _get_minimum_metric_time_spec_for_metric(self, metric_reference: MetricReference) -> TimeDimensionSpec:
        """Gets the minimum metric time spec for the given metric reference."""
        min_granularity = ExpandedTimeGranularity.from_time_granularity(
            self._metric_lookup.get_min_queryable_time_granularity(metric_reference)
        )
        return DataSet.metric_time_dimension_spec(min_granularity)

    def _build_aggregated_conversion_node(
        self,
        metric_spec: MetricSpec,
        base_simple_metric_recipe: SimpleMetricRecipe,
        conversion_simple_metric_recipe: SimpleMetricRecipe,
        calculation: type_enums.ConversionCalculationType,
        option_set: DataflowPlanOptionSet,
        entity_spec: EntitySpec,
        window: Optional[TimeWindow],
        queried_linkable_specs: LinkableSpecSet,
        predicate_pushdown_state: PredicatePushdownState,
        constant_properties: Optional[Sequence[ConstantPropertyInput]] = None,
    ) -> DataflowPlanNode:
        """Builds a node that contains aggregated values of conversions and opportunities."""
        # Only opportunities inherit the requested date range. A qualifying conversion
        # can happen after that range but still fall within its opportunity's window.
        disabled_pushdown_state = PredicatePushdownState.with_pushdown_disabled()

        # The time range and the filters in the query select the opportunities to show. They can't change which
        # opportunity gets a conversion, so apply them after the match. e.g. for a free signup on January 3, a paid signup on
        # January 7, and a purchase on January 7, neither a range that ends on January 6 nor a filter for free signups may
        # move the purchase to the January 3 signup.
        # Only the start of the range is safe to apply early, as the match prefers later opportunities.
        time_range_constraint = predicate_pushdown_state.time_range_constraint
        time_range_only_pushdown_state = PredicatePushdownState.create(
            time_range_constraint=time_range_constraint,
            where_filter_specs=tuple(),
            pushdown_enabled_types=frozenset([PredicateInputType.TIME_RANGE_CONSTRAINT]),
        )
        match_pushdown_state = PredicatePushdownState.create(
            time_range_constraint=TimeRangeConstraint(
                start_time=time_range_constraint.start_time, end_time=TimeRangeConstraint.ALL_TIME_END()
            )
            if time_range_constraint is not None
            else None,
            where_filter_specs=tuple(),
            pushdown_enabled_types=frozenset([PredicateInputType.TIME_RANGE_CONSTRAINT]),
        )

        # Keep the event predicates separate from filters used to fill dates after aggregation.
        base_filters = base_simple_metric_recipe.combined_filter_specs
        conversion_filters = conversion_simple_metric_recipe.pre_aggregation_filter_specs
        # Filters in metric definitions select which opportunities can get a conversion. A filter that is listed more often
        # than in the query is also in a definition.
        event_filter_specs = base_simple_metric_recipe.pre_aggregation_filter_specs
        filter_specs_after_match = tuple(
            filter_spec
            for filter_spec in option_set.query_filter_specs
            if 0 < event_filter_specs.count(filter_spec) <= option_set.query_filter_specs.count(filter_spec)
        )
        base_simple_metric_recipe, matched_aggregation_recipe = conversion_aggregation_recipes(
            recipe=conversion_simple_metric_recipe,
            base_recipe=base_simple_metric_recipe,
            query_helper=self._query_helper,
        )

        # The groups of an `EACH(...)` are joined when matched events are aggregated, so that an event is matched once.
        base_required_linkable_specs = self.__get_required_linkable_specs(
            queried_linkable_specs=queried_linkable_specs,
            filter_specs=base_filters,
            each_group_bys=option_set.each_group_bys,
        )
        base_spec = SimpleMetricInputSpec(
            element_name=base_simple_metric_recipe.simple_metric_input.name,
        )

        base_source_node_recipe = self._find_source_node_recipe(
            FindSourceNodeRecipeInput(
                simple_metric_input_specs=(
                    SimpleMetricInputSpec(
                        element_name=base_simple_metric_recipe.simple_metric_input.name,
                    ),
                ),
                predicate_pushdown_state=match_pushdown_state,
                linkable_spec_set=base_required_linkable_specs,
                optimizations=option_set.optimizations,
            )
        )
        logger.debug(
            LazyFormat("Got recipe for base input metric aggregation", base_source_node_recipe=base_source_node_recipe)
        )
        conversion_spec = SimpleMetricInputSpec(
            element_name=conversion_simple_metric_recipe.simple_metric_input.name,
        )
        conversion_required_specs = self.__get_required_linkable_specs(
            queried_linkable_specs=LinkableSpecSet(), filter_specs=conversion_filters
        )
        conversion_source_node_recipe = self._find_source_node_recipe(
            FindSourceNodeRecipeInput(
                simple_metric_input_specs=(conversion_spec,),
                predicate_pushdown_state=disabled_pushdown_state,
                linkable_spec_set=conversion_required_specs,
                optimizations=option_set.optimizations,
            )
        )
        logger.debug(
            LazyFormat(
                lambda: f"Recipe for input conversion metric aggregation:\n{ehat_pformat(conversion_source_node_recipe)}"
            )
        )
        if base_source_node_recipe is None:
            raise UnableToSatisfyQueryError(
                f"Unable to join all items in request. Measure: {base_simple_metric_recipe}; Specs to join: {base_required_linkable_specs}"
            )
        if conversion_source_node_recipe is None:
            raise UnableToSatisfyQueryError(
                f"Unable to build dataflow plan for input conversion metric: {conversion_simple_metric_recipe}"
            )

        # Rates need a denominator and grouped counts need groups with no conversions. For a
        # single count the opportunities are only needed for event attribution below.
        aggregated_base_metric_input_node = None
        if calculation != type_enums.ConversionCalculationType.CONVERSIONS or queried_linkable_specs:
            aggregated_base_metric_input_node = self.build_aggregated_simple_metric_input(
                simple_metric_recipe=base_simple_metric_recipe,
                predicate_pushdown_state=predicate_pushdown_state,
                option_set=option_set,
            )

        # Get the time dimension used to calculate the conversion window
        # Currently, both the base/conversion input metrics uses metric_time as it's the default agg time dimension.
        # However, eventually, there can be user-specified time dimensions used for this calculation.
        min_metric_time_spec = self._get_minimum_metric_time_spec_for_metric(metric_spec.reference)

        # Filter the source nodes with only the required specs needed for the calculation
        constant_property_specs = []
        # The match uses a grain that both events have. The base event can have a finer one, which is needed to find the
        # latest event. e.g. for hourly signups and daily purchases, the last signup of the day.
        base_metric_time_spec = DataSet.metric_time_dimension_spec(
            ExpandedTimeGranularity.from_time_granularity(
                base_simple_metric_recipe.simple_metric_input.agg_time_dimension_grain
            )
        )
        required_local_specs = [base_spec, entity_spec, min_metric_time_spec, base_metric_time_spec] + list(
            base_source_node_recipe.required_local_linkable_specs.as_tuple
        )
        for constant_property in constant_properties or []:
            base_property_spec = self._semantic_model_lookup.get_element_spec_for_name(constant_property.base_property)
            conversion_property_spec = self._semantic_model_lookup.get_element_spec_for_name(
                constant_property.conversion_property
            )
            required_local_specs.append(base_property_spec)
            constant_property_specs.append(
                ConstantPropertySpec(base_spec=base_property_spec, conversion_spec=conversion_property_spec)
            )

        # Filter before UUID assignment and attribution. Only the matching keys and value survive the
        # join, and metric_time will refer to the base event afterwards.
        conversion_source = conversion_source_node_recipe.source_node
        if conversion_filters:
            conversion_source = self._build_pre_aggregation_plan(
                source_node=conversion_source,
                join_targets=conversion_source_node_recipe.join_targets,
                dimension_calculations=conversion_source_node_recipe.dimension_calculations,
                specs_to_keep_for_aggregation=InstanceSpecSet.create_from_specs(
                    (
                        conversion_spec,
                        entity_spec,
                        min_metric_time_spec,
                        *(prop.conversion_spec for prop in constant_property_specs),
                    )
                ),
                custom_granularity_specs=conversion_required_specs.time_dimension_specs_with_custom_grain,
                where_filter_specs=conversion_filters,
            )
        unaggregated_conversion_input_metric_node = AddGeneratedUuidColumnNode.create(parent_node=conversion_source)

        # Build the unaggregated base input metric node for computing conversions
        unaggregated_base_input_metric_node = self._build_pre_aggregation_plan(
            source_node=base_source_node_recipe.source_node,
            join_targets=base_source_node_recipe.join_targets,
            dimension_calculations=base_source_node_recipe.dimension_calculations,
            specs_to_keep_for_aggregation=group_specs_by_type(required_local_specs)
            .merge(base_required_linkable_specs.as_instance_spec_set)
            .dedupe(),
            custom_granularity_specs=base_required_linkable_specs.time_dimension_specs_with_custom_grain,
            where_filter_specs=tuple(
                filter_spec for filter_spec in base_filters if filter_spec not in filter_specs_after_match
            ),
        )

        # Gets the successful conversions using JoinConversionEventsNode
        # The base events are only constrained by the start of the time range. Both the base and conversion events could be
        # constrained further, where we adjust the end of the time range by the window size similar to cumulative, but
        # adjusted in the opposite direction.
        join_conversion_node: DataflowPlanNode = JoinConversionEventsNode.create(
            base_node=unaggregated_base_input_metric_node,
            base_time_dimension_spec=min_metric_time_spec,
            conversion_node=unaggregated_conversion_input_metric_node,
            conversion_simple_metric_input_spec=conversion_spec,
            conversion_time_dimension_spec=min_metric_time_spec,
            unique_identifier_keys=(MetadataSpec(EhatReservedKeywords.MF_INTERNAL_UUID.value),),
            entity_spec=entity_spec,
            window=window,
            constant_properties=constant_property_specs,
        )
        if filter_specs_after_match:
            join_conversion_node = WhereFilterNode.create(
                parent_node=join_conversion_node, filter_specs=filter_specs_after_match
            )
        if time_range_constraint is not None:
            join_conversion_node = ConstrainTimeRangeNode.create(
                parent_node=join_conversion_node, time_range_constraint=time_range_constraint
            )

        # Aggregate the conversion events with the JoinConversionEventsNode as the source node.
        recipe_with_join_conversion_source_node = SourceNodeRecipe(
            source_node=join_conversion_node,
            required_local_linkable_specs=queried_linkable_specs,
            join_linkable_instances_recipes=(),
            all_linkable_specs_required_for_source_nodes=queried_linkable_specs,
        )
        # Matched events now carry the opportunity date. Bounds apply to any newly filled
        # dates on the output spine, never to the purchase dates used for attribution.
        aggregated_conversions_node = self.build_aggregated_simple_metric_input(
            simple_metric_recipe=matched_aggregation_recipe,
            predicate_pushdown_state=time_range_only_pushdown_state,
            option_set=option_set,
            source_node_recipe=recipe_with_join_conversion_source_node,
        )

        if aggregated_base_metric_input_node is None:
            return aggregated_conversions_node

        return CombineAggregatedOutputsNode.create(
            parent_nodes=(aggregated_base_metric_input_node, aggregated_conversions_node)
        )

    def _build_conversion_metric_output_node(
        self,
        metric_spec: MetricSpec,
        query_properties: MetricQueryPropertySet,
        filter_spec_factory: WhereFilterSpecFactory,
        option_set: DataflowPlanOptionSet,
    ) -> DataflowPlanNode:
        """Compute the conversion before applying any offset and output constraints."""
        queried_linkable_specs = query_properties.group_by_item_spec_set
        predicate_pushdown_state = query_properties.predicate_pushdown_state
        offsets = ((metric_spec,) if metric_spec.has_time_offset else ()) + query_properties.input_offsets
        metric_reference = metric_spec.reference
        metric = self._metric_lookup.get_metric(metric_reference)
        conversion_type_params = metric.type_params.conversion_type_params
        assert conversion_type_params, "A conversion metric should have type_params.conversion_type_params defined."

        # This is the filter that's defined for the conversion metric in the configs.
        metric_definition_filter_specs = filter_spec_factory.create_from_where_filter_intersection(
            filter_location=WhereFilterLocation.for_metric(metric_spec.reference),
            filter_intersection=metric.filter,
        )
        # With an offset, dates are filtered after the shift. Other filters apply to the opportunities, so that the
        # shifted rate has the same value as the rate without an offset.
        offset_filter_splits = tuple(
            self._query_helper.split_filters_by_aggregation_time_dimension_references(
                metric_reference=metric_reference, filter_specs=offset.where_filter_specs
            )
            for offset in offsets
        )
        base_filters = (() if metric_spec.has_time_offset else tuple(metric_spec.where_filter_specs)) + tuple(
            predicate
            for split in offset_filter_splits
            for predicate in split.filters_without_agg_time_dimension_references
        )
        if offsets:
            # The query's date filters don't reach the opportunities, so a date filter there is from a metric definition.
            option_set = replace(
                option_set,
                query_filter_specs=self._query_helper.split_filters_by_aggregation_time_dimension_references(
                    metric_reference=metric_reference, filter_specs=option_set.query_filter_specs
                ).filters_without_agg_time_dimension_references,
            )
        base_metric_recipe, conversion_metric_recipe = self._build_input_recipes_for_conversion_metric(
            metric_reference=metric_spec.reference,
            conversion_type_params=conversion_type_params,
            filter_spec_factory=filter_spec_factory,
            descendant_filter_specs=tuple(metric_definition_filter_specs) + base_filters,
            query_filter_specs=option_set.query_filter_specs,
            queried_linkable_specs=queried_linkable_specs,
        )
        # TODO: [custom granularity] change this to an assertion once we're sure there aren't exceptions
        if not StructuredLinkableSpecName.from_name(
            qualified_name=conversion_type_params.entity, custom_granularity_names=()
        ).is_element_name:
            logger.warning(
                LazyFormat(
                    lambda: f"Found additional annotations in type param entity name `{conversion_type_params.entity}`, which "
                    "should be a simple element name reference. This should have been blocked by model validation!"
                )
            )
        entity_spec = EntitySpec(element_name=conversion_type_params.entity, entity_links=())
        logger.debug(
            LazyFormat(
                "Building aggregated conversion node",
                metric_spec=metric_spec,
                base_metric_recipe=base_metric_recipe,
                conversion_metric_recipe=conversion_metric_recipe,
                entity_spec=entity_spec,
            )
        )

        aggregated_conversion_node = self._build_aggregated_conversion_node(
            metric_spec=metric_spec,
            base_simple_metric_recipe=base_metric_recipe,
            conversion_simple_metric_recipe=conversion_metric_recipe,
            calculation=conversion_type_params.calculation,
            option_set=option_set,
            queried_linkable_specs=queried_linkable_specs,
            predicate_pushdown_state=(
                PredicatePushdownState.with_pushdown_disabled() if offsets else predicate_pushdown_state
            ),
            entity_spec=entity_spec,
            window=TimeWindow.create_from_dsi_time_window(conversion_type_params.window)
            if conversion_type_params.window is not None
            else None,
            constant_properties=conversion_type_params.constant_properties,
        )

        computed_node: DataflowPlanNode = self.build_computed_metrics_node(
            metric_spec=metric_spec,
            aggregated_node=aggregated_conversion_node,
            option_set=option_set,
            aggregated_to_elements=set(queried_linkable_specs.as_tuple),
        )
        # A derived parent may delegate its shift to the inputs. Conversion attribution
        # must finish first, and only the outermost shift uses the query's date bounds.
        time_specs = tuple(base_metric_recipe.queried_agg_time_dimension_specs)
        for index, (offset, filters) in enumerate(zip(offsets, offset_filter_splits)):
            conversion_offset.validate_conversion_offset(metric_spec=offset, time_specs=time_specs, filters=filters)
            computed_node = self._build_time_spine_join_node_for_after_aggregation(
                join_description=JoinToTimeSpineDescription(
                    join_type=SqlJoinType.INNER,
                    offset_window=offset.offset_window,
                    offset_to_grain=offset.offset_to_grain,
                    time_spine_filter_specs=filters.filters_with_only_agg_time_dimension_references,
                ),
                source_node=computed_node,
                dimension_source=computed_node,
                spine_filter=None,
                queried_agg_time_dimension_specs=time_specs,
                time_range_constraint=predicate_pushdown_state.time_range_constraint
                if index == len(offsets) - 1
                else None,
            )
        return computed_node

    def _build_cumulative_metric_output_node(
        self,
        metric_spec: MetricSpec,
        query_properties: MetricQueryPropertySet,
        filter_spec_factory: WhereFilterSpecFactory,
        option_set: DataflowPlanOptionSet,
    ) -> DataflowPlanNode:
        queried_linkable_specs = query_properties.group_by_item_spec_set
        metric_reference = metric_spec.reference
        metric = self._metric_lookup.get_metric(metric_reference)
        if metric.type is not MetricType.CUMULATIVE:
            raise RuntimeError(
                LazyFormat("This method should have been called with a cumulative metric", metric=metric)
            )
        min_metric_time_spec = self._get_minimum_metric_time_spec_for_metric(metric_spec.reference)
        min_granularity = min_metric_time_spec.time_granularity

        queried_agg_time_dimension_specs = FrozenOrderedSet(queried_linkable_specs.time_dimension_specs).intersection(
            self._metric_lookup.get_aggregation_time_dimension_specs(
                metric_reference=metric_spec.reference,
            )
        )

        query_includes_agg_time_dimension_with_min_granularity = False
        for time_dimension_spec in queried_agg_time_dimension_specs:
            if time_dimension_spec.time_granularity == min_granularity:
                query_includes_agg_time_dimension_with_min_granularity = True
                break

        # If a cumulative metric is queried without its minimum granularity, it will need to be aggregated twice:
        # once as a normal metric, and again using a window function to narrow down to one row per granularity period.
        # In this case, add metric time at the default granularity to the linkable specs. It will be used in the order by
        # clause of the window function and later excluded from the output selections.
        requires_window_reaggregation = not (
            query_includes_agg_time_dimension_with_min_granularity or len(queried_agg_time_dimension_specs) == 0
        )
        required_linkable_specs = queried_linkable_specs
        if requires_window_reaggregation:
            required_linkable_specs = queried_linkable_specs.add_specs(time_dimension_specs=(min_metric_time_spec,))

        cumulative_grain_to_date: Optional[TimeGranularity] = None
        if (
            metric.type_params.cumulative_type_params
            and metric.type_params.cumulative_type_params.grain_to_date is not None
        ):
            cumulative_grain_to_date = error_if_not_standard_grain(
                context=f"CumulativeMetric({metric_spec.element_name}).grain_to_date",
                input_granularity=metric.type_params.cumulative_type_params.grain_to_date,
            )

        cumulative_type_params = metric.type_params.cumulative_type_params
        if cumulative_type_params is None:
            raise InvalidManifestException(
                LazyFormat(
                    "`cumulative_type_params` should be set for cumulative metrics",
                    metric=metric,
                )
            )
        cumulative_metric_input = cumulative_type_params.metric
        if cumulative_metric_input is None:
            raise InvalidManifestException(
                LazyFormat(
                    "`metric` should be set for cumulative metrics",
                    metric=metric,
                )
            )

        # This is the filter that's defined for the cumulative metric in the configs.
        metric_definition_filter_specs = filter_spec_factory.create_from_where_filter_intersection(
            filter_location=WhereFilterLocation.for_metric(metric_spec.reference),
            filter_intersection=metric.filter,
        )
        # Legacy measure filters are also normalized to this input, separate from the simple metric's own filter.
        input_metric_filter_specs = filter_spec_factory.create_from_where_filter_intersection(
            filter_location=WhereFilterLocation.for_input_metric(
                input_metric_reference=cumulative_metric_input.as_reference
            ),
            filter_intersection=cumulative_metric_input.filter,
        )
        simple_metric_input = self._manifest_object_lookup.simple_metric_name_to_input[cumulative_metric_input.name]
        simple_metric_filters = self._simple_metric_definition_filters(simple_metric_input, filter_spec_factory)

        simple_metric_recipe = self._build_simple_metric_recipe(
            query_filter_specs=option_set.query_filter_specs,
            simple_metric_input=simple_metric_input,
            queried_linkable_specs=required_linkable_specs,
            child_metric_offset_window=metric_spec.offset_window,
            child_metric_offset_to_grain=metric_spec.offset_to_grain,
            cumulative_description=CumulativeDescription(
                cumulative_window=(
                    TimeWindow.create_from_dsi_time_window(metric.type_params.cumulative_type_params.window)
                    if metric.type_params.cumulative_type_params and metric.type_params.cumulative_type_params.window
                    else None
                ),
                cumulative_grain_to_date=cumulative_grain_to_date,
            ),
            additional_filter_specs=(*metric_definition_filter_specs, *metric_spec.where_filter_specs),
            input_offsets=query_properties.input_offsets,
            filter_spec_factory=filter_spec_factory,
        )
        aggregated_node = self._build_aggregated_simple_metric_input(
            simple_metric_recipe=simple_metric_recipe,
            cumulative_input_filters=(*simple_metric_filters, *input_metric_filter_specs),
            predicate_pushdown_state=query_properties.predicate_pushdown_state,
            input_offsets=query_properties.input_offsets,
            option_set=option_set,
        )
        aggregated_to_elements = set(required_linkable_specs.as_tuple)

        # The simple metric is computed to handle `fill_nulls_with`.
        compute_simple_metric_node = self.build_computed_metrics_node(
            metric_spec=MetricSpec.create(element_name=cumulative_metric_input.name),
            aggregated_node=aggregated_node,
            aggregated_to_elements=aggregated_to_elements,
            # Due to the way that `DataflowNodeToSqlSubqueryVisitor` works, only the outermost
            # `ComputeMetricsNode` should be built with this set.
            option_set=option_set.with_output_group_by_metric_instances(False),
        )

        compute_metrics_node = self.build_computed_metrics_node(
            metric_spec=metric_spec,
            aggregated_node=compute_simple_metric_node,
            aggregated_to_elements=aggregated_to_elements,
            option_set=option_set,
        )

        if requires_window_reaggregation:
            return WindowReaggregationNode.create(
                parent_node=compute_metrics_node,
                metric_spec=metric_spec,
                order_by_spec=min_metric_time_spec,
                partition_by_specs=queried_linkable_specs.as_tuple,
            )

        return compute_metrics_node

    def _find_other_names_in_filters(
        self,
        metric_spec: MetricSpec,
        query_properties: MetricQueryPropertySet,
        filter_spec_factory: WhereFilterSpecFactory,
    ) -> Sequence[LinkableInstanceSpec]:
        """Return the names in filters that are another name for one of the group-by items, if dates are filled."""
        metric = self._metric_lookup.get_metric(metric_spec.reference)
        metric_inputs = MetricLookup.metric_inputs(metric, include_conversion_metric_input=True)
        group_by_specs = query_properties.group_by_item_specs
        name_to_simple_input = self._manifest_object_lookup.simple_metric_name_to_input
        if not any(
            name_to_simple_input[name].join_to_timespine
            for name in (metric.name, *(metric_input.name for metric_input in metric_inputs))
            if name in name_to_simple_input
        ) or group_by_specs.isdisjoint(
            self._metric_lookup.get_aggregation_time_dimension_specs(metric_reference=metric_spec.reference)
        ):
            return ()

        # These metrics have a single input for group-by items.
        (simple_metric,) = self._metric_lookup.get_simple_metrics(metric_spec.reference)
        metric_reference = MetricReference(simple_metric.name)
        locations_and_filters = (
            # The filter of a simple metric itself isn't applied again after the dates are filled.
            *(
                ((WhereFilterLocation.for_metric(metric_spec.reference), metric.filter),)
                if metric.type is not MetricType.SIMPLE
                else ()
            ),
            *(
                (WhereFilterLocation.for_input_metric(metric_input.as_reference), metric_input.filter)
                for metric_input in MetricLookup.metric_inputs(metric, include_conversion_metric_input=False)
            ),
        )
        filter_specs = itertools.chain(
            *(spec.where_filter_specs for spec in (metric_spec, *query_properties.input_offsets)),
            *(
                filter_spec_factory.create_from_where_filter_intersection(
                    filter_location=location, filter_intersection=filter_intersection
                )
                for location, filter_intersection in locations_and_filters
            ),
        )

        def _get_column_spec(spec: LinkableInstanceSpec) -> LinkableInstanceSpec:
            full_spec = self._get_spec_with_full_name(metric_reference, spec)
            *entity_names, element_name = self._metric_lookup.find_column_name(
                simple_metric,
                tuple(entity_link.element_name for entity_link in full_spec.entity_links) + (full_spec.element_name,),
            )
            return replace(
                full_spec,
                element_name=element_name,
                entity_links=tuple(EntityReference(entity_name) for entity_name in entity_names),
            )

        group_by_column_specs = {_get_column_spec(spec) for spec in group_by_specs}
        return tuple(
            dict.fromkeys(
                spec
                for filter_spec in filter_specs
                for spec in filter_spec.linkable_specs
                if spec not in group_by_specs and _get_column_spec(spec) in group_by_column_specs
            )
        )

    def _build_with_filter_names(
        self,
        build_output_node: Callable[[MetricQueryPropertySet], DataflowPlanNode],
        metric_spec: MetricSpec,
        query_properties: MetricQueryPropertySet,
        filter_spec_factory: WhereFilterSpecFactory,
    ) -> DataflowPlanNode:
        """Also group by the filter's name for a group-by item, as filters on filled dates compare the names.

        e.g. a filter for `customer__country` in a query by `order__customer__country`, if that's the path of the metric. Both
        names have the same values, so the groups don't change.
        """
        other_names = self._find_other_names_in_filters(metric_spec, query_properties, filter_spec_factory)
        if not other_names:
            return build_output_node(query_properties)
        group_by_specs = query_properties.group_by_item_specs
        return SelectorNode.create(
            parent_node=build_output_node(
                replace(query_properties, group_by_item_specs=FrozenOrderedSet((*group_by_specs, *other_names)))
            ),
            include_specs=InstanceSpecSet.create_from_specs((metric_spec, *group_by_specs)),
        )

    def _build_simple_metric_output_node(
        self,
        metric_spec: MetricSpec,
        query_properties: MetricQueryPropertySet,
        filter_spec_factory: WhereFilterSpecFactory,
        option_set: DataflowPlanOptionSet,
    ) -> DataflowPlanNode:
        """Builds a node to compute a metric that is not defined from other metrics."""
        queried_linkable_specs = query_properties.group_by_item_spec_set
        metric_reference = metric_spec.reference
        metric = self._metric_lookup.get_metric(metric_reference)
        if metric.type is not MetricType.SIMPLE:
            raise RuntimeError(LazyFormat("This method should have been called with a simple metric", metric=metric))

        simple_metric_recipe = self._build_simple_metric_recipe(
            query_filter_specs=option_set.query_filter_specs,
            simple_metric_input=self._manifest_object_lookup.simple_metric_name_to_input[metric.name],
            queried_linkable_specs=queried_linkable_specs,
            child_metric_offset_window=metric_spec.offset_window,
            child_metric_offset_to_grain=metric_spec.offset_to_grain,
            cumulative_description=None,
            filter_spec_factory=filter_spec_factory,
            additional_filter_specs=metric_spec.where_filter_specs,
            input_offsets=query_properties.input_offsets,
        )

        aggregated_simple_metric_input_node = self._build_aggregated_simple_metric_input(
            simple_metric_recipe=simple_metric_recipe,
            predicate_pushdown_state=query_properties.predicate_pushdown_state,
            input_offsets=query_properties.input_offsets,
            option_set=option_set,
        )

        return self.build_computed_metrics_node(
            metric_spec=metric_spec,
            aggregated_node=aggregated_simple_metric_input_node,
            option_set=option_set,
            aggregated_to_elements=set(queried_linkable_specs.as_tuple),
        )

    def _build_derived_metric_output_node(
        self,
        metric_spec: MetricSpec,
        passthrough_metric_specs: OrderedSet[MetricSpec],
        query_properties: MetricQueryPropertySet,
        option_set: DataflowPlanOptionSet,
        input_dataflow_plan_nodes: Sequence[DataflowPlanNode],
    ) -> DataflowPlanNode:
        logger.debug(LazyFormat("Building derived metric output node", metric_spec=metric_spec))

        queried_linkable_specs = query_properties.group_by_item_spec_set
        input_node = (
            input_dataflow_plan_nodes[0]
            if len(input_dataflow_plan_nodes) == 1
            else CombineAggregatedOutputsNode.create(input_dataflow_plan_nodes)
        )
        output_node: DataflowPlanNode = ComputeMetricsNode.create(
            parent_node=input_node,
            computed_metric_specs=[metric_spec],
            passthrough_metric_specs=tuple(passthrough_metric_specs),
            output_group_by_metric_instances=option_set.output_group_by_metric_instances,
            aggregated_to_elements=set(queried_linkable_specs.as_tuple),
        )

        # A shift spanning multiple input buckets has already been applied to each operand.
        if not metric_spec.has_time_offset or self._query_helper.offset_requires_input_rows(
            metric_spec, query_properties
        ):
            return output_node

        queried_agg_time_dimension_specs = FrozenOrderedSet(queried_linkable_specs.time_dimension_specs).intersection(
            self._metric_lookup.get_aggregation_time_dimension_specs(
                metric_reference=metric_spec.reference,
            )
        )

        if queried_agg_time_dimension_specs:
            output_node = self._build_time_spine_join_node_for_nested_offset(
                queried_agg_time_dimension_specs=tuple(queried_agg_time_dimension_specs),
                queried_linkable_specs=queried_linkable_specs.as_tuple,
                metric_spec=metric_spec,
                time_range_constraint=query_properties.predicate_pushdown_state.time_range_constraint,
                metric_source_node=output_node,
            )

        return output_node

    @ehat_log_duration()
    def build_plan_for_distinct_values(
        self,
        query_spec: EhatQuerySpec,
        optimizations: FrozenSet[DataflowPlanOptimization] = DataflowPlanOptimization.all_optimizations(),
    ) -> DataflowPlan:
        """Generate a plan that would get the distinct values of a linkable instance.

        e.g. distinct listing__country_latest for bookings by listing__country_latest
        """
        option_set = DataflowPlanOptionSet(
            optimizations=frozenset(optimizations),
            output_group_by_metric_instances=False,
        )

        assert not query_spec.metric_specs, "Can't build distinct values plan with metrics."

        # Remove aliases for easier spec-matching. Will be added back in sink node.
        group_by_item_specs_without_aliases = query_spec.linkable_specs.without_aliases

        query_level_filter_specs: Sequence[WhereFilterSpec] = ()
        if len(query_spec.filter_intersection.where_filters) > 0:
            filter_spec_factory = WhereFilterSpecFactory(
                column_association_resolver=self._column_association_resolver,
                spec_resolution_lookup=query_spec.filter_spec_resolution_lookup
                or FilterSpecResolutionLookUp.empty_instance(),
                custom_grain_names=self._semantic_model_lookup.custom_granularity_names,
            )

            query_level_filter_specs = filter_spec_factory.create_from_where_filter_intersection(
                filter_location=WhereFilterLocation.for_query(metric_references=tuple()),
                filter_intersection=query_spec.filter_intersection,
            )

        required_linkable_specs = self.__get_required_linkable_specs(
            queried_linkable_specs=group_by_item_specs_without_aliases, filter_specs=query_level_filter_specs
        )
        if query_spec.time_range_constraint is not None and not required_linkable_specs.contains_metric_time:
            raise UnableToSatisfyQueryError(
                "The start and end times limit `metric_time`, but this query has no metrics and does not use "
                "`metric_time`. To limit another time dimension, add a `where` filter on it."
            )
        predicate_pushdown_state = PredicatePushdownState.create(
            time_range_constraint=query_spec.time_range_constraint,
            where_filter_specs=tuple(query_level_filter_specs),
        )
        dataflow_recipe = self._find_source_node_recipe(
            FindSourceNodeRecipeInput(
                simple_metric_input_specs=None,
                linkable_spec_set=required_linkable_specs,
                predicate_pushdown_state=predicate_pushdown_state,
                optimizations=option_set.optimizations,
            )
        )
        linkable_specs = required_linkable_specs.replace_custom_granularity_with_base_granularity()
        join_targets = dataflow_recipe.join_targets if dataflow_recipe else ()
        # Values that are valid for a period are joined on the date of a metric.
        if not dataflow_recipe or any(join_target.validity_window for join_target in join_targets):
            dimension_specs_of_entities = (
                *self._aggregated_dimension_joiner.select_specs(linkable_specs),
                *(
                    calculation.output_spec
                    for calculation in self._dimension_calculator.create_calculations(linkable_specs)
                ),
            )
            if dimension_specs_of_entities:
                raise self._aggregated_dimension_joiner.create_no_join_error(dimension_specs_of_entities)
            raise UnableToSatisfyQueryError(f"Unable to join all items in request: {required_linkable_specs}")

        output_node = self._build_pre_aggregation_plan(
            source_node=dataflow_recipe.source_node,
            join_targets=join_targets,
            specs_to_keep_for_aggregation=InstanceSpecSet.create_from_specs(
                group_by_item_specs_without_aliases.as_tuple
            ),
            custom_granularity_specs=required_linkable_specs.time_dimension_specs_with_custom_grain,
            where_filter_specs=query_level_filter_specs,
            time_range_constraint=query_spec.time_range_constraint,
            distinct=query_spec.apply_group_by,
            aggregated_dimension_joins=self._aggregated_dimension_joiner.create_joins(
                self._aggregated_dimension_joiner.select_specs(
                    self._dimension_calculator.replace_with_inputs(
                        linkable_specs, tuple(recipe.calculation for recipe in dataflow_recipe.dimension_calculations)
                    )
                )
            ),
            dimension_calculations=dataflow_recipe.dimension_calculations,
        )

        if query_spec.min_max_only:
            output_node = MinMaxNode.create(parent_node=output_node)

        sink_node = self.build_sink_node(
            parent_node=output_node,
            order_by_specs=query_spec.order_by_specs,
            desired_output_metric_specs=query_spec.metric_specs,
            desired_output_group_by_item_specs=(
                query_spec.dimension_specs + query_spec.time_dimension_specs + query_spec.entity_specs
            ),
            limit=query_spec.limit,
        )
        plan = DataflowPlan(sink_nodes=[sink_node])
        return self._optimize_plan(plan=plan, option_set=option_set)

    @staticmethod
    def build_sink_node(
        parent_node: DataflowPlanNode,
        desired_output_metric_specs: Sequence[MetricSpec],
        desired_output_group_by_item_specs: Sequence[LinkableInstanceSpec],
        order_by_specs: Sequence[OrderBySpec],
        limit: Optional[int] = None,
    ) -> DataflowPlanNode:
        """Adds order by / limit / alias / write nodes.

        Args:
            parent_node: The parent node to use for added nodes.
            desired_output_metric_specs: The metric specs with the desired aliases. This assumes that the output
            of the parent node contains the non-aliased versions of these specs.
            desired_output_group_by_item_specs: Similar to `desired_output_metric_specs` but for group-by-item specs.
            order_by_specs: If specified, add an order-by node using these specs.
            limit: If specified, add a node that limits the number of rows.

        Returns: A dataflow branch that represents the parent node with the added operations to produce a sink node.
        """
        sink_node = parent_node

        if order_by_specs or limit is not None:
            sink_node = OrderByLimitNode.create(order_by_specs=list(order_by_specs), limit=limit, parent_node=sink_node)

        output_specs = tuple(desired_output_metric_specs) + tuple(desired_output_group_by_item_specs)

        if any(spec.alias is not None for spec in output_specs):
            sink_node = DataflowPlanBuilder._add_alias_node(
                sink_node, desired_output_metric_specs, desired_output_group_by_item_specs
            )

        return WriteToResultDataTableNode.create(parent_node=sink_node)

    @staticmethod
    def _add_alias_node(
        parent_node: DataflowPlanNode,
        desired_output_metric_specs: Sequence[MetricSpec],
        desired_output_group_by_item_specs: Sequence[LinkableInstanceSpec],
    ) -> DataflowPlanNode:
        """Add a `AliasSpecsNode` that creates aliased instances in the output.

        The desired output specs specifies the alias to use for the spec. This assumes that `parent_node` outputs
        instances that have the target specs without the alias.
        """
        # Recreate metric_specs to remove auxiliary fields that will interfere with `AliasSpecsNode`.
        desired_output_metric_specs = tuple(
            MetricSpec.create(metric_spec.element_name, alias=metric_spec.alias)
            for metric_spec in desired_output_metric_specs
        )

        # Creates changes for output specs that have an alias.
        desired_output_specs: FrozenOrderedSet[MetricSpec | LinkableInstanceSpec] = FrozenOrderedSet(
            itertools.chain(desired_output_metric_specs, desired_output_group_by_item_specs)
        )
        alias_changes: list[SpecToAlias] = []

        for desired_output_spec in desired_output_specs:
            if desired_output_spec.alias is not None:
                # Add a change from non-aliased item -> aliased item.
                input_spec = desired_output_spec.with_alias(None)
                alias_changes.append(SpecToAlias(input_spec=input_spec, output_spec=desired_output_spec))

                # It's possible to query an item with and without an alias.
                # Since `AliasSpecsNode` does not pass the query item without the alias when making an
                # alias change, add the query item without the alias as an identity operation.
                if input_spec in desired_output_specs:
                    alias_changes.append(
                        SpecToAlias(input_spec=input_spec, output_spec=input_spec),
                    )

        return AliasSpecsNode.create(parent_node, alias_changes)

    @staticmethod
    def _contains_multihop_linkables(linkable_specs: Sequence[LinkableInstanceSpec]) -> bool:
        """Returns true if any of the linkable specs requires a multi-hop join to realize."""
        return any(len(x.entity_links) > 1 for x in linkable_specs)

    def _sort_by_suitability(self, nodes: Sequence[DataflowPlanNode]) -> Sequence[DataflowPlanNode]:
        """Sort nodes by the number of linkable specs.

        The lower the number of linkable specs means less aggregation required.
        """

        def sort_function(node: DataflowPlanNode) -> int:
            data_set = self._node_data_set_resolver.get_output_data_set(node)
            return len(data_set.instance_set.spec_set.linkable_specs)

        return sorted(nodes, key=sort_function)

    def _select_source_nodes_with_simple_metric_inputs(
        self, input_specs: Set[SimpleMetricInputSpec], source_nodes: Sequence[DataflowPlanNode]
    ) -> Sequence[DataflowPlanNode]:
        nodes = []
        input_spec_set = set(input_specs)
        for source_node in source_nodes:
            input_specs_in_node = self._node_data_set_resolver.get_output_data_set(
                source_node
            ).instance_set.spec_set.simple_metric_input_specs
            if input_spec_set.intersection(set(input_specs_in_node)) == input_spec_set:
                nodes.append(source_node)
        return nodes

    def _filter_rows_for_measures(
        self, input_specs: Sequence[SimpleMetricInputSpec], source_nodes: Sequence[DataflowPlanNode]
    ) -> Sequence[DataflowPlanNode]:
        """Apply the `where` of the measures before anything else, so that e.g. joins and windows don't see the other rows."""
        where_columns = {
            self._manifest_object_lookup.simple_metric_name_to_input[spec.element_name].where for spec in input_specs
        }
        assert len(where_columns) == 1, "Inputs with a different `where` need separate nodes"
        (where_column,) = where_columns
        if where_column is None:
            return source_nodes
        filter_spec = WhereFilterSpec.create_for_column(where_column.spec)
        return tuple(WhereFilterNode.create(source_node, filter_specs=(filter_spec,)) for source_node in source_nodes)

    def _select_source_nodes_with_linkable_specs(
        self, linkable_specs: LinkableSpecSet, source_nodes: Sequence[DataflowPlanNode]
    ) -> Sequence[DataflowPlanNode]:
        """Find source nodes with requested linkable specs and no simple-metric inputs."""
        # Use a dictionary to dedupe for consistent ordering.
        selected_nodes: Dict[DataflowPlanNode, None] = {}

        # TODO: Add support for no-metrics queries for custom grains without a join (i.e., select directly from time spine).
        linkable_specs_set = set(linkable_specs.as_tuple)
        for source_node in source_nodes:
            output_spec_set = self._node_data_set_resolver.get_output_data_set(source_node).instance_set.spec_set
            all_linkable_specs_in_node = set(output_spec_set.linkable_specs)
            requested_linkable_specs_in_node = linkable_specs_set.intersection(all_linkable_specs_in_node)
            if requested_linkable_specs_in_node:
                selected_nodes[source_node] = None

        return tuple(selected_nodes.keys())

    def _find_source_node_recipe(
        self, find_source_node_recipe_input: FindSourceNodeRecipeInput
    ) -> Optional[SourceNodeRecipe]:
        """Find the most suitable source nodes to satisfy the requested specs, as well as how to join them."""
        result = self._cache.get_find_source_node_recipe_result(find_source_node_recipe_input)
        if result is not None:
            return result.source_node_recipe
        source_node_recipe = self._find_source_node_recipe_with_calculations(find_source_node_recipe_input)
        self._cache.set_find_source_node_recipe_result(
            find_source_node_recipe_input, FindSourceNodeRecipeResult(source_node_recipe)
        )
        return source_node_recipe

    def _find_source_node_recipe_with_calculations(
        self, find_source_node_recipe_input: FindSourceNodeRecipeInput
    ) -> Optional[SourceNodeRecipe]:
        """Find the joins for the inputs of top-level dimensions, e.g. `order__is_gift` for `order__order_kind`."""
        linkable_spec_set = find_source_node_recipe_input.linkable_spec_set
        calculations = self._dimension_calculator.create_calculations(linkable_spec_set)
        if not calculations:
            return self._find_source_node_recipe_with_full_names(find_source_node_recipe_input)
        recipe = self._find_source_node_recipe_with_full_names(
            replace(
                find_source_node_recipe_input,
                linkable_spec_set=self._dimension_calculator.replace_with_inputs(linkable_spec_set, calculations),
                dimension_calculations=calculations,
                specs_without_rows=tuple(
                    spec
                    for calculation in calculations
                    for spec in calculation.input_specs
                    if spec not in linkable_spec_set.dimension_specs
                ),
            )
        )
        if recipe is None:
            return None
        return replace(
            recipe,
            dimension_calculations=tuple(
                DimensionCalculationRecipe(
                    calculation,
                    metric_nodes=tuple(
                        self._build_metric_by_entity_node(metric_spec, find_source_node_recipe_input.optimizations)
                        for metric_spec in calculation.metric_specs
                    ),
                )
                for calculation in calculations
            ),
        )

    def _build_metric_by_entity_node(
        self,
        metric_spec: GroupByMetricSpec,
        optimizations: FrozenSet[DataflowPlanOptimization],
        output_group_by_metric_instances: bool = False,
    ) -> DataflowPlanNode:
        """Return a node for a separate query of the metric by the entity, without the filters and dates of this query."""
        return self._build_query_output_node(
            query_spec=self._source_node_builder.build_source_node_inputs_for_group_by_metric(metric_spec),
            option_set=DataflowPlanOptionSet(
                optimizations=optimizations,
                output_group_by_metric_instances=output_group_by_metric_instances,
            ),
        )

    def _find_source_node_recipe_with_full_names(
        self, find_source_node_recipe_input: FindSourceNodeRecipeInput
    ) -> Optional[SourceNodeRecipe]:
        """Find the joins for the full names, as those can be different for each metric. The output has the asked names.

        e.g. for events by `customer__country`, the joins are the ones for `order__customer__country`. Everything after the
        joins uses `customer__country`, such as the filters, and the other metrics in the query.
        """
        # Without metrics, there are only full names.
        if not find_source_node_recipe_input.simple_metric_input_specs:
            return self._find_source_node_recipe_non_cached(find_source_node_recipe_input)

        # All inputs are for the same metric, see `SimpleMetricInputSpecProperties`.
        metric_reference = MetricReference(find_source_node_recipe_input.simple_metric_input_specs[0].element_name)
        # A custom grain is joined later, by the name that was asked for.
        asked_specs = find_source_node_recipe_input.linkable_spec_set.replace_custom_granularity_with_base_granularity()
        full_specs = {spec: self._get_spec_with_full_name(metric_reference, spec) for spec in asked_specs.as_tuple}
        asked_names = tuple(
            SpecToAlias(input_spec=full_spec, output_spec=spec)
            for spec, full_spec in full_specs.items()
            if spec != full_spec
        )
        if not asked_names:
            return self._find_source_node_recipe_non_cached(find_source_node_recipe_input)

        recipe = self._find_source_node_recipe_non_cached(
            replace(
                find_source_node_recipe_input,
                linkable_spec_set=LinkableSpecSet.create_from_specs(tuple(full_specs.values())).dedupe(),
            )
        )
        if recipe is None:
            return None

        join_recipes = tuple(
            replace(
                join_recipe,
                asked_names=tuple(
                    asked_name
                    for asked_name in asked_names
                    if asked_name.input_spec in join_recipe.satisfiable_linkable_specs
                ),
            )
            for join_recipe in recipe.join_linkable_instances_recipes
        )
        joined_names = {asked_name for join_recipe in join_recipes for asked_name in join_recipe.asked_names}
        # e.g. `customer` for the `buyer` of an order. The key is in the source node, and can be needed for a join as well.
        local_names = tuple(asked_name for asked_name in asked_names if asked_name not in joined_names)
        source_node = recipe.source_node
        if local_names:
            source_node = AliasSpecsNode.create(
                source_node,
                change_specs=(
                    *(
                        SpecToAlias(input_spec=spec, output_spec=spec)
                        for spec in dict.fromkeys(asked_name.input_spec for asked_name in local_names)
                    ),
                    *local_names,
                ),
            )
        return SourceNodeRecipe(
            source_node=source_node,
            required_local_linkable_specs=recipe.required_local_linkable_specs.merge(
                LinkableSpecSet.create_from_specs(
                    tuple(
                        spec
                        for spec, full_spec in full_specs.items()
                        if full_spec in {n.input_spec for n in local_names}
                    )
                )
            ).dedupe(),
            join_linkable_instances_recipes=join_recipes,
            all_linkable_specs_required_for_source_nodes=asked_specs,
        )

    def _get_spec_with_full_name(
        self, metric_reference: MetricReference, spec: LinkableInstanceSpec
    ) -> LinkableInstanceSpec:
        """Return the spec with the joins that the metric uses for the name, e.g. `order__customer` for `customer`."""
        group_specs = group_specs_by_type((spec,))
        # The metric in a filter has its own path, and dimensions without an entity are only used inside of a plan.
        if group_specs.group_by_metric_specs or not (spec.entity_links or group_specs.entity_specs):
            return spec
        (full_name,) = self._metric_lookup.find_full_names(
            metric_reference,
            tuple(entity_link.element_name for entity_link in spec.entity_links) + (spec.element_name,),
        ).values()
        if full_name is None:
            return spec
        return replace(
            spec,
            element_name=full_name[-1],
            entity_links=tuple(EntityReference(entity_name) for entity_name in full_name[:-1]),
        )

    def _find_source_node_recipe_non_cached(
        self, find_source_node_recipe_input: FindSourceNodeRecipeInput
    ) -> Optional[SourceNodeRecipe]:
        linkable_spec_set = find_source_node_recipe_input.linkable_spec_set
        predicate_pushdown_state = find_source_node_recipe_input.predicate_pushdown_state
        simple_metric_input_specs = find_source_node_recipe_input.simple_metric_input_specs

        candidate_nodes_for_left_side_of_join: List[DataflowPlanNode] = []
        candidate_nodes_for_right_side_of_join: List[DataflowPlanNode] = []

        # Replace any custom granularities with their base granularities. The custom granularity will be joined in
        # later, since custom granularities cannot be satisfied by source nodes. But we will need the dimension at
        # base granularity from the source node in order to join to the appropriate time spine later.
        linkable_specs_to_satisfy = linkable_spec_set.replace_custom_granularity_with_base_granularity()
        aggregated_dimension_specs = self._aggregated_dimension_joiner.select_specs(linkable_specs_to_satisfy)
        if simple_metric_input_specs:
            candidate_nodes_for_right_side_of_join += self._source_node_set.source_nodes_for_metric_queries
            candidate_nodes_for_left_side_of_join += self._filter_rows_for_measures(
                input_specs=simple_metric_input_specs,
                source_nodes=self._select_source_nodes_with_simple_metric_inputs(
                    input_specs=set(simple_metric_input_specs),
                    source_nodes=self._source_node_set.source_nodes_for_metric_queries,
                ),
            )
            default_join_type = SqlJoinType.LEFT_OUTER
        else:
            source_nodes: Sequence[DataflowPlanNode] = self._source_node_set.source_nodes_for_group_by_item_queries
            calculations = find_source_node_recipe_input.dimension_calculations
            # These don't belong to a table, so the query has to know which table has the entities to list.
            # An error is about the first one, and only the calculated ones are sure to be in the query.
            dimension_specs_of_entities = (
                *(calculation.output_spec for calculation in calculations),
                *aggregated_dimension_specs,
            )
            if dimension_specs_of_entities:
                source_nodes, marker_specs = self._aggregated_dimension_joiner.add_row_markers(
                    source_nodes, dimension_specs_of_entities
                )
                calculation_keys = {calculation.key_spec for calculation in calculations}
                other_specs = (
                    spec
                    for spec in linkable_specs_to_satisfy.as_tuple
                    if spec not in aggregated_dimension_specs and spec not in calculation_keys
                )
                linkable_specs_to_satisfy = LinkableSpecSet.create_from_specs((*other_specs, *marker_specs))
            candidate_nodes_for_right_side_of_join += list(source_nodes)
            candidate_nodes_for_left_side_of_join += list(
                self._select_source_nodes_with_linkable_specs(
                    linkable_specs=LinkableSpecSet.create_from_specs(
                        spec
                        for spec in linkable_specs_to_satisfy.as_tuple
                        if spec not in find_source_node_recipe_input.specs_without_rows
                    ),
                    source_nodes=source_nodes,
                )
            )
            # These are needed for the lookup of the values. They aren't a reason to start with a table that has nothing else.
            key_specs = (
                EntitySpec.create_from_reference(spec.entity_links[-1]) for spec in dimension_specs_of_entities
            )
            linkable_specs_to_satisfy = LinkableSpecSet.create_from_specs(
                dict.fromkeys((*linkable_specs_to_satisfy.as_tuple, *key_specs))
            )
            # If metric_time is requested without metrics, choose appropriate time spine node to select those values from.
            if linkable_specs_to_satisfy.metric_time_specs:
                time_spine_nodes = self._choose_time_spine_metric_time_nodes(
                    linkable_specs_to_satisfy.metric_time_specs
                )
                candidate_nodes_for_right_side_of_join += list(time_spine_nodes)
                candidate_nodes_for_left_side_of_join += list(time_spine_nodes)
            default_join_type = SqlJoinType.FULL_OUTER
        linkable_specs_to_satisfy_tuple = linkable_specs_to_satisfy.as_tuple

        logger.debug(
            LazyFormat(
                lambda: f"Starting search with {len(candidate_nodes_for_left_side_of_join)} potential source nodes on the left "
                f"side of the join, and {len(candidate_nodes_for_right_side_of_join)} potential nodes on the right side "
                f"of the join."
            )
        )
        start_time = time.perf_counter()

        node_processor = PreJoinNodeProcessor(
            semantic_model_lookup=self._semantic_model_lookup,
            node_data_set_resolver=self._node_data_set_resolver,
        )

        if predicate_pushdown_state.has_pushdown_potential and default_join_type is not SqlJoinType.FULL_OUTER:
            # TODO: encapsulate join type and distinct values state and eventually move this to a DataflowPlanOptimizer
            # This works today because all of our subsequent join configuration operations preserve the join type
            # as-is, or else switch it to a CROSS JOIN or INNER JOIN type, both of which are safe for predicate
            # pushdown. However, there is currently no way to enforce that invariant, so we will need to move
            # to a model where we evaluate the join nodes themselves and decide on whether or not to push down
            # the predicate. This will be much more straightforward once we finish encapsulating our existing
            # time range constraint pushdown controls into this mechanism.
            candidate_nodes_for_left_side_of_join = list(
                node_processor.apply_matching_filter_predicates(
                    source_nodes=candidate_nodes_for_left_side_of_join,
                    predicate_pushdown_state=predicate_pushdown_state,
                    metric_time_dimension_reference=self._metric_time_dimension_reference,
                )
            )

        candidate_nodes_for_right_side_of_join = node_processor.remove_unnecessary_nodes(
            desired_linkable_specs=linkable_specs_to_satisfy_tuple,
            nodes=candidate_nodes_for_right_side_of_join,
            metric_time_dimension_reference=self._metric_time_dimension_reference,
            time_spine_metric_time_nodes=self._source_node_set.time_spine_metric_time_nodes_tuple,
        )
        logger.debug(
            LazyFormat(
                lambda: f"After removing unnecessary nodes, there are {len(candidate_nodes_for_right_side_of_join)} candidate "
                f"nodes for the right side of the join"
            )
        )
        if simple_metric_input_specs and aggregated_dimension_specs:
            # This is after the filters are added to the source nodes, as those are only for the elements of the tables.
            candidate_nodes_for_left_side_of_join = list(
                self._aggregated_dimension_joiner.join_to_left_nodes(
                    candidate_nodes_for_left_side_of_join, aggregated_dimension_specs
                )
            )
            candidate_nodes_for_right_side_of_join = list(
                self._aggregated_dimension_joiner.join_to_right_nodes(
                    candidate_nodes_for_right_side_of_join, aggregated_dimension_specs
                )
            )
        # TODO: test multi-hop with custom grains
        multi_hop_specs = tuple(
            # The table with the last key already has the dimension, so e.g. `order__customer__first_order_at` is in orders.
            replace(spec, entity_links=spec.entity_links[:-1]) if spec in aggregated_dimension_specs else spec
            for spec in linkable_specs_to_satisfy_tuple
        )
        if DataflowPlanBuilder._contains_multihop_linkables(multi_hop_specs):
            candidate_nodes_for_right_side_of_join = list(
                node_processor.add_multi_hop_joins(
                    desired_linkable_specs=multi_hop_specs,
                    nodes=candidate_nodes_for_right_side_of_join,
                    join_type=default_join_type,
                )
            )
            logger.debug(
                LazyFormat(
                    lambda: f"After adding multi-hop nodes, there are {len(candidate_nodes_for_right_side_of_join)} candidate "
                    f"nodes for the right side of the join:\n"
                    f"{ehat_pformat(candidate_nodes_for_right_side_of_join)}"
                )
            )

        # If there are MetricGroupBys in the requested linkable specs, build source nodes to satisfy them.
        # We do this at query time instead of during usual source node generation because the number of potential
        # MetricGroupBy source nodes could be extremely large (and potentially slow).
        logger.debug(
            LazyFormat(
                lambda: f"Building source nodes for group by metrics: {linkable_specs_to_satisfy.group_by_metric_specs}"
            )
        )
        for group_by_metric_spec in linkable_specs_to_satisfy.group_by_metric_specs:
            query_output_node = self._build_metric_by_entity_node(
                group_by_metric_spec,
                optimizations=find_source_node_recipe_input.optimizations,
                output_group_by_metric_instances=True,
            )
            logger.debug(
                LazyFormat(
                    "Generated output node for group-by metric",
                    group_by_metric_spec=group_by_metric_spec,
                    query_output_node=lambda: query_output_node.structure_text(),
                )
            )

            candidate_nodes_for_right_side_of_join.append(query_output_node)

        logger.debug(LazyFormat(lambda: f"Processing nodes took: {time.perf_counter()-start_time:.2f}s"))

        node_evaluator = NodeEvaluatorForLinkableInstances(
            semantic_model_lookup=self._semantic_model_lookup,
            nodes_available_for_joins=self._sort_by_suitability(candidate_nodes_for_right_side_of_join),
            node_data_set_resolver=self._node_data_set_resolver,
            time_spine_metric_time_nodes=self._source_node_set.time_spine_metric_time_nodes_tuple,
            aggregated_dimension_specs=aggregated_dimension_specs,
            specs_without_rows=find_source_node_recipe_input.specs_without_rows,
        )

        # Dict from the node that contains the source node to the evaluation results.
        node_to_evaluation: Dict[DataflowPlanNode, LinkableInstanceSatisfiabilityEvaluation] = {}

        for node in self._sort_by_suitability(candidate_nodes_for_left_side_of_join):
            data_set = self._node_data_set_resolver.get_output_data_set(node)

            if simple_metric_input_specs:
                missing_specs = [
                    spec
                    for spec in simple_metric_input_specs
                    if spec not in data_set.instance_set.spec_set.simple_metric_input_specs
                ]
                if missing_specs:
                    logger.debug(
                        LazyFormat(
                            "Skipping evaluation of the node since it does not have all input specs",
                            node=lambda: node.structure_text(),
                            missing_specs=missing_specs,
                        )
                    )
                    continue

            logger.debug(
                LazyFormat(
                    lambda: f"Evaluating candidate node for the left side of the join:\n{ehat_indent(ehat_pformat(node.structure_text()))}"
                )
            )

            start_time = time.perf_counter()
            evaluation = node_evaluator.evaluate_node(
                left_node=node,
                required_linkable_specs=list(linkable_specs_to_satisfy_tuple),
                default_join_type=default_join_type,
            )
            logger.debug(LazyFormat(lambda: f"Evaluation of {node} took {time.perf_counter() - start_time:.2f}s"))

            logger.debug(
                LazyFormat(
                    lambda: "Evaluation for source node:"
                    + ehat_indent(f"\nnode:\n{ehat_indent(node.structure_text())}")
                    + ehat_indent(f"\nevaluation:\n{ehat_indent(ehat_pformat(evaluation))}")
                )
            )

            if len(evaluation.unjoinable_linkable_specs) > 0:
                logger.debug(
                    LazyFormat(
                        lambda: f"Skipping {node.node_id} since it contains un-joinable specs: "
                        f"{evaluation.unjoinable_linkable_specs}"
                    )
                )
                continue

            num_joins_required = len(evaluation.join_recipes)
            logger.debug(
                LazyFormat(
                    lambda: f"Found candidate with node ID '{node.node_id}' with {num_joins_required} joins required."
                )
            )

            node_to_evaluation[node] = evaluation

            # Since are evaluating nodes with the lowest cost first, if we find one without requiring any joins, then
            # this is going to be the lowest cost solution.
            if len(evaluation.join_recipes) == 0:
                logger.debug(
                    LazyFormat(lambda: "Not evaluating other nodes since we found one that doesn't require joins")
                )
                break

        logger.debug(LazyFormat(lambda: f"Found {len(node_to_evaluation)} candidate source nodes."))

        if len(node_to_evaluation) > 0:
            # Find evaluation with lowest number of joins.
            node_with_lowest_cost_plan = min(
                node_to_evaluation, key=lambda node: len(node_to_evaluation[node].join_recipes)
            )
            evaluation = node_to_evaluation[node_with_lowest_cost_plan]

            logger.debug(
                LazyFormat(
                    lambda: "Lowest cost plan is:"
                    + ehat_indent(f"\nnode:\n{ehat_indent(node_with_lowest_cost_plan.structure_text())}")
                    + ehat_indent(f"\nevaluation:\n{ehat_indent(ehat_pformat(evaluation))}")
                    + ehat_indent(f"\njoins: {len(node_to_evaluation[node_with_lowest_cost_plan].join_recipes)}")
                )
            )

            # Nodes containing the linkable instances will be joined to the source node, so these
            # entities will need to be present in the source node.
            required_local_entity_specs = tuple(
                EntitySpec.create_from_reference(x.join_on_entity) for x in evaluation.join_recipes if x.join_on_entity
            )
            # Same thing with partitions.
            required_local_dimension_specs = tuple(
                y.start_node_dimension_spec for x in evaluation.join_recipes for y in x.join_on_partition_dimensions
            )
            required_local_time_dimension_specs = tuple(
                y.start_node_time_dimension_spec
                for x in evaluation.join_recipes
                for y in x.join_on_partition_time_dimensions
            )
            return SourceNodeRecipe(
                source_node=node_with_lowest_cost_plan,
                required_local_linkable_specs=LinkableSpecSet.create_from_specs(
                    evaluation.local_linkable_specs
                    + required_local_entity_specs
                    + required_local_dimension_specs
                    + required_local_time_dimension_specs
                ),
                join_linkable_instances_recipes=node_to_evaluation[node_with_lowest_cost_plan].join_recipes,
                all_linkable_specs_required_for_source_nodes=linkable_specs_to_satisfy,
            )

        logger.error(LazyFormat(lambda: "No recipe could be constructed."))
        return None

    def build_computed_metrics_node(
        self,
        metric_spec: MetricSpec,
        aggregated_node: Union[AggregateSimpleMetricInputsNode, DataflowPlanNode],
        aggregated_to_elements: Set[LinkableInstanceSpec],
        option_set: DataflowPlanOptionSet,
    ) -> ComputeMetricsNode:
        """Builds a ComputeMetricsNode from aggregated inputs."""
        return ComputeMetricsNode.create(
            parent_node=aggregated_node,
            computed_metric_specs=[metric_spec],
            passthrough_metric_specs=(),
            output_group_by_metric_instances=option_set.output_group_by_metric_instances,
            aggregated_to_elements=aggregated_to_elements,
        )

    def _build_input_recipes_for_conversion_metric(
        self,
        metric_reference: MetricReference,
        conversion_type_params: ConversionTypeParams,
        filter_spec_factory: WhereFilterSpecFactory,
        descendant_filter_specs: Sequence[WhereFilterSpec],
        query_filter_specs: Sequence[WhereFilterSpec],
        queried_linkable_specs: LinkableSpecSet,
    ) -> Tuple[SimpleMetricRecipe, SimpleMetricRecipe]:
        """Return base / conversion recipes for computing a conversion metric."""
        metric = self._metric_lookup.get_metric(metric_reference)
        if metric.type is not MetricType.CONVERSION:
            raise ValueError("This should only be called for conversion metrics.")

        assert conversion_type_params.base_metric is not None, "A conversion metric must have a base metric."
        assert (
            conversion_type_params.conversion_metric is not None
        ), "A conversion metric must have a conversion metric."

        if conversion_type_params.base_metric.name == conversion_type_params.conversion_metric.name:
            raise InvalidManifestException("A conversion metric requires distinct base and conversion inputs.")

        # Query and parent metric filters describe opportunities. Each input also has its own
        # reference filter, in addition to the definition filter handled by _build_simple_metric_recipe.
        base_simple_metric_recipe, conversion_simple_metric_recipe = [
            self._build_simple_metric_recipe(
                filter_spec_factory=filter_spec_factory,
                simple_metric_input=self._manifest_object_lookup.simple_metric_name_to_input[input_metric.name],
                cumulative_description=None,
                queried_linkable_specs=queried_linkable_specs,
                child_metric_offset_window=None,
                child_metric_offset_to_grain=None,
                query_filter_specs=query_filter_specs,
                additional_filter_specs=tuple(inherited_filters)
                + tuple(
                    filter_spec_factory.create_from_where_filter_intersection(
                        filter_location=WhereFilterLocation.for_input_metric(input_metric.as_reference),
                        filter_intersection=input_metric.filter,
                    )
                ),
            )
            for input_metric, inherited_filters in (
                (conversion_type_params.base_metric, descendant_filter_specs),
                (conversion_type_params.conversion_metric, ()),
            )
        ]

        return base_simple_metric_recipe, conversion_simple_metric_recipe

    @staticmethod
    def _simple_metric_definition_filters(
        simple_metric_input: SimpleMetricInput, filter_spec_factory: WhereFilterSpecFactory
    ) -> Sequence[WhereFilterSpec]:
        return filter_spec_factory.create_from_where_filter_intersection(
            filter_location=WhereFilterLocation.for_metric(simple_metric_input.metric_reference),
            filter_intersection=simple_metric_input.filter,
        )

    def _build_simple_metric_recipe(
        self,
        simple_metric_input: SimpleMetricInput,
        queried_linkable_specs: LinkableSpecSet,
        child_metric_offset_window: Optional[TimeWindow],
        child_metric_offset_to_grain: Optional[TimeGranularity],
        cumulative_description: Optional[CumulativeDescription],
        filter_spec_factory: WhereFilterSpecFactory,
        additional_filter_specs: Sequence[WhereFilterSpec],
        query_filter_specs: Sequence[WhereFilterSpec],
        input_offsets: tuple[MetricSpec, ...] = (),
    ) -> SimpleMetricRecipe:
        """Return the recipe required to compute the simple metric with modifications as specified by args.

        "child" refers to the derived metric that uses the metric specified by metric_reference in the definition.
        descendant_filter_specs includes all filter specs required to compute the metric in the query. This includes the
        filters in the query and any filter in the definition of metrics in between.
        """
        queried_agg_time_dimension_specs = FrozenOrderedSet(queried_linkable_specs.time_dimension_specs).intersection(
            self._metric_lookup.get_aggregation_time_dimension_specs(
                metric_reference=MetricReference(simple_metric_input.name),
            )
        )

        # Cumulative inputs apply their own filters to transactions before the balance dates are generated.
        metric_defined_filter_specs = (
            self._simple_metric_definition_filters(simple_metric_input, filter_spec_factory)
            if cumulative_description is None
            else ()
        )

        metric_filter_split = self._query_helper.split_filters_by_aggregation_time_dimension_references(
            metric_reference=simple_metric_input.metric_reference,
            filter_specs=metric_defined_filter_specs,
        )

        # Filters in `additional_filter_specs` are handled differently in join-to-time-spine case.
        additional_filter_split = self._query_helper.split_filters_by_aggregation_time_dimension_references(
            metric_reference=simple_metric_input.metric_reference,
            filter_specs=additional_filter_specs,
        )

        filters_with_only_agg_time_dimension_references = FrozenOrderedSet(
            itertools.chain(
                metric_filter_split.filters_with_only_agg_time_dimension_references,
                additional_filter_split.filters_with_only_agg_time_dimension_references,
            )
        )

        # Defaults in the case where there is no time offset or time-spine join.
        pre_aggregation_filter_specs = tuple(
            itertools.chain(
                metric_defined_filter_specs,
                additional_filter_specs,
            )
        )
        deferred_filter_specs: tuple[WhereFilterSpec, ...] = ()

        before_aggregation_time_spine_join_description = None
        after_aggregation_time_spine_join_description = None

        # Handle time offset case.
        if child_metric_offset_window is not None or child_metric_offset_to_grain is not None:
            time_spine_filters = tuple(filters_with_only_agg_time_dimension_references)

            # Since filters referencing only aggregation time dimensions are applied to the time spine,
            # those don't need to be added pre-aggregation since the filtered time-spine + inner join
            # effectively applies the filters.
            pre_aggregation_filter_specs = tuple(
                itertools.chain(
                    metric_filter_split.filters_without_agg_time_dimension_references,
                    additional_filter_split.filters_without_agg_time_dimension_references,
                    # A mixed predicate must see both the shifted time and the unaggregated dimensions.
                    metric_filter_split.filters_with_mixed_references,
                    additional_filter_split.filters_with_mixed_references,
                )
            )

            if child_metric_offset_window is not None:
                offset_grain_name = child_metric_offset_window.granularity
                if ExpandedTimeGranularity.is_standard_granularity_name(offset_grain_name):
                    offset_grain = ExpandedTimeGranularity.from_time_granularity(TimeGranularity(offset_grain_name))
                else:
                    offset_grain = ExpandedTimeGranularity(
                        name=offset_grain_name,
                        base_granularity=self._get_base_grain_for_custom_grain(offset_grain_name),
                    )
            else:
                assert (
                    child_metric_offset_to_grain is not None
                ), "Offset to grain must be specified if no offset window is specified."
                offset_grain = ExpandedTimeGranularity.from_time_granularity(child_metric_offset_to_grain)

            # Determine the smallest queried agg time dimension grain (this is the grain we'll aggregate to)
            if len(queried_agg_time_dimension_specs) == 0:
                raise ValueError(
                    LazyFormat(
                        "No agg_time_dimension requested in offset metric query. This should have been validated earlier.",
                        simple_metric_input=simple_metric_input,
                        queried_linkable_specs=queried_linkable_specs,
                    )
                )
            smallest_queried_agg_time_grain = self._sort_by_base_granularity(queried_agg_time_dimension_specs)[
                0
            ].time_granularity

            # Filter-only dates can subdivide a requested group. Keep the finer anchor
            # until after applying the predicate, even for a time-only filter on the spine.
            join_grain = self._query_helper.offset_join_grain(
                queried_agg_time_dimension_specs,
                (offset_grain.base_granularity,),
                time_spine_filters if child_metric_offset_window else (),
            )
            join_to_time_spine_description = JoinToTimeSpineDescription(
                join_type=SqlJoinType.INNER,
                offset_window=child_metric_offset_window,
                offset_to_grain=child_metric_offset_to_grain,
                time_spine_filter_specs=time_spine_filters,
            )
            if (
                not input_offsets
                and not metric_filter_split.filters_with_mixed_references
                and not additional_filter_split.filters_with_mixed_references
                and smallest_queried_agg_time_grain
                # We can't know if the custom grain, once aggregated, will be larger or smaller than the offset grain.
                and not smallest_queried_agg_time_grain.is_custom_granularity
                # Custom offset windows have special logic handled later.
                and not offset_grain.is_custom_granularity
                and join_grain is not None
                # A custom period needs the day, e.g. for two fiscal periods in the same month.
                and (
                    child_metric_offset_window is None or join_grain is smallest_queried_agg_time_grain.base_granularity
                )
                # Special case: WEEK does not roll up to the larger granularities cleanly, so we can't apply WEEK
                # aggregation before offset_to_grain join.
                and not (
                    smallest_queried_agg_time_grain.base_granularity is TimeGranularity.WEEK
                    and child_metric_offset_to_grain
                )
            ):
                after_aggregation_time_spine_join_description = join_to_time_spine_description
            else:
                before_aggregation_time_spine_join_description = join_to_time_spine_description

        # Handle case without `join_to_timespine` set.
        if not (simple_metric_input.join_to_timespine and (len(queried_agg_time_dimension_specs) > 0)):
            return SimpleMetricRecipe(
                simple_metric_input=simple_metric_input,
                cumulative_description=cumulative_description,
                before_aggregation_time_spine_join_description=before_aggregation_time_spine_join_description,
                after_aggregation_time_spine_join_description=after_aggregation_time_spine_join_description,
                pre_aggregation_filter_specs=pre_aggregation_filter_specs,
                queried_linkable_specs=queried_linkable_specs,
                queried_agg_time_dimension_specs=queried_agg_time_dimension_specs.as_frozen(),
                deferred_filter_specs=deferred_filter_specs,
            )

        # Date predicates belong to the last shift. Dimension-only predicates
        # from earlier stages can still exclude null rows introduced by filling.
        filter_stages = (additional_filter_split,) + tuple(
            self._query_helper.split_filters_by_aggregation_time_dimension_references(
                simple_metric_input.metric_reference, offset.where_filter_specs
            )
            for offset in input_offsets
        )
        if input_offsets:
            filters_with_only_agg_time_dimension_references = FrozenOrderedSet(
                filter_stages[-1].filters_with_only_agg_time_dimension_references
            )

        # Handle case with `join_to_timespine` set.

        # Comments below copied from prior implementation.
        # * Simple metrics configured to join to time spine will join to time spine after aggregation using
        #   LEFT OUTER JOIN.
        # * If there's no agg_time_dimension in the query, skip time spine join since all time will be aggregated.
        # * If we already need to join to time spine after aggregation due to offset, and the simple metric is also
        #   configured to join to time spine, update to use LEFT OUTER JOIN.

        if after_aggregation_time_spine_join_description is not None:
            after_aggregation_time_spine_join_description = JoinToTimeSpineDescription(
                join_type=SqlJoinType.LEFT_OUTER,
                offset_window=after_aggregation_time_spine_join_description.offset_window,
                offset_to_grain=after_aggregation_time_spine_join_description.offset_to_grain,
                time_spine_filter_specs=tuple(filters_with_only_agg_time_dimension_references),
            )
        else:
            after_aggregation_time_spine_join_description = JoinToTimeSpineDescription(
                join_type=SqlJoinType.LEFT_OUTER,
                offset_window=None,
                offset_to_grain=None,
                time_spine_filter_specs=tuple(filters_with_only_agg_time_dimension_references),
            )

        # Grouped dimensions can become NULL on filled rows, including after an offset.
        deferred_filter_specs = tuple(
            filter_spec
            for filter_spec in itertools.chain(
                *(stage.filters_without_agg_time_dimension_references for stage in filter_stages),
                filter_stages[-1].filters_with_mixed_references,
            )
            if set(filter_spec.linkable_specs).issubset(queried_linkable_specs)
            or (
                filter_spec in query_filter_specs
                and filter_spec in filter_stages[-1].filters_with_mixed_references
                and not (child_metric_offset_window or child_metric_offset_to_grain or input_offsets)
            )
        )

        return SimpleMetricRecipe(
            simple_metric_input=simple_metric_input,
            cumulative_description=cumulative_description,
            before_aggregation_time_spine_join_description=before_aggregation_time_spine_join_description,
            after_aggregation_time_spine_join_description=after_aggregation_time_spine_join_description,
            pre_aggregation_filter_specs=pre_aggregation_filter_specs,
            queried_linkable_specs=queried_linkable_specs,
            queried_agg_time_dimension_specs=queried_agg_time_dimension_specs.as_frozen(),
            deferred_filter_specs=deferred_filter_specs,
        )

    def _build_input_metric_specs_for_derived_metric(
        self,
        metric_reference: MetricReference,
        filter_spec_factory: WhereFilterSpecFactory,
    ) -> Sequence[MetricSpec]:
        """Return the metric specs referenced by the metric. Current use case is for derived metrics."""
        metric = self._metric_lookup.get_metric(metric_reference)
        input_metric_specs: List[MetricSpec] = []

        for input_metric in metric.input_metrics:
            where_filter_specs = tuple(
                filter_spec_factory.create_from_where_filter_intersection(
                    filter_location=WhereFilterLocation.for_input_metric(
                        input_metric_reference=input_metric.as_reference
                    ),
                    filter_intersection=input_metric.filter,
                )
            )

            input_metric_offset_to_grain: Optional[TimeGranularity] = None
            if input_metric.offset_to_grain is not None:
                input_metric_offset_to_grain = error_if_not_standard_grain(
                    context=f"Metric({metric.name}).InputMetric({input_metric.name}).offset_to_grain",
                    input_granularity=input_metric.offset_to_grain,
                )

            spec = MetricSpec.create(
                element_name=input_metric.name,
                where_filter_specs=where_filter_specs,
                alias=input_metric.alias,
                offset_window=(
                    TimeWindow(
                        count=input_metric.offset_window.count,
                        granularity=input_metric.offset_window.granularity,
                    )
                    if input_metric.offset_window
                    else None
                ),
                offset_to_grain=input_metric_offset_to_grain,
            )
            input_metric_specs.append(spec)
        return tuple(input_metric_specs)

    def build_aggregated_simple_metric_input(
        self,
        simple_metric_recipe: SimpleMetricRecipe,
        predicate_pushdown_state: PredicatePushdownState,
        option_set: DataflowPlanOptionSet,
        source_node_recipe: Optional[SourceNodeRecipe] = None,
    ) -> DataflowPlanNode:
        """Returns a node where the simple-metric inputs are aggregated by the linkable specs and filtered.

        This might be a node representing a single aggregation over one semantic model, or a node representing
        a composite set of aggregations originating from multiple semantic models, and joined into a single
        aggregated set.
        """
        return self._build_aggregated_simple_metric_input(
            simple_metric_recipe=simple_metric_recipe,
            predicate_pushdown_state=predicate_pushdown_state,
            option_set=option_set,
            source_node_recipe=source_node_recipe,
        )

    def __get_required_linkable_specs(
        self,
        queried_linkable_specs: LinkableSpecSet,
        filter_specs: Sequence[WhereFilterSpec],
        spec_properties: Optional[SimpleMetricInputSpecProperties] = None,
        each_group_bys: Sequence[EachGroupBy] = (),
    ) -> LinkableSpecSet:
        """Get all required linkable specs for this query, including extraneous linkable specs.

        Extraneous linkable specs are specs that are used in this phase that should not show up in the final result
        unless it was already a requested spec in the query, e.g., a linkable spec used in where constraint is extraneous.
        """
        if len(each_group_bys) > 0:
            queried_linkable_specs = LinkableSpecSet.create_from_specs(
                EachGroupBy.replace_with_row_entities(
                    each_group_bys, queried_linkable_specs.as_instance_spec_set
                ).linkable_specs
            )

        linkable_spec_sets_to_merge: List[LinkableSpecSet] = []
        for filter_spec in filter_specs:
            linkable_spec_sets_to_merge.append(LinkableSpecSet.create_from_specs(filter_spec.linkable_specs))

        if spec_properties is not None:
            non_additive_dimension_spec = spec_properties.non_additive_dimension_spec if spec_properties else None
            if non_additive_dimension_spec is not None:
                agg_time_dimension_grain = spec_properties.agg_time_dimension_grain
                linkable_spec_sets_to_merge.append(
                    LinkableSpecSet.create_from_specs(
                        non_additive_dimension_spec.linkable_specs(agg_time_dimension_grain)
                    )
                )

        extraneous_linkable_specs = LinkableSpecSet.merge_iterable(linkable_spec_sets_to_merge).dedupe()
        required_linkable_specs = queried_linkable_specs.merge(extraneous_linkable_specs).dedupe()

        # Custom grains require joining to their base grain, so add base grain to extraneous specs.
        if required_linkable_specs.time_dimension_specs_with_custom_grain:
            base_grain_set = LinkableSpecSet.create_from_specs(
                [spec.with_base_grain() for spec in required_linkable_specs.time_dimension_specs_with_custom_grain]
            )
            extraneous_linkable_specs = extraneous_linkable_specs.merge(base_grain_set).dedupe()
            required_linkable_specs = required_linkable_specs.merge(extraneous_linkable_specs).dedupe()

        return required_linkable_specs

    def _build_time_spine_join_node_for_after_aggregation(
        self,
        join_description: JoinToTimeSpineDescription,
        source_node: DataflowPlanNode,
        queried_agg_time_dimension_specs: Sequence[TimeDimensionSpec],
        time_range_constraint: Optional[TimeRangeConstraint],
        dimension_source: DataflowPlanNode,
        spine_filter: Optional[OffsetSpineFilter],
        fill_period: Optional[TimeWindow] = None,
        filter_time_specs: Sequence[TimeDimensionSpec] = (),
        split_weeks: bool = False,
    ) -> DataflowPlanNode:
        """Project the requested periods and evaluate predicates on the actual filled groups."""
        join_spec = self._sort_by_base_granularity(queried_agg_time_dimension_specs)[0]
        # Bound separate and mixed calendar predicates on the same physical dates.
        # A projected day can already serve as the range key unless additional
        # dates survive the join and could take its place.
        hidden_dates = tuple(spec for spec in filter_time_specs if spec not in queried_agg_time_dimension_specs)
        constrain_physical_time = (
            not join_description.uses_offset
            and bool(filter_time_specs or join_description.time_spine_filter_specs)
            and (
                bool(hidden_dates)
                or not join_spec.is_metric_time
                or join_spec.has_custom_grain
                or join_spec.base_granularity_sort_key > TimeGranularity.DAY.to_int()
            )
        )
        fill_specs = (
            *queried_agg_time_dimension_specs,
            *hidden_dates,
            *(spine_filter.hidden_dates if spine_filter else ()),
        )
        time_spine_node = self._build_time_spine_node(
            queried_time_spine_specs=fill_specs,
            constrain_physical_time=constrain_physical_time,
            split_weeks=split_weeks,
            time_range_constraint=time_range_constraint,
            where_filter_specs=join_description.time_spine_filter_specs,
            join_on_time_dimension_spec=join_spec,
            # The aggregate is already shifted. Project every output period with the same
            # temporal key, including the first period where no prior facts can exist.
            custom_offset_window=replace(fill_period, count=0) if fill_period else None,
            use_offset_custom_granularity_node=fill_period is not None,
        )
        if fill_period:
            time_spine_node = SelectorNode.create(
                parent_node=time_spine_node,
                include_specs=InstanceSpecSet(time_dimension_specs=fill_specs),
                distinct=True,
            )
        # A grouped dimension can become NULL on a filled row. Keep the filter dates
        # through the left join to evaluate the original expression against that row.
        filled_specs = None
        if spine_filter:
            # Read the aggregated spec set so fill metadata is retained through projection.
            aggregated_specs = self._node_data_set_resolver.get_output_data_set(source_node).instance_set.spec_set
            if set(spine_filter.value_specs).intersection(aggregated_specs.linkable_specs):
                filled_specs = aggregated_specs
        if spine_filter and filled_specs is None:
            time_spine_node = spine_filter.apply(time_spine_node, dimension_source, queried_agg_time_dimension_specs)
        output_node: DataflowPlanNode = JoinToTimeSpineNode.create(
            metric_source_node=source_node,
            time_spine_node=time_spine_node,
            requested_agg_time_dimension_specs=queried_agg_time_dimension_specs,
            filter_time_dimension_specs=spine_filter.hidden_dates
            if spine_filter and filled_specs is not None
            else hidden_dates,
            # Shifted joins use an anchor. An unshifted spine has one row per requested tuple.
            join_on_time_dimension_specs=(join_spec,)
            if join_description.uses_offset
            else queried_agg_time_dimension_specs,
            join_type=join_description.join_type,
            standard_offset_window=join_description.standard_offset_window,
            offset_to_grain=join_description.offset_to_grain,
        )

        # A named, custom or extracted key has already been bounded on the spine. Only
        # standard metric time supports the existing post-join range predicate.
        if time_range_constraint and not constrain_physical_time and DataSet.is_time_constraint_spec(join_spec):
            output_node = ConstrainTimeRangeNode.create(
                parent_node=output_node, time_range_constraint=time_range_constraint
            )
        if spine_filter and filled_specs is not None:
            output_node = spine_filter.apply(
                output_node, dimension_source, queried_agg_time_dimension_specs, filled_specs=filled_specs
            )
        return output_node

    def _build_time_spine_join_node_for_nested_offset(
        self,
        queried_agg_time_dimension_specs: Tuple[TimeDimensionSpec, ...],
        queried_linkable_specs: Tuple[LinkableInstanceSpec, ...],
        metric_spec: MetricSpec,
        time_range_constraint: Optional[TimeRangeConstraint],
        metric_source_node: DataflowPlanNode,
    ) -> DataflowPlanNode:
        """Shift completed metric output, then apply predicates that reference the output date."""
        join_spec = self._sort_by_base_granularity(queried_agg_time_dimension_specs)[0]
        time_spine_node = self._build_time_spine_node(
            queried_time_spine_specs=queried_agg_time_dimension_specs,
            custom_offset_window=metric_spec.custom_offset_window,
            join_on_time_dimension_spec=join_spec,
            time_range_constraint=time_range_constraint,
        )

        output_node: DataflowPlanNode = JoinToTimeSpineNode.create(
            metric_source_node=metric_source_node,
            time_spine_node=time_spine_node,
            requested_agg_time_dimension_specs=queried_agg_time_dimension_specs,
            join_on_time_dimension_specs=(join_spec,),
            standard_offset_window=metric_spec.standard_offset_window,
            offset_to_grain=metric_spec.offset_to_grain,
            join_type=SqlJoinType.INNER,
        )
        # The `JoinToTimeSpineNode` required base grains for `queried_agg_time_dimension_specs` to be present in
        # the output of `metric_source_node` to do the join. Because the `JoinToTimeSpineNode` passes those to the
        # output, they need to be removed if they were not in the query.
        # Some additional work is needed to consolidate handling of time offset query flow.
        base_grains_for_queried_agg_time_dimension_specs = set(
            spec.with_base_grain() for spec in queried_agg_time_dimension_specs
        )
        specs_added_to_output = base_grains_for_queried_agg_time_dimension_specs.difference(
            queried_agg_time_dimension_specs
        )
        if specs_added_to_output:
            output_node = SelectorNode.create(
                parent_node=output_node,
                include_specs=InstanceSpecSet.create_from_specs(
                    itertools.chain(
                        [metric_spec],
                        queried_linkable_specs,
                    )
                ),
            )

        split = self._query_helper.split_filters_by_aggregation_time_dimension_references(
            metric_spec.reference, metric_spec.where_filter_specs
        )
        output_filters = split.output_time_filters
        if output_filters:
            output_node = WhereFilterNode.create(parent_node=output_node, filter_specs=output_filters)
            if any(not set(predicate.linkable_specs).issubset(queried_linkable_specs) for predicate in output_filters):
                output_node = SelectorNode.create(
                    parent_node=output_node,
                    include_specs=InstanceSpecSet.create_from_specs((metric_spec, *queried_linkable_specs)),
                )
        return output_node

    def _build_time_spine_join_node_for_before_aggregation(
        self,
        join_description: JoinToTimeSpineDescription,
        input_grain: TimeGranularity,
        queried_agg_time_dimension_specs: Sequence[TimeDimensionSpec],
        metric_source_node: DataflowPlanNode,
        use_offset_custom_granularity_node: bool,
        alignment: OffsetInputAlignment,
        period_filter: Optional[OffsetSpineFilter],
        intermediate: bool,
        time_range_constraint: Optional[TimeRangeConstraint] = None,
    ) -> DataflowPlanNode:
        assert join_description.join_type is SqlJoinType.INNER, (
            f"Expected {SqlJoinType.INNER} for joining to time spine before aggregation. Remove this if there's a "
            f"new use case."
        )

        required_time_spine_specs = (
            queried_agg_time_dimension_specs
            if use_offset_custom_granularity_node
            else TimeDimensionSpec.with_base_grains(queried_agg_time_dimension_specs)
        )
        join_on_time_dimension_spec = self._determine_time_spine_join_spec(
            join_spec_grain=alignment.join_grain or input_grain,
            required_time_spine_specs=required_time_spine_specs,
        )

        if (
            intermediate
            and join_description.offset_to_grain
            and join_on_time_dimension_spec not in required_time_spine_specs
        ):
            # A later lag can require Saturday even when the requested period starts on Monday.
            required_time_spine_specs = (*required_time_spine_specs, join_on_time_dimension_spec)
        period_start = None if intermediate else alignment.period_start
        filter_time_specs = alignment.filter_time_specs
        if period_start:
            filter_time_specs = period_filter.hidden_dates if period_filter else ()
        # The join anchor is projected by the join itself.
        filter_time_specs = tuple(
            spec for spec in filter_time_specs if spec != (period_start or join_on_time_dimension_spec)
        )
        time_spine_node = self._build_time_spine_node(
            queried_time_spine_specs=(*required_time_spine_specs, *filter_time_specs),
            custom_offset_window=join_description.custom_offset_window,
            time_range_constraint=time_range_constraint,
            where_filter_specs=join_description.time_spine_filter_specs,
            join_on_time_dimension_spec=period_start or join_on_time_dimension_spec,
            use_offset_custom_granularity_node=use_offset_custom_granularity_node,
        )
        join = JoinToTimeSpineNode.create(
            metric_source_node=metric_source_node,
            time_spine_node=time_spine_node,
            requested_agg_time_dimension_specs=required_time_spine_specs,
            filter_time_dimension_specs=filter_time_specs,
            period_start_spec=period_start,
            shift_fact_date=alignment.shift_fact_date,
            join_on_time_dimension_specs=(join_on_time_dimension_spec,),
            standard_offset_window=join_description.standard_offset_window,
            offset_to_grain=join_description.offset_to_grain,
            join_type=join_description.join_type,
        )

        if not period_filter:
            return join
        eligible_periods = period_filter.apply(
            time_spine_node, metric_source_node, required_time_spine_specs, period_join=join
        )
        return replace(
            join,
            time_spine_node=eligible_periods,
            parent_nodes=(metric_source_node, eligible_periods),
            filter_time_dimension_specs=(),
            period_value_specs=period_filter.value_specs,
        )

    def _closing_time_spec(
        self,
        simple_metric_input: SimpleMetricInput,
        time_filter_specs: Sequence[WhereFilterSpec],
        time_range_constraint: Optional[TimeRangeConstraint],
    ) -> TimeDimensionSpec:
        """Return the `metric_time` spec that can locate the end of the period selected by the filters and range.

        A month filter ends on the last day of that month, so this is by day unless a finer grain is requested.
        """
        aggregation_time_specs = self._metric_lookup.get_aggregation_time_dimension_specs(
            metric_reference=simple_metric_input.metric_reference
        )
        grains = [TimeGranularity.DAY]
        grains.extend(
            spec.base_granularity
            for filter_spec in time_filter_specs
            for spec in filter_spec.linkable_spec_set.time_dimension_specs
            if spec in aggregation_time_specs and spec.base_granularity is not None
        )
        # The query parser widens bounds to whole days unless the metric defaults to a finer grain, e.g. 05:00 to 07:00.
        if time_range_constraint is not None and any(
            bound.time() != datetime.time.min
            for bound in (time_range_constraint.start_time, time_range_constraint.end_time)
        ):
            grains.append(simple_metric_input.agg_time_dimension_grain)
        grain = max(simple_metric_input.agg_time_dimension_grain, min(grains))
        return DataSet.metric_time_dimension_spec(ExpandedTimeGranularity.from_time_granularity(grain))

    def _get_base_grain_for_custom_grain(self, custom_grain: str) -> TimeGranularity:
        """Return the base grain for the custom grain."""
        if custom_grain not in self._semantic_model_lookup.custom_granularities:
            raise ValueError(LazyFormat("Custom grain not found in semantic model.", custom_grain=custom_grain))
        return self._semantic_model_lookup.custom_granularities[custom_grain].base_granularity

    def _filter_offset_input(self, source: DataflowPlanNode, filters: tuple[WhereFilterSpec, ...]) -> DataflowPlanNode:
        """Resolve a calendar once, on the date consumed by this predicate."""
        mappings = custom_mappings(LinkableSpecSet(), filters)
        if mappings:
            available = self._node_data_set_resolver.get_output_data_set(source).instance_set.spec_set
            # A date may already come from the source or the preceding spine.
            missing = tuple(spec for spec in mappings if spec not in available.time_dimension_specs)
            if missing:
                return self._build_pre_aggregation_plan(
                    source_node=source,
                    specs_to_keep_for_aggregation=available,
                    custom_granularity_specs=missing,
                    where_filter_specs=filters,
                )
        return WhereFilterNode.create(parent_node=source, filter_specs=filters)

    def _apply_input_offsets(
        self,
        source: DataflowPlanNode,
        recipe: SimpleMetricRecipe,
        input_offsets: tuple[MetricSpec, ...],
        spec_properties: SimpleMetricInputSpecProperties,
        aggregation_specs: tuple[TimeDimensionSpec, ...],
        output_constraint: Optional[TimeRangeConstraint],
    ) -> ShiftedInput:
        """Shift facts in order, retaining the input domain of the final shift for gap filling."""
        node = source
        dimension_source = source
        filters: tuple[WhereFilterSpec, ...] = ()
        stages = tuple(input_offset_stages(recipe, input_offsets, self._query_helper))
        queried_specs = tuple(recipe.queried_agg_time_dimension_specs)
        # A custom offset pairs physical dates. Even a preceding month shift must
        # supply a shifted day, since that day can cross a custom period boundary.
        custom_grains = {
            i: self._get_base_grain_for_custom_grain(step.custom_offset_window.granularity)
            for i, (step, _) in enumerate(stages)
            if step and step.custom_offset_window
        }
        # Stage 0 belongs to the recipe. Stage i > 0 consumes input_offsets[i - 1].
        # Only the suffix after the final calendar can share a standard period anchor.
        last_custom = max(custom_grains, default=-1)
        standard_alignment = self._query_helper.offset_input_alignment(
            queried_specs,
            aggregation_specs,
            first_join=recipe.before_aggregation_time_spine_join_description if last_custom < 0 else None,
            input_offsets=input_offsets[max(last_custom, 0) :],
        )
        projection = None
        shifted_grain = None
        for index, (join, output_filters) in enumerate(stages):
            if filters:
                node = self._filter_offset_input(node, filters)
            if join:
                final = index == len(stages) - 1
                # A shifted calendar day replaces the original fact timestamp. A later
                # shift must use that day, even if the source also exposes an hour.
                next_grain = custom_grains.get(index) or (
                    TimeGranularity(join.standard_offset_window.granularity)
                    if join.standard_offset_window
                    else join.offset_to_grain
                )
                if shifted_grain and next_grain and next_grain < shifted_grain:
                    raise UnableToSatisfyQueryError(
                        f"Cannot shift a custom calendar date finer than the {shifted_grain.value} grain."
                    )
                shifted_grain = custom_grains.get(index, shifted_grain)
                projection = (
                    CustomOffsetProjection.for_stage(
                        queried_specs, aggregation_specs, output_filters, join.custom_offset_window.granularity, final
                    )
                    if join.custom_offset_window
                    else None
                )
                alignment = standard_alignment
                if index <= last_custom:
                    # Carry only this stage's predicates and the next calendar's physical
                    # key. A consumed hour filter is not an output of a daily calendar.
                    needed = [
                        spec
                        for predicate in output_filters
                        for spec in predicate.linkable_spec_set.time_dimension_specs
                        if not projection and spec in aggregation_specs and spec not in queried_specs
                    ]
                    if index + 1 in custom_grains:
                        needed.append(self._determine_time_spine_join_spec(custom_grains[index + 1], queried_specs))
                    alignment = OffsetInputAlignment(
                        filter_time_specs=tuple(FrozenOrderedSet(needed)),
                        shift_fact_date=join.standard_offset_window is not None,
                    )
                period_filter = None
                # A filled gap may only use values surviving earlier metric filters.
                dimension_source = node
                # Compatible standard periods share an anchor. A custom calendar always
                # joins physical dates before a later shift selects its period start.
                intermediate = not final and alignment.join_grain is None
                if alignment.period_start and not intermediate:
                    period_filter = OffsetSpineFilter.for_period(
                        output_filters, queried_specs, alignment.filter_time_specs
                    )
                    if period_filter:
                        output_filters = tuple(p for p in output_filters if p not in period_filter.predicates)
                node = self._build_time_spine_join_node_for_before_aggregation(
                    alignment=alignment,
                    period_filter=period_filter,
                    intermediate=intermediate,
                    join_description=join,
                    input_grain=shifted_grain or spec_properties.agg_time_dimension_grain,
                    queried_agg_time_dimension_specs=projection.spine_specs if projection else queried_specs,
                    metric_source_node=node,
                    use_offset_custom_granularity_node=bool(projection and projection.shift_period),
                    # Only the last spine represents output dates, including day-level
                    # lookups for a month offset grouped by a named week.
                    time_range_constraint=output_constraint if final else None,
                )
            filters = output_filters
        return ShiftedInput(node=node, filters=filters, custom_projection=projection, dimension_source=dimension_source)

    def _build_aggregated_simple_metric_input(
        self,
        simple_metric_recipe: SimpleMetricRecipe,
        predicate_pushdown_state: PredicatePushdownState,
        option_set: DataflowPlanOptionSet,
        source_node_recipe: Optional[SourceNodeRecipe] = None,
        input_offsets: tuple[MetricSpec, ...] = (),
        cumulative_input_filters: Sequence[WhereFilterSpec] = (),
    ) -> DataflowPlanNode:
        logger.debug(
            LazyFormat(
                "Building aggregate node",
                simple_metric_recipe=simple_metric_recipe,
            )
        )

        cumulative = simple_metric_recipe.cumulative_description is not None
        cumulative_window = (
            simple_metric_recipe.cumulative_description.cumulative_window
            if simple_metric_recipe.cumulative_description is not None
            else None
        )
        cumulative_grain_to_date = (
            simple_metric_recipe.cumulative_description.cumulative_grain_to_date
            if simple_metric_recipe.cumulative_description
            else None
        )

        simple_metric_input = simple_metric_recipe.simple_metric_input
        specs_for_aggregation = InstanceSpecSet(
            simple_metric_input_specs=(SimpleMetricInputSpec(element_name=simple_metric_input.name),),
            metadata_specs=simple_metric_input.specs_to_choose_row,
        )
        spec_properties = SimpleMetricInputSpecProperties.create_from_simple_metric_inputs((simple_metric_input,))

        queried_linkable_specs = simple_metric_recipe.queried_linkable_specs
        queried_agg_time_dimension_specs = tuple(simple_metric_recipe.queried_agg_time_dimension_specs)

        # Without a time group, a time filter or range can select many running totals, e.g. for January 2 and January 3.
        # Adding them would count earlier facts repeatedly, so return the running total at the last selected time.
        closing_time_spec: Optional[TimeDimensionSpec] = None
        pre_aggregation_filters: Sequence[WhereFilterSpec] = simple_metric_recipe.pre_aggregation_filter_specs
        filter_specs_after_closing: Sequence[WhereFilterSpec] = ()
        if cumulative and not queried_agg_time_dimension_specs:
            filter_split = self._query_helper.split_filters_by_aggregation_time_dimension_references(
                metric_reference=simple_metric_input.metric_reference, filter_specs=pre_aggregation_filters
            )
            time_filter_specs = (
                filter_split.filters_with_only_agg_time_dimension_references
                + filter_split.filters_with_mixed_references
            )
            if time_filter_specs or predicate_pushdown_state.time_range_constraint is not None:
                closing_time_spec = self._closing_time_spec(
                    simple_metric_input=simple_metric_input,
                    time_filter_specs=time_filter_specs,
                    time_range_constraint=predicate_pushdown_state.time_range_constraint,
                )
                pre_aggregation_filters = time_filter_specs
                filter_specs_after_closing = filter_split.filters_without_agg_time_dimension_references

        before_aggregation_time_spine_join_description = (
            simple_metric_recipe.before_aggregation_time_spine_join_description
        )
        after_aggregation_time_spine_join_description = (
            simple_metric_recipe.after_aggregation_time_spine_join_description
        )
        uses_offset = (
            bool(input_offsets)
            or (
                before_aggregation_time_spine_join_description
                and before_aggregation_time_spine_join_description.uses_offset
            )
            or (
                after_aggregation_time_spine_join_description
                and after_aggregation_time_spine_join_description.uses_offset
            )
        )

        # Work backward from the output range. A February lag may need all 31
        # January dates. For a windowed metric also retain the history of the first lagged day.
        output_constraint = predicate_pushdown_state.time_range_constraint
        window_constraint = None if uses_offset else output_constraint
        if uses_offset and output_constraint and not input_offsets:
            window_constraint = offset_input_constraint(
                simple_metric_recipe,
                spec_properties,
                output_constraint,
                self._time_period_adjuster,
            )

        time_constraint = window_constraint
        if cumulative and window_constraint:
            granularity = cumulative_grain_to_date
            count = 1 if cumulative_grain_to_date else 0
            if cumulative_window:
                granularity = error_if_not_standard_grain(
                    context="CumulativeMetric.window.granularity", input_granularity=cumulative_window.granularity
                )
                count = cumulative_window.count
            time_constraint = self._time_period_adjuster.expand_time_constraint_for_cumulative_metric(
                window_constraint, granularity, count
            )

        required_linkable_specs = self.__get_required_linkable_specs(
            queried_linkable_specs=queried_linkable_specs,
            filter_specs=(
                *simple_metric_recipe.combined_filter_specs,
                *(predicate for offset in input_offsets for predicate in offset.where_filter_specs),
            ),
            spec_properties=spec_properties,
            each_group_bys=option_set.each_group_bys,
        )

        if closing_time_spec is not None:
            required_linkable_specs = required_linkable_specs.add_specs(
                time_dimension_specs=(closing_time_spec,)
            ).dedupe()

        # Keep dates used only in input filters out of the balance and offset joins.
        source_linkable_specs = required_linkable_specs
        if cumulative_input_filters:
            input_filter_linkables = LinkableSpecSet.merge_iterable(
                predicate.linkable_spec_set for predicate in cumulative_input_filters
            ).dedupe()
            source_linkable_specs = required_linkable_specs.merge(input_filter_linkables).dedupe()

        if source_node_recipe is None:
            logger.debug(
                LazyFormat(
                    "Looking for a simple metric recipe",
                    simple_metric=simple_metric_recipe.simple_metric_input.name,
                    spec_properties=spec_properties,
                    required_linkable_specs=source_linkable_specs,
                )
            )

            if time_constraint is None:
                simple_metric_input_ppd_state = PredicatePushdownState.without_time_range_constraint(
                    predicate_pushdown_state
                )
            else:
                simple_metric_input_ppd_state = PredicatePushdownState.with_time_range_constraint(
                    predicate_pushdown_state, time_range_constraint=time_constraint
                )

            with ExecutionTimer() as execution_timer:
                source_node_recipe = self._find_source_node_recipe(
                    FindSourceNodeRecipeInput(
                        simple_metric_input_specs=spec_properties.simple_metric_input_specs,
                        predicate_pushdown_state=simple_metric_input_ppd_state,
                        linkable_spec_set=source_linkable_specs,
                        optimizations=option_set.optimizations,
                    )
                )

            logger.debug(
                LazyFormat(
                    "Finished source node recipe search",
                    source_node_count=len(self._source_node_set.source_nodes_for_metric_queries),
                    duration=execution_timer.total_duration,
                )
            )

        logger.debug(LazyFormat("Found source node recipe", source_node_recipe=source_node_recipe))

        if source_node_recipe is None:
            raise UnableToSatisfyQueryError(
                LazyFormat(
                    "Unable to join all items in request.",
                    simple_metric_recipe=simple_metric_recipe,
                    required_linkable_specs=source_linkable_specs,
                ).evaluated_value
            )

        required_agg_time_dimension_specs = tuple(
            FrozenOrderedSet(required_linkable_specs.time_dimension_specs).intersection(
                self._metric_lookup.get_aggregation_time_dimension_specs(
                    metric_reference=MetricReference(simple_metric_input.name),
                )
            )
        )
        base_required_agg_time_dimension_specs = tuple(
            TimeDimensionSpec.with_base_grains(required_agg_time_dimension_specs)
        )

        unaggregated_simple_metric_input_node: DataflowPlanNode = source_node_recipe.source_node
        # Resolve unrelated calendars (e.g. payment date) before looking up period
        # anchors or eligible fill values. Only aggregation dates move with a shift.
        source_calendars = tuple(
            spec
            for spec in required_linkable_specs.time_dimension_specs_with_custom_grain
            if uses_offset
            and spec not in required_agg_time_dimension_specs
            and spec not in source_node_recipe.all_linkable_specs_required_for_source_nodes.as_tuple
        )
        # Historical dimensions are valid on the fact date. Resolve them before
        # replacing it with a cumulative window date or an offset date.
        join_targets: Sequence[JoinDescription] = source_node_recipe.join_targets
        # These are always added together with the joins, as the joins can have their inputs.
        dimension_calculations = source_node_recipe.dimension_calculations
        # The dates that become balance dates when transactions are expanded to the dates that they count towards.
        balance_date_specs = base_required_agg_time_dimension_specs
        has_validity_window = any(join_target.validity_window is not None for join_target in join_targets)
        if cumulative and balance_date_specs and has_validity_window:
            # A dimension with a validity window is matched on `metric_time`, which isn't in the query if the metric is
            # grouped by the name of its date, e.g. `order__ordered_at`. It would still be the transaction date.
            balance_date_specs = tuple(
                FrozenOrderedSet(
                    (
                        *balance_date_specs,
                        self._get_minimum_metric_time_spec_for_metric(simple_metric_input.metric_reference),
                    )
                )
            )
        if cumulative_input_filters:
            balance_specs = (
                required_linkable_specs.replace_custom_granularity_with_base_granularity()
                .add_specs(time_dimension_specs=balance_date_specs)
                .dedupe()
            )

            # A dimension with a validity window is matched on the balance date, the same as without an input filter.
            # To do that, keep the join keys here and repeat the joins after transactions are expanded to balance dates.
            join_after_expansion = bool(balance_date_specs) and has_validity_window
            if join_after_expansion:
                balance_specs = self._replace_joined_specs_with_join_keys(
                    source_node=unaggregated_simple_metric_input_node,
                    join_targets=join_targets,
                    linkable_specs=self._dimension_calculator.replace_with_inputs(
                        balance_specs, tuple(recipe.calculation for recipe in dimension_calculations)
                    ),
                )

            # Evaluate input filters on the transaction date and keep mixed predicates intact.
            unaggregated_simple_metric_input_node = self._build_pre_aggregation_plan(
                source_node=unaggregated_simple_metric_input_node,
                join_targets=join_targets,
                dimension_calculations=dimension_calculations,
                custom_granularity_specs=input_filter_linkables.time_dimension_specs_with_custom_grain,
                where_filter_specs=cumulative_input_filters,
                specs_to_keep_for_aggregation=balance_specs.as_instance_spec_set.merge(specs_for_aggregation),
            )
            if not join_after_expansion:
                join_targets = ()
                dimension_calculations = ()
        elif (join_targets or dimension_calculations) and (
            source_calendars
            or input_offsets
            or (
                before_aggregation_time_spine_join_description
                and not before_aggregation_time_spine_join_description.custom_offset_window
            )
        ):
            unaggregated_simple_metric_input_node = self._add_joined_dimensions(
                unaggregated_simple_metric_input_node, join_targets, dimension_calculations
            )
            join_targets = ()
            dimension_calculations = ()

        for spec in source_calendars:
            unaggregated_simple_metric_input_node = JoinToCustomGranularityNode.create(
                parent_node=unaggregated_simple_metric_input_node, time_dimension_spec=spec
            )

        dimension_source = unaggregated_simple_metric_input_node
        # Without a time group or a closing time, the running total is the total over all time.
        if cumulative and (queried_agg_time_dimension_specs or closing_time_spec is not None):
            unaggregated_simple_metric_input_node = JoinOverTimeRangeNode.create(
                parent_node=unaggregated_simple_metric_input_node,
                queried_agg_time_dimension_specs=balance_date_specs,
                window=cumulative_window,
                grain_to_date=cumulative_grain_to_date,
                # Note: we use the original constraint here because the JoinOverTimeRangeNode will eventually get
                # rendered with an interval that expands the join window
                time_range_constraint=window_constraint,
            )

        # If querying an offset metric, join to time spine before aggregation.
        custom_window = (
            before_aggregation_time_spine_join_description.custom_offset_window
            if before_aggregation_time_spine_join_description
            else None
        )
        custom_projection = None
        if queried_agg_time_dimension_specs and (before_aggregation_time_spine_join_description or input_offsets):
            shifted_input = self._apply_input_offsets(
                source=unaggregated_simple_metric_input_node,
                recipe=simple_metric_recipe,
                input_offsets=input_offsets,
                spec_properties=spec_properties,
                aggregation_specs=required_agg_time_dimension_specs,
                output_constraint=predicate_pushdown_state.time_range_constraint,
            )

            unaggregated_simple_metric_input_node = shifted_input.node
            pre_aggregation_filters = shifted_input.filters
            custom_projection = shifted_input.custom_projection
            dimension_source = shifted_input.dimension_source

        custom_specs = (
            custom_mappings(
                queried_linkable_specs,
                pre_aggregation_filters,
                custom_projection.spine_specs if custom_projection and custom_projection.shift_period else (),
            )
            if before_aggregation_time_spine_join_description or input_offsets
            else required_linkable_specs.time_dimension_specs_with_custom_grain
        )
        custom_granularity_specs_to_join = [
            spec
            for spec in custom_specs
            if spec not in source_calendars
            and spec not in source_node_recipe.all_linkable_specs_required_for_source_nodes.as_tuple
        ]
        specs_to_keep_for_aggregation = specs_for_aggregation.merge(
            InstanceSpecSet.create_from_specs(queried_linkable_specs.as_tuple)
        )
        filter_specs_after_snapshot: Sequence[WhereFilterSpec] = ()
        if spec_properties.non_additive_dimension_spec is not None:
            filter_specs_after_snapshot = self._get_filters_to_apply_after_snapshot(
                spec_properties=spec_properties,
                filter_specs=(*pre_aggregation_filters, *filter_specs_after_closing),
                query_filter_specs=option_set.query_filter_specs,
            )
        unaggregated_simple_metric_input_node = self._build_pre_aggregation_plan(
            source_node=unaggregated_simple_metric_input_node,
            join_targets=join_targets,
            dimension_calculations=dimension_calculations,
            custom_granularity_specs=custom_granularity_specs_to_join,
            where_filter_specs=tuple(
                filter_spec for filter_spec in pre_aggregation_filters if filter_spec not in filter_specs_after_snapshot
            ),
            specs_to_keep_for_aggregation=specs_to_keep_for_aggregation,
            spec_properties=spec_properties,
            queried_linkable_specs_for_semi_additive_join=queried_linkable_specs,
            closing_time_spec=closing_time_spec,
            filter_specs_after_closing=tuple(
                filter_spec
                for filter_spec in filter_specs_after_closing
                if filter_spec not in filter_specs_after_snapshot
            ),
            filter_specs_after_snapshot=filter_specs_after_snapshot,
            each_group_bys=option_set.each_group_bys,
        )

        aggregate_node = AggregateSimpleMetricInputsNode.create(
            parent_node=unaggregated_simple_metric_input_node,
            null_fill_value_mapping=NullFillValueMapping.create_from_simple_metric_recipe(simple_metric_recipe),
        )

        filter_inputs = {
            spec for filter_spec in simple_metric_recipe.deferred_filter_specs for spec in filter_spec.linkable_specs
        }
        hidden_filter_inputs = filter_inputs.difference(queried_linkable_specs)
        if not hidden_filter_inputs.issubset(required_agg_time_dimension_specs):
            # An ungrouped fact dimension has no value on a filled date. Substituting NULL would
            # incorrectly suppress empty dates for a fact-only condition in a conjunction.
            raise UnableToSatisfyQueryError(
                "A filter mixing aggregation time and an ungrouped dimension cannot be applied to filled dates. "
                "Group by the dimension or, for AND conditions, use separate filters for time and the dimension."
            )

        output_node: DataflowPlanNode = aggregate_node
        if after_aggregation_time_spine_join_description and queried_agg_time_dimension_specs:
            spine_filter = None
            if uses_offset and after_aggregation_time_spine_join_description.join_type is SqlJoinType.LEFT_OUTER:
                final_filters = (
                    input_offsets[-1].where_filter_specs
                    if input_offsets
                    else simple_metric_recipe.pre_aggregation_filter_specs
                )
                split = self._query_helper.split_filters_by_aggregation_time_dimension_references(
                    simple_metric_input.metric_reference, final_filters
                )
                spine_filter = OffsetSpineFilter.for_fill(
                    split=split,
                    requested_dates=queried_agg_time_dimension_specs,
                    # Include custom keys even if no standard grain was needed for alignment.
                    hidden_dates=tuple(
                        spec
                        for spec in required_agg_time_dimension_specs
                        if spec not in queried_agg_time_dimension_specs
                    ),
                    grouped_specs=queried_linkable_specs.as_tuple,
                    has_date_filter=bool(after_aggregation_time_spine_join_description.time_spine_filter_specs),
                )
                if spine_filter:
                    dimension_source = self._add_joined_dimensions(
                        dimension_source, join_targets, dimension_calculations
                    )
            output_node = self._build_time_spine_join_node_for_after_aggregation(
                join_description=after_aggregation_time_spine_join_description,
                dimension_source=dimension_source,
                spine_filter=spine_filter,
                fill_period=custom_window if custom_projection and custom_projection.shift_period else None,
                source_node=aggregate_node,
                filter_time_specs=()
                if uses_offset
                else tuple(spec for spec in required_agg_time_dimension_specs if spec in filter_inputs),
                split_weeks=not uses_offset and simple_metric_input.agg_time_dimension_grain < TimeGranularity.WEEK,
                queried_agg_time_dimension_specs=queried_agg_time_dimension_specs,
                time_range_constraint=predicate_pushdown_state.time_range_constraint,
            )

        if simple_metric_recipe.deferred_filter_specs:
            output_node = WhereFilterNode.create(
                parent_node=output_node,
                filter_specs=simple_metric_recipe.deferred_filter_specs,
                always_apply=True,
            )

        if hidden_filter_inputs:
            # A requested day determines its month or date parts. Finer filters (e.g. day on
            # month) can match the same aggregate more than once, so collapse those repeats.
            finest_grain = min(
                TimeGranularity.DAY.to_int(),
                min(spec.base_granularity_sort_key for spec in required_agg_time_dimension_specs),
            )
            output_node = SelectorNode.create(
                parent_node=output_node,
                include_specs=self._node_data_set_resolver.get_output_data_set(aggregate_node).instance_set.spec_set,
                distinct=not any(
                    not spec.has_custom_grain and spec.base_granularity_sort_key == finest_grain
                    for spec in queried_agg_time_dimension_specs
                ),
            )

        return output_node

    def _replace_joined_specs_with_join_keys(
        self, source_node: DataflowPlanNode, join_targets: Sequence[JoinDescription], linkable_specs: LinkableSpecSet
    ) -> LinkableSpecSet:
        """Return the specs that `source_node` must output so that `join_targets` can supply the rest later."""
        source_specs = self._node_data_set_resolver.get_output_data_set(
            source_node
        ).instance_set.spec_set.linkable_specs
        join_key_specs: List[LinkableInstanceSpec] = []
        for join_target in join_targets:
            if join_target.join_on_entity is not None:
                join_key_specs.append(EntitySpec.create_from_reference(join_target.join_on_entity))
            join_key_specs.extend(
                partition.start_node_dimension_spec for partition in join_target.join_on_partition_dimensions
            )
            join_key_specs.extend(
                partition.start_node_time_dimension_spec for partition in join_target.join_on_partition_time_dimensions
            )
        return LinkableSpecSet.create_from_specs(
            tuple(spec for spec in linkable_specs.as_tuple if spec in source_specs) + tuple(join_key_specs)
        ).dedupe()

    def _add_joined_dimensions(
        self,
        node: DataflowPlanNode,
        join_targets: Sequence[JoinDescription],
        dimension_calculations: Sequence[DimensionCalculationRecipe],
    ) -> DataflowPlanNode:
        if join_targets:
            node = JoinOnEntitiesNode.create(left_node=node, join_targets=join_targets)
        return self._dimension_calculator.add_dimensions(node, dimension_calculations)

    def _build_pre_aggregation_plan(
        self,
        source_node: DataflowPlanNode,
        specs_to_keep_for_aggregation: InstanceSpecSet,
        join_targets: Sequence[JoinDescription] = (),
        custom_granularity_specs: Sequence[TimeDimensionSpec] = (),
        where_filter_specs: Sequence[WhereFilterSpec] = (),
        time_range_constraint: Optional[TimeRangeConstraint] = None,
        spec_properties: Optional[SimpleMetricInputSpecProperties] = None,
        queried_linkable_specs_for_semi_additive_join: Optional[LinkableSpecSet] = None,
        closing_time_spec: Optional[TimeDimensionSpec] = None,
        filter_specs_after_closing: Sequence[WhereFilterSpec] = (),
        filter_specs_after_snapshot: Sequence[WhereFilterSpec] = (),
        distinct: bool = False,
        each_group_bys: Sequence[EachGroupBy] = (),
        aggregated_dimension_joins: Sequence[AggregatedDimensionJoin] = (),
        dimension_calculations: Sequence[DimensionCalculationRecipe] = (),
    ) -> DataflowPlanNode:
        """Adds standard pre-aggegation steps after building source node and before aggregation.

        If `closing_time_spec` is set, only the rows at its latest value remain after `where_filter_specs` are applied.
        `filter_specs_after_closing` run on those rows, so they can't change which time is the latest.
        For a metric with a non-additive dimension, `filter_specs_after_snapshot` run on the selected snapshot rows.
        The groups of `each_group_bys` are joined at the end, as this repeats rows.
        `aggregated_dimension_joins` are for the IDs that the rows have after the joins with `join_targets`, and
        `dimension_calculations` can use everything that is joined.
        """
        output_node = source_node
        non_additive_dimension_spec = spec_properties.non_additive_dimension_spec if spec_properties else None

        if join_targets:
            output_node = JoinOnEntitiesNode.create(left_node=output_node, join_targets=join_targets)

        if aggregated_dimension_joins:
            output_node = JoinAggregatedDimensionsNode.create(output_node, aggregated_dimension_joins)

        output_node = self._dimension_calculator.add_dimensions(output_node, dimension_calculations)

        for custom_granularity_spec in custom_granularity_specs:
            output_node = JoinToCustomGranularityNode.create(
                parent_node=output_node, time_dimension_spec=custom_granularity_spec
            )

        # Filter to specs needed for the rest of the query. This is needed to remove the potential for column name
        # conflicts for elements not needed in the query.
        specs_to_keep_before_constraints = self._get_specs_to_keep_before_constraints(
            output_node=output_node,
            specs_to_keep_for_aggregation=EachGroupBy.replace_with_row_entities(
                each_group_bys, specs_to_keep_for_aggregation
            ),
            where_filter_specs=(*where_filter_specs, *filter_specs_after_closing, *filter_specs_after_snapshot),
            time_range_constraint=time_range_constraint,
            spec_properties=spec_properties,
            non_additive_dimension_spec=non_additive_dimension_spec,
        )
        if closing_time_spec is not None:
            specs_to_keep_before_constraints = specs_to_keep_before_constraints.merge(
                InstanceSpecSet.create_from_specs((closing_time_spec,))
            ).dedupe()
        output_node = SelectorNode.create(parent_node=output_node, include_specs=specs_to_keep_before_constraints)

        if len(where_filter_specs) > 0:
            output_node = WhereFilterNode.create(parent_node=output_node, filter_specs=where_filter_specs)

        if time_range_constraint:
            output_node = ConstrainTimeRangeNode.create(
                parent_node=output_node, time_range_constraint=time_range_constraint
            )

        if closing_time_spec is not None:
            output_node = SemiAdditiveJoinNode.create(
                parent_node=output_node,
                entity_references=(),
                time_dimension_spec=closing_time_spec,
                agg_by_function=AggregationType.MAX,
            )
            if len(filter_specs_after_closing) > 0:
                output_node = WhereFilterNode.create(parent_node=output_node, filter_specs=filter_specs_after_closing)

        if spec_properties and non_additive_dimension_spec:
            if queried_linkable_specs_for_semi_additive_join is None:
                raise ValueError(
                    "`queried_linkable_specs_for_semi_additive_join` must be provided in when building pre-aggregation plan "
                    "if `non_additive_dimension_spec` is present."
                )
            output_node = self._build_semi_additive_join_node(
                spec_properties=spec_properties,
                queried_linkable_specs=queried_linkable_specs_for_semi_additive_join,
                parent_node=output_node,
            )
            if len(filter_specs_after_snapshot) > 0:
                output_node = WhereFilterNode.create(parent_node=output_node, filter_specs=filter_specs_after_snapshot)

        for each in each_group_bys:
            output_node = JoinToEachNode.create(
                parent_node=output_node, each=each, read_models=each.rows.model_references
            )

        output_node = SelectorNode.create(
            parent_node=output_node, include_specs=specs_to_keep_for_aggregation, distinct=distinct
        )

        return output_node

    def _get_specs_to_keep_before_constraints(
        self,
        output_node: DataflowPlanNode,
        specs_to_keep_for_aggregation: InstanceSpecSet,
        where_filter_specs: Sequence[WhereFilterSpec],
        time_range_constraint: Optional[TimeRangeConstraint],
        spec_properties: Optional[SimpleMetricInputSpecProperties],
        non_additive_dimension_spec: Optional[NonAdditiveDimensionSpec],
    ) -> InstanceSpecSet:
        specs_to_keep_before_constraints = specs_to_keep_for_aggregation
        # Include specs needed for where constraints.
        for where_filter_spec in where_filter_specs:
            specs_to_keep_before_constraints = specs_to_keep_before_constraints.merge(
                where_filter_spec.instance_spec_set
            )
        # Include specs needed for time constraints.
        if time_range_constraint:
            time_constraint_spec = self._node_data_set_resolver.get_output_data_set(
                output_node
            ).metric_time_instance_for_time_constraint.spec
            specs_to_keep_before_constraints = specs_to_keep_before_constraints.merge(
                InstanceSpecSet.create_from_specs((time_constraint_spec,))
            )
        # Include specs needed for the semi-additive join.
        if spec_properties and non_additive_dimension_spec:
            semi_additive_join_specs: Tuple[InstanceSpec, ...] = tuple(
                EntitySpec.create_from_reference(entity_reference)
                for entity_reference in non_additive_dimension_spec.window_grouping_references
            )
            semi_additive_join_specs += (non_additive_dimension_spec.name_as_time_dimension_spec(spec_properties),)
            specs_to_keep_before_constraints = specs_to_keep_before_constraints.merge(
                InstanceSpecSet.create_from_specs(semi_additive_join_specs)
            )
        return specs_to_keep_before_constraints.dedupe()

    def _get_snapshot_time_specs(
        self, spec_properties: SimpleMetricInputSpecProperties
    ) -> OrderedSet[TimeDimensionSpec]:
        """Return the specs for the non-additive dimension, at every grain and date part."""
        non_additive_dimension_spec = spec_properties.non_additive_dimension_spec
        if non_additive_dimension_spec is None:
            raise ValueError(LazyFormat("Expected a non-additive dimension", spec_properties=spec_properties))
        # Only local time dimensions partition snapshots. A joined model can have a date with the same name.
        metric_references = tuple(
            MetricReference(spec.element_name) for spec in spec_properties.simple_metric_input_specs
        )
        if non_additive_dimension_spec.name == spec_properties.agg_time_dimension.element_name:
            # This includes both the model dimension and metric_time at every supported grain and date part.
            return self._metric_lookup.get_aggregation_time_dimension_specs(metric_references[0])
        local_items = self._metric_lookup.get_common_group_by_items(
            metric_references=metric_references,
            set_filter=GroupByItemSetFilter.create(element_name_allowlist=(non_additive_dimension_spec.name,)),
            joins_disallowed=True,
        )
        return FrozenOrderedSet(group_specs_by_type(local_items.specs).time_dimension_specs)

    def _get_filters_to_apply_after_snapshot(
        self,
        spec_properties: SimpleMetricInputSpecProperties,
        filter_specs: Sequence[WhereFilterSpec],
        query_filter_specs: Sequence[WhereFilterSpec],
    ) -> Sequence[WhereFilterSpec]:
        """Return the query filters that show a part of the snapshot instead of choosing it.

        e.g. an account has a balance of $100 on January 1 (open) and $0 on January 2 (closed). With `status = 'open'`,
        the latest balance is still the one on January 2, so the account isn't in the result. This gives the same value as
        the `open` row when grouping by status.

        Filters on dates choose the period to take the snapshot from, and filters in metric definitions choose the rows
        that the metric is about. Both apply before the snapshot is selected.
        """
        date_specs = {
            *self._get_snapshot_time_specs(spec_properties),
            *self._metric_lookup.get_aggregation_time_dimension_specs(
                MetricReference(spec_properties.simple_metric_input_specs[0].element_name)
            ),
        }
        return tuple(
            filter_spec
            for filter_spec in query_filter_specs
            # A filter that is listed more often than in the query is also in a metric definition.
            if 0 < filter_specs.count(filter_spec) <= query_filter_specs.count(filter_spec)
            and date_specs.isdisjoint(filter_spec.linkable_specs)
        )

    def _build_semi_additive_join_node(
        self,
        spec_properties: SimpleMetricInputSpecProperties,
        queried_linkable_specs: LinkableSpecSet,
        parent_node: DataflowPlanNode,
    ) -> SemiAdditiveJoinNode:
        non_additive_dimension_spec = spec_properties.non_additive_dimension_spec
        assert (
            non_additive_dimension_spec
        ), "_build_semi_additive_join_node() should only be called if there is a non_additive_dimension_spec."
        window_specs = self._get_snapshot_time_specs(spec_properties)
        queried_time_dimension_specs = tuple(
            spec for spec in queried_linkable_specs.time_dimension_specs if spec in window_specs
        )
        time_dimension_spec = non_additive_dimension_spec.name_as_time_dimension_spec(spec_properties)
        window_groupings = non_additive_dimension_spec.window_grouping_references
        return SemiAdditiveJoinNode.create(
            parent_node=parent_node,
            entity_references=window_groupings,
            time_dimension_spec=time_dimension_spec,
            agg_by_function=non_additive_dimension_spec.window_choice,
            queried_time_dimension_specs=queried_time_dimension_specs,
        )

    def _choose_time_spine_sources(
        self, required_time_spine_specs: Sequence[TimeDimensionSpec]
    ) -> Tuple[TimeSpineSource, ...]:
        """Choose the time spine source that can satisfy the required time spine specs."""
        return TimeSpineSource.choose_time_spine_sources(
            required_time_spine_specs=required_time_spine_specs,
            time_spine_sources=self._source_node_builder.time_spine_sources,
        )

    def _choose_time_spine_metric_time_nodes(
        self, required_time_spine_specs: Sequence[TimeDimensionSpec]
    ) -> Tuple[MetricTimeDimensionTransformNode, ...]:
        """Return the MetricTimeDimensionTransform time spine node needed to satisfy the specs."""
        time_spine_sources = self._choose_time_spine_sources(required_time_spine_specs)
        return tuple(
            self._source_node_set.time_spine_metric_time_nodes[time_spine_source.base_granularity]
            for time_spine_source in time_spine_sources
        )

    def _choose_time_spine_read_node(self, time_spine_source: TimeSpineSource) -> ReadSqlSourceNode:
        """Return the MetricTimeDimensionTransform time spine node needed to satisfy the specs."""
        return self._source_node_set.time_spine_read_nodes[time_spine_source.base_granularity]

    def _build_time_spine_node(
        self,
        queried_time_spine_specs: Sequence[TimeDimensionSpec],
        join_on_time_dimension_spec: TimeDimensionSpec,
        where_filter_specs: Sequence[WhereFilterSpec] = (),
        time_range_constraint: Optional[TimeRangeConstraint] = None,
        custom_offset_window: Optional[TimeWindow] = None,
        use_offset_custom_granularity_node: bool = False,
        constrain_physical_time: bool = False,
        split_weeks: bool = False,
    ) -> DataflowPlanNode:
        """Return the time spine node needed to satisfy the specs."""
        required_specs = tuple(queried_time_spine_specs)
        # A whole-period offset already exposes the original base date for the fact join.
        # Only compute a temporal projection of the label for actual filters and bounds.
        if not use_offset_custom_granularity_node and join_on_time_dimension_spec not in required_specs:
            required_specs = (join_on_time_dimension_spec,) + required_specs

        specs_to_keep_for_aggregation = required_specs  # Filter to specs should not include where filter specs

        for filter_spec in where_filter_specs:
            for time_dimension_spec in filter_spec.linkable_spec_set.time_dimension_specs:
                if time_dimension_spec not in required_specs:
                    required_specs += (time_dimension_spec,)

        # A filter-only custom grain must be looked up on the shifted date. An ordinary
        # spine can supply a custom grain directly if the selected source defines it.
        if custom_offset_window:
            available_custom_grains: Sequence[str] = ()
            # Bound the shifted spine before joining a potentially finer fact timestamp.
            constraint_grain = self._get_base_grain_for_custom_grain(custom_offset_window.granularity)
            if time_range_constraint and constraint_grain > TimeGranularity.SECOND:
                full_periods = self._time_period_adjuster.expand_time_constraint_to_fill_granularity(
                    time_range_constraint, constraint_grain
                )
                if time_range_constraint != full_periods:
                    raise UnableToSatisfyQueryError(
                        f"Custom offsets require complete {constraint_grain.value} periods for time constraints."
                    )
            # A shifted day cannot recover a fact's hour, nor a shifted week its weekday.
            if any(
                (spec.base_granularity is not None and spec.base_granularity < constraint_grain)
                or (spec.date_part is not None and constraint_grain not in spec.date_part.compatible_granularities)
                for spec in required_specs
            ):
                raise UnableToSatisfyQueryError(
                    f"Custom offsets cannot project or filter aggregation time finer than the {constraint_grain.value} "
                    "grain of their calendar."
                )
            if not custom_offset_window.count and not use_offset_custom_granularity_node:
                custom_offset_window = None
        if not custom_offset_window:
            # A weekly spine loses January days in the week of December 30. Finer facts
            # need both portions of the week, but weekly facts belong to the start date.
            source_specs = required_specs
            if split_weeks:
                grains = {spec.base_granularity or TimeGranularity.DAY for spec in required_specs}
                if min(grains) is TimeGranularity.WEEK and len(grains) > 1:
                    day = ExpandedTimeGranularity.from_time_granularity(TimeGranularity.DAY)
                    source_specs += (DataSet.metric_time_dimension_spec(day),)
            smallest_time_spine_source = self._choose_time_spine_sources(source_specs)[0]
            available_custom_grains = smallest_time_spine_source.custom_grain_names
            constraint_grain = smallest_time_spine_source.base_granularity

        if time_range_constraint and (
            custom_offset_window
            or constrain_physical_time
            or not DataSet.is_time_constraint_spec(join_on_time_dimension_spec)
        ):
            required_specs += (
                DataSet.metric_time_dimension_spec(ExpandedTimeGranularity.from_time_granularity(constraint_grain)),
            )

            if not custom_offset_window:
                # A partial day still needs midnight from a daily spine. Expand only the spine range,
                # leaving the fact predicate at its original precision.
                time_range_constraint = self._time_period_adjuster.expand_time_constraint_to_fill_granularity(
                    time_constraint=time_range_constraint, granularity=max(constraint_grain, TimeGranularity.SECOND)
                )

        if use_offset_custom_granularity_node:
            required_specs = tuple(FrozenOrderedSet(required_specs))
            custom_grain_specs_to_join: tuple[TimeDimensionSpec, ...] = ()
        else:
            required_specs, custom_grain_specs_to_join = time_spine_projection(required_specs, available_custom_grains)
        should_dedupe = False
        if custom_offset_window:
            time_spine_node = self.build_custom_offset_time_spine_node(
                offset_window=custom_offset_window,
                required_time_spine_specs=required_specs,
                use_offset_custom_granularity_node=use_offset_custom_granularity_node,
            )
            specs_to_keep_for_aggregation = self._node_data_set_resolver.get_output_data_set(
                time_spine_node
            ).instance_set.spec_set.time_dimension_specs
        else:
            read_node = self._choose_time_spine_read_node(smallest_time_spine_source)

            time_spine_node = alias_time_spine(read_node, required_specs)
            # If the base grain of the time spine isn't selected, it will have duplicate rows that need deduping.
            should_dedupe = ExpandedTimeGranularity.from_time_granularity(
                smallest_time_spine_source.base_granularity
            ) not in {spec.time_granularity for spec in specs_to_keep_for_aggregation}

        return self._build_pre_aggregation_plan(
            source_node=time_spine_node,
            specs_to_keep_for_aggregation=InstanceSpecSet(time_dimension_specs=specs_to_keep_for_aggregation),
            time_range_constraint=time_range_constraint,
            where_filter_specs=where_filter_specs,
            custom_granularity_specs=custom_grain_specs_to_join,
            distinct=should_dedupe,
        )

    def _get_time_spine_read_node_for_custom_grain(self, custom_grain: str) -> ReadSqlSourceNode:
        """Return the read node for the custom grain."""
        time_spine_sources = self._choose_time_spine_sources(
            (DataSet.metric_time_dimension_spec(self._semantic_model_lookup.custom_granularities[custom_grain]),)
        )
        time_spine_source = time_spine_sources[0]
        return self._choose_time_spine_read_node(time_spine_source)

    def build_custom_offset_time_spine_node(
        self,
        offset_window: TimeWindow,
        required_time_spine_specs: Tuple[TimeDimensionSpec, ...],
        use_offset_custom_granularity_node: bool,
    ) -> DataflowPlanNode:
        """Builds an OffsetByCustomGranularityNode used for custom offset windows."""
        time_spine_read_node = self._get_time_spine_read_node_for_custom_grain(offset_window.granularity)
        if use_offset_custom_granularity_node:
            return build_period_offset(time_spine_read_node, offset_window, required_time_spine_specs)

        return OffsetBaseGrainByCustomGrainNode.create(
            time_spine_node=time_spine_read_node,
            offset_window=offset_window,
            required_time_spine_specs=required_time_spine_specs,
        )

    def _sort_by_base_granularity(self, time_dimension_specs: Iterable[TimeDimensionSpec]) -> List[TimeDimensionSpec]:
        """Sort the time dimensions by their base granularity.

        Specs with date part will come after specs without it. Standard grains will come before custom.
        """
        return sorted(
            time_dimension_specs,
            key=lambda spec: (
                spec.date_part is not None,
                spec.has_custom_grain,
                spec.base_granularity_sort_key,
            ),
        )

    def _determine_time_spine_join_spec(
        self, join_spec_grain: TimeGranularity, required_time_spine_specs: Sequence[TimeDimensionSpec]
    ) -> TimeDimensionSpec:
        """Determine the spec to join on for a time spine join.

        Defaults to metric_time if it is included in the request, else the agg_time_dimension.
        """
        expanded_grain = ExpandedTimeGranularity.from_time_granularity(join_spec_grain)
        join_on_time_dimension_spec = DataSet.metric_time_dimension_spec(time_granularity=expanded_grain)
        if not LinkableSpecSet(time_dimension_specs=tuple(required_time_spine_specs)).contains_metric_time:
            sample_agg_time_dimension_spec = required_time_spine_specs[0]
            join_on_time_dimension_spec = sample_agg_time_dimension_spec.with_grain(time_granularity=expanded_grain)
        return join_on_time_dimension_spec

    class _EvaluationNodeToDataflowNodeConverter(MetricQueryNodeVisitor[DataflowPlanNode]):
        """Visitor that returns the appropriate dataflow branch for each metric evaluation node."""

        def __init__(
            self,
            dataflow_plan_builder: DataflowPlanBuilder,
            filter_spec_factory: WhereFilterSpecFactory,
            input_dataflow_plan_nodes: Iterable[DataflowPlanNode],
            option_set: DataflowPlanOptionSet,
            simple_metric_node_cache: ResultCache[MetricQueryElement, DataflowPlanNode],
        ) -> None:
            self._dataflow_plan_builder = dataflow_plan_builder
            self._filter_spec_factory = filter_spec_factory
            self._option_set = option_set
            self._input_dataflow_plan_nodes = tuple(input_dataflow_plan_nodes)
            self._simple_metric_node_cache = simple_metric_node_cache

        @override
        def visit_simple_metrics_query_node(self, node: SimpleMetricsQueryNode) -> DataflowPlanNode:
            simple_metric_nodes: list[DataflowPlanNode] = []

            for simple_metric_spec in node.output_metric_specs:
                build_node_input = MetricQueryElement(
                    metric_spec=simple_metric_spec, query_properties=node.query_properties
                )
                cache_entry = self._simple_metric_node_cache.get(build_node_input)
                if cache_entry is not None:
                    simple_metric_node = cache_entry.value
                else:
                    simple_metric_node = self._simple_metric_node_cache.set_and_get(
                        key=build_node_input,
                        value=self._dataflow_plan_builder._build_with_filter_names(
                            lambda query_properties: self._dataflow_plan_builder._build_simple_metric_output_node(
                                metric_spec=simple_metric_spec,
                                query_properties=query_properties,
                                filter_spec_factory=self._filter_spec_factory,
                                option_set=self._option_set,
                            ),
                            metric_spec=simple_metric_spec,
                            query_properties=node.query_properties,
                            filter_spec_factory=self._filter_spec_factory,
                        ),
                    )
                simple_metric_nodes.append(simple_metric_node)

            if len(simple_metric_nodes) == 1:
                return simple_metric_nodes[0]

            return CombineAggregatedOutputsNode.create(simple_metric_nodes)

        @override
        def visit_cumulative_metric_query_node(self, node: CumulativeMetricQueryNode) -> DataflowPlanNode:
            return self._dataflow_plan_builder._build_with_filter_names(
                lambda query_properties: self._dataflow_plan_builder._build_cumulative_metric_output_node(
                    metric_spec=node.metric_spec,
                    query_properties=query_properties,
                    filter_spec_factory=self._filter_spec_factory,
                    option_set=self._option_set,
                ),
                metric_spec=node.metric_spec,
                query_properties=node.query_properties,
                filter_spec_factory=self._filter_spec_factory,
            )

        @override
        def visit_conversion_metric_query_node(self, node: ConversionMetricQueryNode) -> DataflowPlanNode:
            return self._dataflow_plan_builder._build_with_filter_names(
                lambda query_properties: self._dataflow_plan_builder._build_conversion_metric_output_node(
                    metric_spec=node.metric_spec,
                    query_properties=query_properties,
                    filter_spec_factory=self._filter_spec_factory,
                    option_set=self._option_set,
                ),
                metric_spec=node.metric_spec,
                query_properties=node.query_properties,
                filter_spec_factory=self._filter_spec_factory,
            )

        @override
        def visit_derived_metrics_query_node(self, node: DerivedMetricsQueryNode) -> DataflowPlanNode:
            derived_metric_nodes = []
            # The nodes are combined, so pass through each metric once to avoid columns with the same name.
            passthrough_metric_specs: OrderedSet[MetricSpec] = node.passthrough_metric_specs
            for computed_metric_spec in node.computed_metric_specs:
                result_for_one_computed_spec = self._dataflow_plan_builder._build_derived_metric_output_node(
                    metric_spec=computed_metric_spec,
                    passthrough_metric_specs=passthrough_metric_specs,
                    query_properties=node.query_properties,
                    option_set=self._option_set,
                    input_dataflow_plan_nodes=self._input_dataflow_plan_nodes,
                )
                derived_metric_nodes.append(result_for_one_computed_spec)
                passthrough_metric_specs = FrozenOrderedSet()

            derived_metric_node_count = len(derived_metric_nodes)
            if derived_metric_node_count == 0:
                raise EhatInternalError(
                    LazyFormat(
                        "No derived metric nodes generated",
                        node=node,
                    )
                )
            elif derived_metric_node_count == 1:
                return derived_metric_nodes[0]
            else:
                return CombineAggregatedOutputsNode.create(derived_metric_nodes)

        @override
        def visit_top_level_query_node(self, node: TopLevelQueryNode) -> DataflowPlanNode:
            input_dataflow_plan_node_count = len(self._input_dataflow_plan_nodes)
            if input_dataflow_plan_node_count == 0:
                raise EhatInternalError(
                    LazyFormat(
                        "A top level query node requires input dataflow plan nodes",
                        node=node,
                    )
                )
            elif input_dataflow_plan_node_count == 1:
                return self._input_dataflow_plan_nodes[0]
            else:
                return CombineAggregatedOutputsNode.create(
                    self._input_dataflow_plan_nodes,
                )
