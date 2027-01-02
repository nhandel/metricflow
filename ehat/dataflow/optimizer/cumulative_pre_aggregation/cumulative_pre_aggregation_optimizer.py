from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from ehat_semantics.dag.ehat_dag import DagId
from ehat_semantics.dag.id_prefix import StaticIdPrefix
from ehat_semantics.model.semantic_manifest_lookup import SemanticManifestLookup
from ehat_semantics.specs.column_assoc import ColumnAssociationResolver
from ehat_semantics.specs.entity_spec import EntitySpec
from ehat_semantics.specs.instance_spec import InstanceSpec
from ehat_semantics.specs.spec_set import InstanceSpecSet
from ehat_semantics.specs.time_dimension_spec import TimeDimensionSpec
from ehat_semantics.specs.where_filter.where_filter_spec import WhereFilterSpec
from ehat_semantics.sql.sql_join_type import SqlJoinType
from ehat_semantics.toolkit.ehat_logging.lazy_formattable import LazyFormat
from typing_extensions import override

from ehat.dataflow.builder.aggregation_helper import NullFillValueMapping
from ehat.dataflow.dataflow_plan import DataflowPlan, DataflowPlanNode
from ehat.dataflow.dataflow_plan_visitor import DataflowPlanNodeVisitorWithDefaultHandler
from ehat.dataflow.nodes.aggregate_simple_metric_inputs import AggregateSimpleMetricInputsNode
from ehat.dataflow.nodes.constrain_time import ConstrainTimeRangeNode
from ehat.dataflow.nodes.filter_elements import SelectorNode
from ehat.dataflow.nodes.join_over_time import JoinOverTimeRangeNode
from ehat.dataflow.nodes.join_to_base import JoinDescription, JoinOnEntitiesNode
from ehat.dataflow.nodes.join_to_custom_granularity import JoinToCustomGranularityNode
from ehat.dataflow.nodes.metric_time_transform import MetricTimeDimensionTransformNode
from ehat.dataflow.nodes.read_sql_source import ReadSqlSourceNode
from ehat.dataflow.nodes.semi_additive_join import SemiAdditiveJoinNode
from ehat.dataflow.nodes.where_filter import WhereFilterNode
from ehat.dataflow.nodes.window_reaggregation_node import WindowReaggregationNode
from ehat.dataflow.optimizer.cumulative_pre_aggregation.first_time_per_period import join_first_time_per_period_only
from ehat.dataflow.optimizer.dataflow_plan_optimizer import DataflowPlanOptimizer
from ehat.dataset.dataset_classes import DataSet
from ehat.plan_conversion.sql_expression_safety import extract_unqualified_column_names
from ehat.plan_conversion.to_sql_plan.dataflow_to_subquery import DataflowNodeToSqlSubqueryVisitor
from ehat.plan_conversion.to_sql_plan.sql_join_builder import SqlPlanJoinBuilder
from ehat_semantic_interfaces.naming.keywords import METRIC_TIME_ELEMENT_NAME
from ehat_semantic_interfaces.references import EntityReference, SemanticModelReference
from ehat_semantic_interfaces.type_enums import AggregationType, EntityType, PeriodAggregation, TimeGranularity

logger = logging.getLogger(__name__)

# COUNT is transformed into SUM during semantic manifest parsing
# (`ehat_semantic_interfaces/transformations/convert_count.py`), so {SUM, MIN, MAX}
# covers all decomposable cumulative aggregations under two-stage re-aggregation.
# Note: for floating-point (IEEE-754) columns, two-stage SUM can differ by rounding ULP due to
# non-associativity of floating-point addition (just as parallel warehouse execution can).
_DECOMPOSABLE_AGGREGATION_TYPES: FrozenSet[AggregationType] = frozenset(
    (
        AggregationType.SUM,
        AggregationType.MIN,
        AggregationType.MAX,
    )
)

# Join types whose row-preservation semantics are safe under pushdown before an INNER time-range join.
_SAFE_PUSHABLE_JOIN_TYPES: FrozenSet[SqlJoinType] = frozenset(
    (
        SqlJoinType.LEFT_OUTER,
        SqlJoinType.INNER,
    )
)


def _select_scd_metric_time_spec(dataset: DataSet) -> Optional[TimeDimensionSpec]:
    """Return the exact `metric_time` spec selected by `SqlPlanJoinBuilder` for an SCD validity-window join."""
    selected = SqlPlanJoinBuilder.select_metric_time_instance_for_validity_window_join(dataset)
    return selected.spec if selected is not None else None


class _ChainStepKind(Enum):
    """Classification of nodes encountered between `AggregateSimpleMetricInputsNode` and `JoinOverTimeRangeNode`."""

    SELECTOR = "selector"
    CONSTRAIN_TIME_RANGE = "constrain_time_range"
    WHERE_FILTER = "where_filter"
    JOIN_TO_CUSTOM_GRANULARITY = "join_to_custom_granularity"
    JOIN_ON_ENTITIES = "join_on_entities"
    JOIN_OVER_TIME_RANGE = "join_over_time_range"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class _ClassifiedChainStep:
    """Typed payload returned when classifying a single node in a cumulative pre-aggregation chain."""

    # Discriminator identifying which optional node field is populated.
    kind: _ChainStepKind
    # Populated when `kind` is `SELECTOR`.
    selector_node: Optional[SelectorNode] = None
    # Populated when `kind` is `CONSTRAIN_TIME_RANGE`.
    constrain_time_range_node: Optional[ConstrainTimeRangeNode] = None
    # Populated when `kind` is `WHERE_FILTER`.
    where_filter_node: Optional[WhereFilterNode] = None
    # Populated when `kind` is `JOIN_TO_CUSTOM_GRANULARITY`.
    join_to_custom_granularity_node: Optional[JoinToCustomGranularityNode] = None
    # Populated when `kind` is `JOIN_ON_ENTITIES`.
    join_on_entities_node: Optional[JoinOnEntitiesNode] = None
    # Populated when `kind` is `JOIN_OVER_TIME_RANGE`.
    join_over_time_range_node: Optional[JoinOverTimeRangeNode] = None


class _ChainStepClassifier(DataflowPlanNodeVisitorWithDefaultHandler[_ClassifiedChainStep]):
    """Classifies nodes along a linear chain above `JoinOverTimeRangeNode` without `isinstance`."""

    @override
    def _default_handler(self, node: DataflowPlanNode) -> _ClassifiedChainStep:
        return _ClassifiedChainStep(kind=_ChainStepKind.UNSUPPORTED)

    @override
    def visit_selector_node(self, node: SelectorNode) -> _ClassifiedChainStep:
        return _ClassifiedChainStep(kind=_ChainStepKind.SELECTOR, selector_node=node)

    @override
    def visit_constrain_time_range_node(self, node: ConstrainTimeRangeNode) -> _ClassifiedChainStep:
        return _ClassifiedChainStep(kind=_ChainStepKind.CONSTRAIN_TIME_RANGE, constrain_time_range_node=node)

    @override
    def visit_where_constraint_node(self, node: WhereFilterNode) -> _ClassifiedChainStep:
        return _ClassifiedChainStep(kind=_ChainStepKind.WHERE_FILTER, where_filter_node=node)

    @override
    def visit_join_to_custom_granularity_node(self, node: JoinToCustomGranularityNode) -> _ClassifiedChainStep:
        return _ClassifiedChainStep(
            kind=_ChainStepKind.JOIN_TO_CUSTOM_GRANULARITY,
            join_to_custom_granularity_node=node,
        )

    @override
    def visit_join_on_entities_node(self, node: JoinOnEntitiesNode) -> _ClassifiedChainStep:
        return _ClassifiedChainStep(kind=_ChainStepKind.JOIN_ON_ENTITIES, join_on_entities_node=node)

    @override
    def visit_join_over_time_range_node(self, node: JoinOverTimeRangeNode) -> _ClassifiedChainStep:
        return _ClassifiedChainStep(kind=_ChainStepKind.JOIN_OVER_TIME_RANGE, join_over_time_range_node=node)


@dataclass(frozen=True)
class _SourceSubgraphInspectionResult:
    """Result of validating the subgraph directly upstream of `JoinOverTimeRangeNode`."""

    # True iff every node below `JoinOverTimeRangeNode` is in the supported source-chain subset.
    is_valid: bool
    # All semantic models referenced by `ReadSqlSourceNode`s in the validated source subgraph.
    source_semantic_models: FrozenSet[SemanticModelReference]


class _SourceSubgraphValidator(DataflowPlanNodeVisitorWithDefaultHandler[_SourceSubgraphInspectionResult]):
    """Validates that a `JoinOverTimeRangeNode` parent is a clean single-semantic-model source branch.

    Allowed nodes below `JoinOverTimeRangeNode`:
      - `ReadSqlSourceNode` (must reference a semantic model)
      - `MetricTimeDimensionTransformNode`
      - `ConstrainTimeRangeNode` (predicate pushdown expanded window)
      - `WhereFilterNode` (pushed source-level categorical filters)
    """

    @override
    def _default_handler(self, node: DataflowPlanNode) -> _SourceSubgraphInspectionResult:
        return _SourceSubgraphInspectionResult(is_valid=False, source_semantic_models=frozenset())

    @override
    def visit_source_node(self, node: ReadSqlSourceNode) -> _SourceSubgraphInspectionResult:
        semantic_model_ref = node.data_set.semantic_model_reference
        if semantic_model_ref is None:
            return _SourceSubgraphInspectionResult(is_valid=False, source_semantic_models=frozenset())
        return _SourceSubgraphInspectionResult(
            is_valid=True,
            source_semantic_models=frozenset((semantic_model_ref,)),
        )

    @override
    def visit_metric_time_dimension_transform_node(
        self, node: MetricTimeDimensionTransformNode
    ) -> _SourceSubgraphInspectionResult:
        return node.parent_node.accept(self)

    @override
    def visit_constrain_time_range_node(self, node: ConstrainTimeRangeNode) -> _SourceSubgraphInspectionResult:
        return node.parent_node.accept(self)

    @override
    def visit_where_constraint_node(self, node: WhereFilterNode) -> _SourceSubgraphInspectionResult:
        return node.parent_node.accept(self)


@dataclass(frozen=True)
class _ExtractedCumulativeChain:
    """Linear chain between `AggregateSimpleMetricInputsNode` and `JoinOverTimeRangeNode`."""

    # Immediate `SelectorNode` feeding the outer `AggregateSimpleMetricInputsNode`.
    outer_selector: SelectorNode
    # The cumulative `JoinOverTimeRangeNode` anchored at the bottom of the chain.
    join_over_time_range_node: JoinOverTimeRangeNode
    # Optional single `JoinOnEntitiesNode` sitting above `JoinOverTimeRangeNode`.
    join_on_entities_node: Optional[JoinOnEntitiesNode]
    # `JoinToCustomGranularityNode`s above `JoinOverTimeRangeNode`, in bottom-up execution order.
    custom_gran_nodes: Tuple[JoinToCustomGranularityNode, ...]
    # `WhereFilterNode`s above `JoinOverTimeRangeNode`, in bottom-up execution order.
    where_filter_nodes: Tuple[WhereFilterNode, ...]
    # `ConstrainTimeRangeNode`s above `JoinOverTimeRangeNode`, in bottom-up execution order.
    constrain_time_range_nodes: Tuple[ConstrainTimeRangeNode, ...]


@dataclass(frozen=True)
class _FilterGroup:
    """A group of `WhereFilterSpec`s preserving the original `WhereFilterNode.always_apply` flag."""

    # Filter specs belonging to a single reconstructed `WhereFilterNode`.
    filter_specs: Tuple[WhereFilterSpec, ...]
    # Original `WhereFilterNode.always_apply` flag to preserve verbatim.
    always_apply: bool


class CumulativePreAggregationOptimizer(
    DataflowPlanNodeVisitorWithDefaultHandler[DataflowPlanNode],
    DataflowPlanOptimizer,
):
    """Pushes safe joins/filters and pre-aggregation below `JoinOverTimeRangeNode` for cumulative metrics.

    On unoptimized plans, `DataflowPlanBuilder` places `JoinOverTimeRangeNode` directly above the raw source node,
    which multiplies raw fact rows by the cumulative window width before entity joins, `WHERE` filters, and
    aggregation. For decomposable aggregations (`SUM`, `MIN`, `MAX`, which also include parsed `COUNT`),
    this pass transforms:

        AggregateSimpleMetricInputsNode
          <- SelectorNode
          <- [ConstrainTimeRangeNode]
          <- [WhereFilterNode]
          <- [JoinToCustomGranularityNode]
          <- [JoinOnEntitiesNode]
          <- JoinOverTimeRangeNode
          <- SourceSubgraph

    into:

        AggregateSimpleMetricInputsNode (original null_fill_value_mapping)
          <- SelectorNode (original outer specs)
          <- [ConstrainTimeRangeNode]
          <- [WhereFilterNode (time / SCD / custom-grain filters)]
          <- [SelectorNode]
          <- [JoinToCustomGranularityNode]
          <- [JoinOnEntitiesNode (joins that depend on the time)]
          <- JoinOverTimeRangeNode
          <- [AggregateSimpleMetricInputsNode (empty null_fill_value_mapping)]
          <- [SelectorNode (pre-agg grain specs)]
          <- [WhereFilterNode (non-time, non-SCD filters)]
          <- [SelectorNode]
          <- [JoinOnEntitiesNode (non-SCD dimension joins)]
          <- SourceSubgraph

    Whenever a branch does not satisfy all exactness invariants (non-decomposable measures, opaque raw SQL filters,
    unsafe join types, SCD / time-constraint `metric_time` mismatch, `SemiAdditiveJoinNode`, pre-aggregation
    `JoinToTimeSpineNode`, `distinct=True`, etc.), the branch is left untouched.
    """

    def __init__(
        self,
        semantic_manifest_lookup: SemanticManifestLookup,
        node_data_set_resolver: DataflowNodeToSqlSubqueryVisitor,
        column_association_resolver: ColumnAssociationResolver,
    ) -> None:
        """Initializer."""
        self._manifest_object_lookup = semantic_manifest_lookup.manifest_object_lookup
        self._metric_lookup = semantic_manifest_lookup.metric_lookup
        self._semantic_model_lookup = semantic_manifest_lookup.semantic_model_lookup
        self._node_data_set_resolver = node_data_set_resolver
        self._column_association_resolver = column_association_resolver
        self._classifier = _ChainStepClassifier()
        self._source_validator = _SourceSubgraphValidator()
        self._node_to_optimized: Dict[DataflowPlanNode, DataflowPlanNode] = {}
        self._working_resolver: DataflowNodeToSqlSubqueryVisitor = node_data_set_resolver

    @override
    def _default_handler(self, node: DataflowPlanNode) -> DataflowPlanNode:
        memoized = self._node_to_optimized.get(node)
        if memoized is not None:
            return memoized

        optimized_parents = tuple(parent.accept(self) for parent in node.parent_nodes)
        if optimized_parents == tuple(node.parent_nodes):
            result = node
        else:
            result = node.with_new_parents(optimized_parents)

        self._node_to_optimized[node] = result
        return result

    @override
    def visit_aggregate_simple_metric_inputs_node(self, node: AggregateSimpleMetricInputsNode) -> DataflowPlanNode:
        memoized = self._node_to_optimized.get(node)
        if memoized is not None:
            return memoized

        optimized_parent = node.parent_node.accept(self)
        candidate = node if optimized_parent is node.parent_node else node.with_new_parents((optimized_parent,))

        transformed = self._try_optimize_cumulative_branch(candidate)
        result = transformed if transformed is not None else candidate
        self._node_to_optimized[node] = result
        return result

    @override
    def visit_join_over_time_range_node(self, node: JoinOverTimeRangeNode) -> DataflowPlanNode:
        memoized = self._node_to_optimized.get(node)
        if memoized is not None:
            return memoized
        result = self._add_source_times(node, node.parent_node.accept(self))
        self._node_to_optimized[node] = result
        return result

    @staticmethod
    def _add_source_times(node: JoinOverTimeRangeNode, new_parent: DataflowPlanNode) -> JoinOverTimeRangeNode:
        """Match the time range to the distinct days of `new_parent` instead of to every row.

        Times finer than a day can be as numerous as the rows, so those are left as they are.
        """
        time_spec = min(node.queried_agg_time_dimension_specs, key=lambda spec: spec.base_granularity_sort_key)
        if time_spec.base_granularity is None or time_spec.base_granularity.to_int() < TimeGranularity.DAY.to_int():
            return node if new_parent is node.parent_node else node.with_new_parents((new_parent,))
        source_times_node = SelectorNode.create(
            parent_node=new_parent,
            include_specs=InstanceSpecSet.create_from_specs((time_spec,)),
            distinct=True,
        )
        return node.with_new_parents((new_parent, source_times_node))

    @override
    def visit_window_reaggregation_node(self, node: WindowReaggregationNode) -> DataflowPlanNode:
        memoized = self._node_to_optimized.get(node)
        if memoized is not None:
            return memoized
        result = node.with_new_parents((node.parent_node.accept(self),))
        cumulative_type_params = self._metric_lookup.get_metric(
            node.metric_spec.reference
        ).type_params.cumulative_type_params
        if cumulative_type_params is not None and cumulative_type_params.period_agg in (None, PeriodAggregation.FIRST):
            result = join_first_time_per_period_only(result, self._column_association_resolver) or result
        self._node_to_optimized[node] = result
        return result

    @override
    def visit_semi_additive_join_node(self, node: SemiAdditiveJoinNode) -> DataflowPlanNode:
        memoized = self._node_to_optimized.get(node)
        if memoized is not None:
            return memoized

        optimized_node = self._default_handler(node)
        if (
            node.agg_by_function is not AggregationType.MAX
            or node.entity_references
            or node.queried_time_dimension_specs
        ):
            return optimized_node

        result = self._join_last_time_only(optimized_node.parent_nodes[0], node.time_dimension_spec) or optimized_node
        self._node_to_optimized[node] = result
        return result

    def _join_last_time_only(
        self,
        node: DataflowPlanNode,
        time_spec: TimeDimensionSpec,
        time_filter_specs: Tuple[WhereFilterSpec, ...] = (),
    ) -> Optional[DataflowPlanNode]:
        """Return `node` with only the rows at the latest `time_spec`, by choosing that time before the range join.

        An all-time total on one day includes every row of the days before it, so if any day in the calendar has rows,
        the last one does too. That day can be found in the calendar alone. `None` is returned when this isn't certain:
        for a window, for a filter that also depends on the rows, or for a join that could remove the rows of some days.
        """
        step = node.accept(self._classifier)
        range_node = step.join_over_time_range_node
        if range_node is not None:
            range_specs = range_node.queried_agg_time_dimension_specs
            if (
                range_node.window is not None
                or range_node.grain_to_date is not None
                or time_spec not in range_specs
                or time_spec.base_granularity_sort_key > min(spec.base_granularity_sort_key for spec in range_specs)
                or any(
                    spec not in range_specs for item in time_filter_specs for spec in item.instance_spec_set.all_specs
                )
            ):
                return None
            return JoinOverTimeRangeNode.create(
                parent_node=range_node.parent_node,
                queried_agg_time_dimension_specs=range_specs,
                time_range_constraint=range_node.time_range_constraint,
                last_time_only=True,
                time_spine_filter_specs=time_filter_specs,
            )
        if step.where_filter_node is not None:
            for filter_spec in step.where_filter_node.filter_specs:
                tracked_columns = {
                    self._column_association_resolver.resolve_spec(spec).column_name.lower()
                    for spec in filter_spec.instance_spec_set.all_specs
                }
                used_columns = extract_unqualified_column_names(filter_spec.where_sql)
                if used_columns is None or not used_columns <= tracked_columns:
                    return None
            return self._join_last_time_only(
                step.where_filter_node.parent_node,
                time_spec,
                (*step.where_filter_node.filter_specs, *time_filter_specs),
            )
        if step.kind in (_ChainStepKind.UNSUPPORTED, _ChainStepKind.CONSTRAIN_TIME_RANGE) or (
            step.join_on_entities_node is not None
            and any(
                target.join_type is not SqlJoinType.LEFT_OUTER for target in step.join_on_entities_node.join_targets
            )
        ):
            return None
        new_parent = self._join_last_time_only(node.parent_nodes[0], time_spec, time_filter_specs)
        return node.with_new_parents((new_parent, *node.parent_nodes[1:])) if new_parent is not None else None

    def _extract_chain(self, agg_node: AggregateSimpleMetricInputsNode) -> Optional[_ExtractedCumulativeChain]:
        """Walk upstream from `agg_node` to extract a supported linear chain ending at `JoinOverTimeRangeNode`."""
        first_step = agg_node.parent_node.accept(self._classifier)
        if first_step.kind is not _ChainStepKind.SELECTOR or first_step.selector_node is None:
            return None

        outer_selector = first_step.selector_node
        if outer_selector.distinct:
            return None
        # `InstanceSpecSet.dedupe()` drops metadata specs; bail out conservatively if present.
        if len(outer_selector.include_specs.metadata_specs) > 0:
            return None

        custom_gran_nodes_rev: List[JoinToCustomGranularityNode] = []
        where_filter_nodes_rev: List[WhereFilterNode] = []
        constrain_time_range_nodes_rev: List[ConstrainTimeRangeNode] = []
        join_on_entities_node: Optional[JoinOnEntitiesNode] = None
        join_over_time_range_node: Optional[JoinOverTimeRangeNode] = None

        current: DataflowPlanNode = outer_selector.parent_node
        while True:
            step = current.accept(self._classifier)
            if step.kind is _ChainStepKind.SELECTOR and step.selector_node is not None:
                if step.selector_node.distinct:
                    return None
                current = step.selector_node.parent_node
            elif step.kind is _ChainStepKind.CONSTRAIN_TIME_RANGE and step.constrain_time_range_node is not None:
                constrain_time_range_nodes_rev.append(step.constrain_time_range_node)
                current = step.constrain_time_range_node.parent_node
            elif step.kind is _ChainStepKind.WHERE_FILTER and step.where_filter_node is not None:
                where_filter_nodes_rev.append(step.where_filter_node)
                current = step.where_filter_node.parent_node
            elif (
                step.kind is _ChainStepKind.JOIN_TO_CUSTOM_GRANULARITY
                and step.join_to_custom_granularity_node is not None
            ):
                custom_gran_nodes_rev.append(step.join_to_custom_granularity_node)
                current = step.join_to_custom_granularity_node.parent_node
            elif step.kind is _ChainStepKind.JOIN_ON_ENTITIES and step.join_on_entities_node is not None:
                # Avoid flattening multiple chained `JoinOnEntitiesNode`s where a later join may depend on an earlier one.
                if join_on_entities_node is not None:
                    return None
                join_on_entities_node = step.join_on_entities_node
                current = step.join_on_entities_node.left_node
            elif step.kind is _ChainStepKind.JOIN_OVER_TIME_RANGE and step.join_over_time_range_node is not None:
                # Every row joins at most one time, so there is nothing to save by aggregating first.
                if step.join_over_time_range_node.last_time_only:
                    return None
                join_over_time_range_node = step.join_over_time_range_node
                break
            else:
                return None

        return _ExtractedCumulativeChain(
            outer_selector=outer_selector,
            join_over_time_range_node=join_over_time_range_node,
            join_on_entities_node=join_on_entities_node,
            custom_gran_nodes=tuple(reversed(custom_gran_nodes_rev)),
            where_filter_nodes=tuple(reversed(where_filter_nodes_rev)),
            constrain_time_range_nodes=tuple(reversed(constrain_time_range_nodes_rev)),
        )

    def _is_join_target_pushable(self, join_target: JoinDescription) -> bool:
        """Returns True iff `join_target` can safely execute before `JoinOverTimeRangeNode`.

        Only the condition of the join matters. What is joined, e.g. a metric in a filter, is the same for every time.
        """
        return join_target.validity_window is None and len(join_target.join_on_partition_time_dimensions) == 0

    def _local_unique_entity_references(
        self,
        source_semantic_model_ref: SemanticModelReference,
    ) -> FrozenSet[EntityReference]:
        """Returns all PRIMARY, UNIQUE, and `primary_entity` references on `source_semantic_model_ref`."""
        semantic_model = self._semantic_model_lookup.get_by_reference(source_semantic_model_ref)
        if semantic_model is None:
            return frozenset()
        refs: Set[EntityReference] = {
            entity.reference
            for entity in semantic_model.entities
            if entity.type in (EntityType.PRIMARY, EntityType.UNIQUE)
        }
        if semantic_model.primary_entity is not None:
            refs.add(EntityReference(element_name=semantic_model.primary_entity))
        return frozenset(refs)

    def _has_primary_or_unique_local_entity(
        self,
        entity_specs: Sequence[EntitySpec],
        local_unique_entity_refs: FrozenSet[EntityReference],
    ) -> bool:
        """Returns True if any local entity in `entity_specs` is PRIMARY or UNIQUE on the source semantic model."""
        return any(
            len(entity_spec.entity_links) == 0 and entity_spec.reference in local_unique_entity_refs
            for entity_spec in entity_specs
        )

    def _has_unprefixed_where_alias_collision(self, specs: InstanceSpecSet) -> bool:
        """Returns True if removing dunder prefixes for `visit_where_constraint_node` causes duplicate aliases."""
        modified_resolver = self._column_association_resolver.with_options(
            dunder_prefix_simple_metric_inputs=False,
        )
        seen_aliases: Set[str] = set()
        for spec in specs.all_specs:
            alias = modified_resolver.resolve_spec(spec).column_name.lower()
            if alias in seen_aliases:
                return True
            seen_aliases.add(alias)
        return False

    @staticmethod
    def _is_tracked_filter_pushable(
        filter_spec: WhereFilterSpec,
        agg_time_keys: FrozenSet[Tuple[str, Tuple[EntityReference, ...]]],
        pre_range_available_spec_set: FrozenSet[InstanceSpec],
    ) -> bool:
        """Returns True iff a fully tracked `filter_spec` can safely execute before `JoinOverTimeRangeNode`."""
        for time_spec in filter_spec.linkable_spec_set.time_dimension_specs:
            if time_spec.has_custom_grain:
                return False
            if (time_spec.element_name, time_spec.entity_links) in agg_time_keys:
                return False
        for spec in filter_spec.instance_spec_set.all_specs:
            if spec not in pre_range_available_spec_set:
                return False
        return True

    def _try_optimize_cumulative_branch(
        self,
        agg_node: AggregateSimpleMetricInputsNode,
    ) -> Optional[AggregateSimpleMetricInputsNode]:
        """Attempts to transform a cumulative aggregation branch; returns None if ineligible."""
        chain = self._extract_chain(agg_node)
        if chain is None:
            return None

        source_validation = chain.join_over_time_range_node.parent_node.accept(self._source_validator)
        if not source_validation.is_valid or len(source_validation.source_semantic_models) != 1:
            return None
        source_semantic_model_ref = next(iter(source_validation.source_semantic_models))

        simple_metric_input_specs = chain.outer_selector.include_specs.simple_metric_input_specs
        if len(simple_metric_input_specs) == 0:
            return None

        agg_time_element_names: Set[str] = {METRIC_TIME_ELEMENT_NAME}
        measure_col_names: Set[str] = set()
        # Joins and filters can move below the range join for any aggregation, e.g. for a median.
        is_decomposable = True
        for smi_spec in simple_metric_input_specs:
            simple_metric_input = self._manifest_object_lookup.simple_metric_name_to_input.get(smi_spec.element_name)
            if simple_metric_input is None:
                return None
            is_decomposable = is_decomposable and simple_metric_input.agg in _DECOMPOSABLE_AGGREGATION_TYPES
            agg_time_element_names.add(simple_metric_input.agg_time_dimension_name)
            measure_col_names.add(smi_spec.element_name.lower())
            measure_col_names.add(self._column_association_resolver.resolve_spec(smi_spec).column_name.lower())

        local_unique_entity_refs = self._local_unique_entity_references(source_semantic_model_ref)
        replaced_agg_time_specs: FrozenSet[TimeDimensionSpec] = frozenset(
            chain.join_over_time_range_node.queried_agg_time_dimension_specs
        )
        replaced_agg_time_col_to_spec: Dict[str, TimeDimensionSpec] = {
            self._column_association_resolver.resolve_spec(spec).column_name.lower(): spec
            for spec in chain.join_over_time_range_node.queried_agg_time_dimension_specs
        }
        replaced_agg_time_col_names: FrozenSet[str] = frozenset(replaced_agg_time_col_to_spec.keys())

        agg_time_keys: Set[Tuple[str, Tuple[EntityReference, ...]]] = {
            (spec.element_name, spec.entity_links) for spec in replaced_agg_time_specs
        }
        local_entity_link_tuples: List[Tuple[EntityReference, ...]] = [()]
        for entity_ref in local_unique_entity_refs:
            local_entity_link_tuples.append((entity_ref,))
        for elem_name in agg_time_element_names:
            for entity_links in local_entity_link_tuples:
                agg_time_keys.add((elem_name, entity_links))
        frozen_agg_time_keys = frozenset(agg_time_keys)

        # Validate & partition JoinOnEntitiesNode targets, preserving relative output column order.
        pushed_join_targets: List[JoinDescription] = []
        post_join_targets: List[JoinDescription] = []
        if chain.join_on_entities_node is not None:
            # Reject branches containing FULL_OUTER / RIGHT_OUTER / CROSS joins whose row semantics
            # cannot be safely reordered around an INNER time-range join or pre-aggregation.
            if any(
                target.join_type not in _SAFE_PUSHABLE_JOIN_TYPES for target in chain.join_on_entities_node.join_targets
            ):
                return None

            indexed_classifications: List[Tuple[int, JoinDescription, bool]] = [
                (idx, target, self._is_join_target_pushable(target))
                for idx, target in enumerate(chain.join_on_entities_node.join_targets)
            ]
            first_post_idx: Optional[int] = next(
                (idx for idx, _, is_pushable in indexed_classifications if not is_pushable),
                None,
            )

            outer_spec_set: FrozenSet[InstanceSpec] = frozenset(chain.outer_selector.include_specs.all_specs)
            source_spec_set: Optional[FrozenSet[InstanceSpec]] = None
            if first_post_idx is not None:
                source_dataset = self._working_resolver.get_output_data_set(chain.join_over_time_range_node.parent_node)
                source_spec_set = frozenset(source_dataset.instance_set.spec_set.all_specs)

            for idx, target, is_pushable in indexed_classifications:
                if not is_pushable:
                    post_join_targets.append(target)
                elif first_post_idx is not None and idx > first_post_idx:
                    # Moving a join target before an earlier post-range target would change the
                    # generated column order if any of its specs appear in `outer_selector`.
                    target_dataset = self._working_resolver.get_output_data_set(target.join_node)
                    # Determine output specs contributed by this join target (entity-linked with `join_on_entity`).
                    contributed_to_outer = False
                    assert target.join_on_entity is not None
                    for spec in target_dataset.instance_set.spec_set.linkable_specs:
                        # Mirror `FilterLinkableInstancesWithLeadingLink` in `visit_join_on_entities_node`:
                        # specs already starting with `join_on_entity` (or the join entity itself) are excluded.
                        if (len(spec.entity_links) > 0 and spec.entity_links[0] == target.join_on_entity) or (
                            len(spec.entity_links) == 0 and spec.reference == target.join_on_entity
                        ):
                            continue
                        linked_spec = spec.with_entity_prefix(target.join_on_entity)
                        output_specs = {
                            linked_spec,
                            *(
                                asked_name.output_spec
                                for asked_name in target.asked_names
                                if asked_name.input_spec == linked_spec
                            ),
                        }
                        if not output_specs.isdisjoint(
                            outer_spec_set if source_spec_set is None else outer_spec_set - source_spec_set
                        ):
                            contributed_to_outer = True
                            break
                    if contributed_to_outer:
                        post_join_targets.append(target)
                    else:
                        pushed_join_targets.append(target)
                else:
                    pushed_join_targets.append(target)

        # Capture the exact `metric_time` specs resolved by the ORIGINAL plan for SCD joins and time constraints,
        # so pre-aggregation never drops or switches them to a coarser grain.
        required_preserved_time_specs: List[TimeDimensionSpec] = []
        orig_scd_metric_time_spec: Optional[TimeDimensionSpec] = None
        has_post_scd_join = any(target.validity_window is not None for target in post_join_targets)
        if has_post_scd_join:
            assert chain.join_on_entities_node is not None
            orig_scd_left_dataset = self._working_resolver.get_output_data_set(chain.join_on_entities_node.left_node)
            orig_scd_metric_time_spec = _select_scd_metric_time_spec(orig_scd_left_dataset)
            if orig_scd_metric_time_spec is None:
                return None
            required_preserved_time_specs.append(orig_scd_metric_time_spec)

        orig_ctr_metric_time_specs: List[TimeDimensionSpec] = []
        for ctr_node in chain.constrain_time_range_nodes:
            orig_ctr_dataset = self._working_resolver.get_output_data_set(ctr_node.parent_node)
            orig_ctr_spec = orig_ctr_dataset.metric_time_instance_for_time_constraint.spec
            orig_ctr_metric_time_specs.append(orig_ctr_spec)
            required_preserved_time_specs.append(orig_ctr_spec)

        # Build the pre-range base (source + pushed joins) and inspect its exact available specs.
        pre_range_base: DataflowPlanNode = chain.join_over_time_range_node.parent_node
        if pushed_join_targets:
            pre_range_base = JoinOnEntitiesNode.create(
                left_node=pre_range_base,
                join_targets=tuple(pushed_join_targets),
            )

        pre_range_dataset = self._working_resolver.get_output_data_set(pre_range_base)
        pre_range_available_specs = pre_range_dataset.instance_set.spec_set
        pre_range_available_spec_set: FrozenSet[InstanceSpec] = frozenset(pre_range_available_specs.all_specs)

        if any(spec not in pre_range_available_spec_set for spec in required_preserved_time_specs):
            return None

        # Partition each WhereFilterNode's filter_specs using sqlglot AST dependency verification.
        pushed_filter_groups: List[_FilterGroup] = []
        post_filter_groups: List[_FilterGroup] = []
        extra_post_agg_time_specs: List[TimeDimensionSpec] = []

        for where_node in chain.where_filter_nodes:
            pushed_specs: List[WhereFilterSpec] = []
            post_specs: List[WhereFilterSpec] = []
            for filter_spec in where_node.filter_specs:
                sql_cols = extract_unqualified_column_names(filter_spec.where_sql)
                if sql_cols is None:
                    return None

                tracked_cols = frozenset(
                    self._column_association_resolver.resolve_spec(spec).column_name.lower()
                    for spec in filter_spec.linkable_specs
                )
                untracked_cols = sql_cols - tracked_cols

                # Any reference to a simple-metric input column (unprefixed or dunder-prefixed)
                # must run row-by-row before aggregation; bail out rather than altering filter semantics.
                if sql_cols & measure_col_names:
                    return None

                if len(untracked_cols) == 0 and len(filter_spec.linkable_specs) > 0:
                    if self._is_tracked_filter_pushable(
                        filter_spec=filter_spec,
                        agg_time_keys=frozen_agg_time_keys,
                        pre_range_available_spec_set=pre_range_available_spec_set,
                    ):
                        pushed_specs.append(filter_spec)
                    else:
                        post_specs.append(filter_spec)
                elif len(untracked_cols) > 0 and untracked_cols <= replaced_agg_time_col_names:
                    # Untracked columns are provably a subset of `JoinOverTimeRangeNode`'s replaced
                    # agg-time columns (e.g. raw `revenue_instance__ds__day` or mixed Jinja + raw
                    # `metric_time__day`). Never push below the range join; keep post-range and
                    # guarantee those replaced specs remain selected for the post-range WHERE.
                    post_specs.append(filter_spec)
                    for col_name in untracked_cols:
                        extra_post_agg_time_specs.append(replaced_agg_time_col_to_spec[col_name])
                else:
                    # Opaque raw SQL filter referencing untracked non-agg-time columns or unknown expressions.
                    return None

            if pushed_specs:
                pushed_filter_groups.append(
                    _FilterGroup(filter_specs=tuple(pushed_specs), always_apply=where_node.always_apply)
                )
            if post_specs:
                post_filter_groups.append(
                    _FilterGroup(filter_specs=tuple(post_specs), always_apply=where_node.always_apply)
                )

        # Compute exact `pre_agg_specs` using membership in `replaced_agg_time_specs` and `pre_range_available_spec_set`.
        pre_agg_spec_list: List[InstanceSpec] = []
        pre_agg_spec_list.extend(simple_metric_input_specs)
        pre_agg_spec_list.extend(chain.join_over_time_range_node.queried_agg_time_dimension_specs)
        pre_agg_spec_list.extend(required_preserved_time_specs)

        # Keep outer linkable specs that originate pre-range (excluding specs replaced by JoinOverTimeRangeNode).
        for spec in chain.outer_selector.include_specs.linkable_specs:
            if spec not in replaced_agg_time_specs and spec in pre_range_available_spec_set:
                pre_agg_spec_list.append(spec)

        # Keep left-side entity / partition specs required by any post-range joins.
        for join_target in post_join_targets:
            if join_target.join_on_entity is not None:
                matched_entity_specs = [
                    entity_spec
                    for entity_spec in pre_range_available_specs.entity_specs
                    if len(entity_spec.entity_links) == 0 and entity_spec.reference == join_target.join_on_entity
                ]
                if not matched_entity_specs:
                    return None
                pre_agg_spec_list.extend(matched_entity_specs)
            for dim_join in join_target.join_on_partition_dimensions:
                if dim_join.start_node_dimension_spec in pre_range_available_spec_set:
                    pre_agg_spec_list.append(dim_join.start_node_dimension_spec)
            for td_join in join_target.join_on_partition_time_dimensions:
                if (
                    td_join.start_node_time_dimension_spec not in replaced_agg_time_specs
                    and td_join.start_node_time_dimension_spec in pre_range_available_spec_set
                ):
                    pre_agg_spec_list.append(td_join.start_node_time_dimension_spec)

        # Keep `with_base_grain()` for any post-range JoinToCustomGranularityNode whose base grain is pre-range.
        for custom_gran_node in chain.custom_gran_nodes:
            base_grain_spec = custom_gran_node.time_dimension_spec.with_base_grain()
            if base_grain_spec not in replaced_agg_time_specs and base_grain_spec in pre_range_available_spec_set:
                pre_agg_spec_list.append(base_grain_spec)

        # Keep pre-range specs referenced by any post-range filters.
        for post_group in post_filter_groups:
            for filter_spec in post_group.filter_specs:
                for filter_item_spec in filter_spec.instance_spec_set.all_specs:
                    if (
                        filter_item_spec not in replaced_agg_time_specs
                        and filter_item_spec in pre_range_available_spec_set
                    ):
                        pre_agg_spec_list.append(filter_item_spec)

        pre_agg_specs = InstanceSpecSet.create_from_specs(pre_agg_spec_list).dedupe()
        # Verify every spec in `pre_agg_specs` is available pre-range.
        if any(spec not in pre_range_available_spec_set for spec in pre_agg_specs.all_specs):
            return None

        should_pre_aggregate = is_decomposable and not self._has_primary_or_unique_local_entity(
            entity_specs=pre_agg_specs.entity_specs,
            local_unique_entity_refs=local_unique_entity_refs,
        )

        # Short-circuit if neither joins/filters were pushed nor pre-aggregation is beneficial.
        if not (pushed_join_targets or pushed_filter_groups or should_pre_aggregate):
            return None

        # Rebuild pre-range subgraph.
        base_node = pre_range_base
        if pushed_filter_groups:
            pre_filter_spec_list: List[InstanceSpec] = list(pre_agg_specs.all_specs)
            for pushed_group in pushed_filter_groups:
                for filter_spec in pushed_group.filter_specs:
                    pre_filter_spec_list.extend(filter_spec.instance_spec_set.all_specs)
            pre_filter_specs = InstanceSpecSet.create_from_specs(pre_filter_spec_list).dedupe()
            if self._has_unprefixed_where_alias_collision(pre_filter_specs):
                return None
            base_node = SelectorNode.create(parent_node=base_node, include_specs=pre_filter_specs)
            for pushed_group in pushed_filter_groups:
                base_node = WhereFilterNode.create(
                    parent_node=base_node,
                    filter_specs=pushed_group.filter_specs,
                    always_apply=pushed_group.always_apply,
                )

        if should_pre_aggregate:
            base_node = SelectorNode.create(parent_node=base_node, include_specs=pre_agg_specs)
            base_node = AggregateSimpleMetricInputsNode.create(
                parent_node=base_node,
                null_fill_value_mapping=NullFillValueMapping.empty_instance(),
            )

        # Rebuild JoinOverTimeRangeNode and verify preserved SCD `metric_time` spec matches the original plan.
        range_node = chain.join_over_time_range_node
        time_specs = range_node.queried_agg_time_dimension_specs
        # A week can be in two months, and then a group has two rows for that week. A day is always in one of each.
        has_one_row_per_time = len(time_specs) == 1 or any(
            spec.base_granularity_sort_key <= TimeGranularity.DAY.to_int() for spec in time_specs
        )
        # Every earlier row counts in an all-time total, so those are added up once instead of again for each time. Without
        # groups there is only one row per time, so that isn't worth another step.
        accumulate_first = (
            range_node.window is None
            and range_node.grain_to_date is None
            and has_one_row_per_time
            and any(spec not in replaced_agg_time_specs for spec in pre_agg_specs.linkable_specs)
        )
        post_node: DataflowPlanNode = (
            JoinOverTimeRangeNode.create(
                parent_node=base_node,
                queried_agg_time_dimension_specs=range_node.queried_agg_time_dimension_specs,
                window=range_node.window,
                grain_to_date=range_node.grain_to_date,
                time_range_constraint=range_node.time_range_constraint,
                time_spine_filter_specs=range_node.time_spine_filter_specs,
                accumulate_first=accumulate_first,
            )
            if should_pre_aggregate
            else self._add_source_times(chain.join_over_time_range_node, base_node)
        )
        if has_post_scd_join:
            rebuilt_scd_left_dataset = self._working_resolver.get_output_data_set(post_node)
            if _select_scd_metric_time_spec(rebuilt_scd_left_dataset) != orig_scd_metric_time_spec:
                return None

        if post_join_targets:
            post_node = JoinOnEntitiesNode.create(left_node=post_node, join_targets=tuple(post_join_targets))
        for custom_gran_node in chain.custom_gran_nodes:
            post_node = custom_gran_node.with_new_parents((post_node,))

        if post_filter_groups or chain.constrain_time_range_nodes:
            post_constraint_spec_list: List[InstanceSpec] = list(chain.outer_selector.include_specs.all_specs)
            post_constraint_spec_list.extend(extra_post_agg_time_specs)
            post_constraint_spec_list.extend(orig_ctr_metric_time_specs)
            for post_group in post_filter_groups:
                for filter_spec in post_group.filter_specs:
                    post_constraint_spec_list.extend(filter_spec.instance_spec_set.all_specs)
            post_pre_constraint_specs = InstanceSpecSet.create_from_specs(post_constraint_spec_list).dedupe()
            if post_filter_groups and self._has_unprefixed_where_alias_collision(post_pre_constraint_specs):
                return None
            post_node = SelectorNode.create(parent_node=post_node, include_specs=post_pre_constraint_specs)

        for post_group in post_filter_groups:
            post_node = WhereFilterNode.create(
                parent_node=post_node,
                filter_specs=post_group.filter_specs,
                always_apply=post_group.always_apply,
            )
        for ctr_node, orig_ctr_spec in zip(chain.constrain_time_range_nodes, orig_ctr_metric_time_specs):
            rebuilt_ctr_dataset = self._working_resolver.get_output_data_set(post_node)
            if rebuilt_ctr_dataset.metric_time_instance_for_time_constraint.spec != orig_ctr_spec:
                return None
            post_node = ctr_node.with_new_parents((post_node,))

        post_node = SelectorNode.create(parent_node=post_node, include_specs=chain.outer_selector.include_specs)
        return agg_node.with_new_parents((post_node,))

    @override
    def optimize(self, dataflow_plan: DataflowPlan) -> DataflowPlan:
        self._node_to_optimized = {}
        # Use a copied resolver so speculative dataset inspections never pollute the shared LRU cache.
        self._working_resolver = self._node_data_set_resolver.copy()
        optimized_sink = dataflow_plan.sink_node.accept(self)

        logger.debug(
            LazyFormat(
                "Optimized dataflow plan with CumulativePreAggregationOptimizer",
                original_plan=lambda: dataflow_plan.sink_node.structure_text(),
                optimized_plan=lambda: optimized_sink.structure_text(),
            )
        )

        return DataflowPlan(
            plan_id=DagId.from_id_prefix(StaticIdPrefix.OPTIMIZED_DATAFLOW_PLAN_PREFIX),
            sink_nodes=[optimized_sink],
        )
