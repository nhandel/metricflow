from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from ehat_semantics.dag.ehat_dag import DagId
from ehat_semantics.dag.id_prefix import StaticIdPrefix
from ehat_semantics.specs.column_assoc import ColumnAssociationResolver
from ehat_semantics.specs.instance_spec import InstanceSpec, LinkableInstanceSpec
from ehat_semantics.specs.simple_metric_input_spec import SimpleMetricInputSpec
from ehat_semantics.specs.spec_set import InstanceSpecSet
from ehat_semantics.specs.where_filter.where_filter_spec import WhereFilterSpec
from ehat_semantics.sql.sql_bind_parameters import SqlBindParameterValue
from ehat_semantics.toolkit.ehat_logging.lazy_formattable import LazyFormat
from typing_extensions import override

from ehat.dataflow.dataflow_plan import DataflowPlan, DataflowPlanNode
from ehat.dataflow.dataflow_plan_visitor import DataflowPlanNodeVisitorWithDefaultHandler
from ehat.dataflow.nodes.add_generated_uuid import AddGeneratedUuidColumnNode
from ehat.dataflow.nodes.aggregate_simple_metric_inputs import AggregateSimpleMetricInputsNode
from ehat.dataflow.nodes.combine_aggregated_outputs import CombineAggregatedOutputsNode
from ehat.dataflow.nodes.compute_conditional_simple_metrics import (
    ComputeConditionalSimpleMetricsNode,
    ConditionalSimpleMetricSpec,
)
from ehat.dataflow.nodes.compute_metrics import ComputeMetricsNode
from ehat.dataflow.nodes.filter_elements import SelectorNode
from ehat.dataflow.nodes.join_to_base import JoinOnEntitiesNode
from ehat.dataflow.nodes.offset_base_grain_by_custom_grain import OffsetBaseGrainByCustomGrainNode
from ehat.dataflow.nodes.offset_custom_granularity import OffsetCustomGranularityNode
from ehat.dataflow.nodes.order_by_limit import OrderByLimitNode
from ehat.dataflow.nodes.read_sql_source import ReadSqlSourceNode
from ehat.dataflow.nodes.where_filter import WhereFilterNode
from ehat.dataflow.optimizer.dataflow_plan_optimizer import DataflowPlanOptimizer
from ehat.plan_conversion.sql_expression_safety import extract_safe_sql_columns, source_expressions_are_safe
from ehat.plan_conversion.to_sql_plan.dataflow_to_subquery import DataflowNodeToSqlSubqueryVisitor
from ehat_semantic_interfaces.type_enums import AggregationType, MetricType

logger = logging.getLogger(__name__)

# Supported simple-metric aggregation types for single-pass conditional aggregation (`AGG(CASE WHEN ... THEN x END)`).
# Note: `COUNT` and `SUM_BOOLEAN` are already transformed to `SUM` during semantic manifest parsing.
# `_find_branches_to_merge` has extra rules for `COUNT_DISTINCT` and `PERCENTILE`.
_SUPPORTED_CONDITIONAL_AGG_TYPES: FrozenSet[AggregationType] = frozenset(
    (
        AggregationType.SUM,
        AggregationType.MIN,
        AggregationType.MAX,
        AggregationType.AVERAGE,
        AggregationType.COUNT_DISTINCT,
        AggregationType.PERCENTILE,
    )
)


def _bind_param_typed_key(value: SqlBindParameterValue) -> Tuple[object, ...]:
    """Return a type-preserving key for `SqlBindParameterValue` distinguishing `bool` from `int` (`True` vs `1`)."""
    return (
        value.str_value,
        (type(value.int_value), value.int_value) if value.int_value is not None else None,
        value.float_value,
        value.datetime_value,
        value.date_value,
        (type(value.bool_value), value.bool_value) if value.bool_value is not None else None,
    )


def _filter_spec_dedup_key(filter_spec: WhereFilterSpec) -> Tuple[str, Tuple[Tuple[str, Tuple[object, ...]], ...]]:
    """Order-independent, type-safe deduplication key for a `WhereFilterSpec`."""
    sorted_items = sorted(filter_spec.bind_parameters.param_items, key=lambda item: item.key)
    return (
        filter_spec.where_sql,
        tuple((item.key, _bind_param_typed_key(item.value)) for item in sorted_items),
    )


def _count_unique_nodes(root: DataflowPlanNode) -> int:
    """Count unique nodes reachable from `root` in O(V + E) time (safe on diamond DAGs)."""
    seen: Set[DataflowPlanNode] = set()
    stack: List[DataflowPlanNode] = [root]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        stack.extend(current.parent_nodes)
    return len(seen)


class _AsComputeMetricsNodeVisitor(DataflowPlanNodeVisitorWithDefaultHandler[Optional[ComputeMetricsNode]]):
    @override
    def _default_handler(self, node: DataflowPlanNode) -> Optional[ComputeMetricsNode]:
        return None

    @override
    def visit_compute_metrics_node(self, node: ComputeMetricsNode) -> Optional[ComputeMetricsNode]:
        return node


class _AsAggregateNodeVisitor(DataflowPlanNodeVisitorWithDefaultHandler[Optional[AggregateSimpleMetricInputsNode]]):
    @override
    def _default_handler(self, node: DataflowPlanNode) -> Optional[AggregateSimpleMetricInputsNode]:
        return None

    @override
    def visit_aggregate_simple_metric_inputs_node(
        self, node: AggregateSimpleMetricInputsNode
    ) -> Optional[AggregateSimpleMetricInputsNode]:
        return node


class _AsSelectorNodeVisitor(DataflowPlanNodeVisitorWithDefaultHandler[Optional[SelectorNode]]):
    @override
    def _default_handler(self, node: DataflowPlanNode) -> Optional[SelectorNode]:
        return None

    @override
    def visit_selector_node(self, node: SelectorNode) -> Optional[SelectorNode]:
        return node


class _AsWhereFilterNodeVisitor(DataflowPlanNodeVisitorWithDefaultHandler[Optional[WhereFilterNode]]):
    @override
    def _default_handler(self, node: DataflowPlanNode) -> Optional[WhereFilterNode]:
        return None

    @override
    def visit_where_constraint_node(self, node: WhereFilterNode) -> Optional[WhereFilterNode]:
        return node


class _AsJoinOnEntitiesNodeVisitor(DataflowPlanNodeVisitorWithDefaultHandler[Optional[JoinOnEntitiesNode]]):
    @override
    def _default_handler(self, node: DataflowPlanNode) -> Optional[JoinOnEntitiesNode]:
        return None

    @override
    def visit_join_on_entities_node(self, node: JoinOnEntitiesNode) -> Optional[JoinOnEntitiesNode]:
        return node


class _IsDeterministicBaseNodeVisitor(DataflowPlanNodeVisitorWithDefaultHandler[bool]):
    """Checks whether a single node is deterministic and safe to share as a pre-filter base subgraph."""

    @override
    def _default_handler(self, node: DataflowPlanNode) -> bool:
        return True

    @override
    def visit_add_generated_uuid_column_node(self, node: AddGeneratedUuidColumnNode) -> bool:
        return False

    @override
    def visit_offset_base_grain_by_custom_grain_node(self, node: OffsetBaseGrainByCustomGrainNode) -> bool:
        return False

    @override
    def visit_offset_custom_granularity_node(self, node: OffsetCustomGranularityNode) -> bool:
        return False

    @override
    def visit_compute_metrics_node(self, node: ComputeMetricsNode) -> bool:
        return False

    @override
    def visit_order_by_limit_node(self, node: OrderByLimitNode) -> bool:
        # `LIMIT` without a total order can yield non-deterministic row subsets across scans.
        return False

    @override
    def visit_source_node(self, node: ReadSqlSourceNode) -> bool:
        return node.data_set.sql_node.as_select_node is not None

    @override
    def visit_where_constraint_node(self, node: WhereFilterNode) -> bool:
        return all(extract_safe_sql_columns(fs.where_sql) is not None for fs in node.filter_specs)


_AS_COMPUTE_METRICS = _AsComputeMetricsNodeVisitor()
_AS_AGGREGATE = _AsAggregateNodeVisitor()
_AS_SELECTOR = _AsSelectorNodeVisitor()
_AS_WHERE_FILTER = _AsWhereFilterNodeVisitor()
_AS_JOIN_ON_ENTITIES = _AsJoinOnEntitiesNodeVisitor()
_IS_DETERMINISTIC_BASE_NODE = _IsDeterministicBaseNodeVisitor()


@dataclass(frozen=True)
class _SimpleFilteredBranch:
    """Extracted representation of a simple-metric branch eligible for conditional aggregation merging."""

    # Original top-level branch node under `CombineAggregatedOutputsNode`.
    original_node: DataflowPlanNode
    # Shared pre-filter source subgraph (below optional `WhereFilterNode`s and non-distinct `SelectorNode`s).
    base_node: DataflowPlanNode
    # Conditional simple metric specs computed by this branch.
    conditional_metric_specs: Tuple[ConditionalSimpleMetricSpec, ...]
    # Exact linkable specs grouped by in this branch.
    group_by_specs: InstanceSpecSet
    # Exact aggregated-to elements of the `ComputeMetricsNode`.
    aggregated_to_elements: FrozenSet[LinkableInstanceSpec]
    # Pre-aggregation filters applied on this branch (empty tuple means unfiltered).
    filter_specs: Tuple[WhereFilterSpec, ...]
    # Lowercased column names referenced by all filters on this branch.
    filter_column_names: FrozenSet[str]
    # All specs required from `base_node` by this branch (measures + group-bys + filter linkables).
    required_base_specs: InstanceSpecSet


class ConditionalAggregationOptimizer(
    DataflowPlanNodeVisitorWithDefaultHandler[DataflowPlanNode],
    DataflowPlanOptimizer,
):
    """Collapses compatible differently-filtered simple-metric branches into single-pass conditional aggregation.

    When a `CombineAggregatedOutputsNode` combines two or more simple-metric branches reading from structurally
    identical deterministic pre-filter base subgraphs at the same output grain—differing only in pre-aggregation
    `WhereFilterNode`s—this pass replaces each compatible group with a single `ComputeConditionalSimpleMetricsNode`
    computing `AGG(CASE WHEN (<filter>) THEN <col> END)` in one scan and one `GROUP BY`.
    """

    def __init__(self, node_data_set_resolver: DataflowNodeToSqlSubqueryVisitor) -> None:
        """Initializer."""
        self._node_data_set_resolver = node_data_set_resolver
        self._column_association_resolver: ColumnAssociationResolver = (
            node_data_set_resolver.column_association_resolver
        )
        self._modified_resolver: ColumnAssociationResolver = self._column_association_resolver.with_options(
            dunder_prefix_simple_metric_inputs=False
        )
        self._metric_lookup = node_data_set_resolver.semantic_manifest_lookup.metric_lookup
        self._manifest_object_lookup = node_data_set_resolver.semantic_manifest_lookup.manifest_object_lookup
        self._visited: Dict[DataflowPlanNode, DataflowPlanNode] = {}
        self._base_deterministic_cache: Dict[DataflowPlanNode, bool] = {}
        self._structural_eq_cache: Dict[Tuple[DataflowPlanNode, DataflowPlanNode], bool] = {}

    def _is_deterministic_base_subgraph(self, node: DataflowPlanNode) -> bool:
        """Return True iff `node` and all of its ancestors are deterministic and safe to share across branches."""
        cached = self._base_deterministic_cache.get(node)
        if cached is not None:
            return cached
        is_det = node.accept(_IS_DETERMINISTIC_BASE_NODE) and all(
            self._is_deterministic_base_subgraph(parent) for parent in node.parent_nodes
        )
        self._base_deterministic_cache[node] = is_det
        return is_det

    def _nodes_individually_identical(self, left: DataflowPlanNode, right: DataflowPlanNode) -> bool:
        """Strict per-node functional equality including `JoinOnEntitiesNode.join_type` & `WhereFilterNode.linkable_specs`."""
        if not left.functionally_identical(right):
            return False
        left_join = left.accept(_AS_JOIN_ON_ENTITIES)
        right_join = right.accept(_AS_JOIN_ON_ENTITIES)
        if left_join is not None and right_join is not None:
            if tuple(jt.join_type for jt in left_join.join_targets) != tuple(
                jt.join_type for jt in right_join.join_targets
            ):
                return False
        left_wf = left.accept(_AS_WHERE_FILTER)
        right_wf = right.accept(_AS_WHERE_FILTER)
        if left_wf is not None and right_wf is not None:
            if tuple(fs.linkable_specs for fs in left_wf.filter_specs) != tuple(
                fs.linkable_specs for fs in right_wf.filter_specs
            ):
                return False
            if tuple(_filter_spec_dedup_key(fs) for fs in left_wf.filter_specs) != tuple(
                _filter_spec_dedup_key(fs) for fs in right_wf.filter_specs
            ):
                return False
        return True

    def _are_base_subgraphs_equivalent(self, left: DataflowPlanNode, right: DataflowPlanNode) -> bool:
        """Memoized structural equivalence between two deterministic pre-filter base subgraphs."""
        if left is right:
            return True
        pair_key = (left, right)
        cached = self._structural_eq_cache.get(pair_key)
        if cached is not None:
            return cached

        if left.__class__ is not right.__class__ or len(left.parent_nodes) != len(right.parent_nodes):
            self._structural_eq_cache[pair_key] = False
            return False
        if not self._nodes_individually_identical(left, right):
            self._structural_eq_cache[pair_key] = False
            return False
        result = all(
            self._are_base_subgraphs_equivalent(lp, rp) for lp, rp in zip(left.parent_nodes, right.parent_nodes)
        )
        self._structural_eq_cache[pair_key] = result
        return result

    def _extract_simple_filtered_branch(self, branch_node: DataflowPlanNode) -> Optional[_SimpleFilteredBranch]:
        """Extract a compatible simple-metric branch if it matches the canonical pre-aggregation chain."""
        cm_node = branch_node.accept(_AS_COMPUTE_METRICS)
        if cm_node is None:
            return None
        if len(cm_node.passthrough_metric_specs) > 0 or cm_node.output_group_by_metric_instances:
            return None
        if len(cm_node.computed_metric_specs) == 0:
            return None

        agg_node = cm_node.parent_node.accept(_AS_AGGREGATE)
        if agg_node is None:
            return None

        pre_agg_selector = agg_node.parent_node.accept(_AS_SELECTOR)
        if pre_agg_selector is None or pre_agg_selector.distinct:
            return None
        include_specs = pre_agg_selector.include_specs
        if len(include_specs.metadata_specs) > 0 or len(include_specs.metric_specs) > 0:
            return None

        smi_by_name: Dict[str, SimpleMetricInputSpec] = {
            spec.element_name: spec for spec in include_specs.simple_metric_input_specs
        }

        # Validate every computed metric is a supported simple metric with an eligible aggregation type.
        metric_items: List[Tuple[SimpleMetricInputSpec, Optional[int]]] = []
        for metric_spec in cm_node.computed_metric_specs:
            metric = self._metric_lookup.get_metric(metric_spec.reference)
            if metric.type is not MetricType.SIMPLE:
                return None
            smi_spec = smi_by_name.get(metric_spec.element_name)
            if smi_spec is None:
                return None
            simple_metric_input = self._manifest_object_lookup.simple_metric_name_to_input.get(metric_spec.element_name)
            if simple_metric_input is None or simple_metric_input.agg not in _SUPPORTED_CONDITIONAL_AGG_TYPES:
                return None
            # Verify null_fill_value agrees with `AggregateSimpleMetricInputsNode.null_fill_value_mapping`.
            mapped_fill = agg_node.null_fill_value_mapping.element_name_to_null_fill_value.get(metric_spec.element_name)
            if mapped_fill != metric.type_params.fill_nulls_with:
                return None
            metric_items.append((smi_spec, metric.type_params.fill_nulls_with))

        # Walk past optional `WhereFilterNode`s and non-distinct `SelectorNode`s to reach the pre-filter `base_node`.
        collected_filter_specs_reversed: List[Tuple[WhereFilterSpec, ...]] = []
        cursor = pre_agg_selector.parent_node
        while True:
            wf_node = cursor.accept(_AS_WHERE_FILTER)
            # The `where` of a measure stays a filter, so that it removes groups without a match.
            if wf_node is not None and not any(filter_spec.metadata_specs for filter_spec in wf_node.filter_specs):
                collected_filter_specs_reversed.append(tuple(wf_node.filter_specs))
                cursor = wf_node.parent_node
                continue
            sel_node = cursor.accept(_AS_SELECTOR)
            if sel_node is not None:
                if sel_node.distinct or len(sel_node.include_specs.metadata_specs) > 0:
                    return None
                cursor = sel_node.parent_node
                continue
            break

        base_node = cursor
        if not self._is_deterministic_base_subgraph(base_node):
            return None

        # Flatten filters in bottom-up application order (outermost last).
        # If flattening multiple stacked `WhereFilterNode`s, forbid arithmetic in outer filters to prevent
        # overflow errors on rows previously guarded by an inner filter subquery.
        stacked_filters = len(collected_filter_specs_reversed) > 1
        filter_specs: List[WhereFilterSpec] = []
        for group in reversed(collected_filter_specs_reversed):
            filter_specs.extend(group)

        base_dataset = self._node_data_set_resolver.get_output_data_set(base_node)

        # Reject any filter that references simple-metric input names (raw or dunder-prefixed) or non-declared columns,
        # or contains unsafe/volatile/commented/multiline SQL expressions.
        base_smi_names_lower: Set[str] = set()
        for smi_inst in base_dataset.instance_set.simple_metric_input_instances:
            base_smi_names_lower.add(smi_inst.spec.element_name.lower())
            base_smi_names_lower.add(smi_inst.associated_column.column_name.lower())
            base_smi_names_lower.add(self._modified_resolver.resolve_spec(smi_inst.spec).column_name.lower())

        filter_column_names: Set[str] = set()
        filter_linkable_spec_sets: List[InstanceSpecSet] = []
        for fs in filter_specs:
            ast_columns = extract_safe_sql_columns(fs.where_sql, allow_arithmetic=not stacked_filters)
            if ast_columns is None:
                return None
            declared_filter_cols = {
                self._column_association_resolver.resolve_spec(linkable_spec).column_name.lower()
                for linkable_spec in fs.linkable_specs
            }
            # Every column referenced in the filter SQL must be declared in `filter_spec.element_set` (so column
            # selection & pruning retain it) and must not refer to a simple-metric input name.
            if not ast_columns.issubset(declared_filter_cols):
                return None
            if ast_columns & base_smi_names_lower:
                return None
            filter_column_names.update(ast_columns)
            filter_column_names.update(declared_filter_cols)
            filter_linkable_spec_sets.append(fs.instance_spec_set)

        group_by_specs = InstanceSpecSet.create_from_specs(include_specs.linkable_specs)
        required_base_specs = InstanceSpecSet.merge_iterable(
            [
                InstanceSpecSet.create_from_specs(tuple(smi_spec for smi_spec, _ in metric_items)),
                group_by_specs,
                *filter_linkable_spec_sets,
            ]
        ).dedupe()

        # Verify every required spec actually exists in `base_node`'s output instance set.
        base_spec_set = base_dataset.instance_set.spec_set
        if not set(required_base_specs.all_specs).issubset(set(base_spec_set.all_specs)):
            return None

        cond_specs = tuple(
            ConditionalSimpleMetricSpec(
                metric_spec=metric_spec,
                simple_metric_input_spec=smi_spec,
                filter_specs=tuple(filter_specs),
                null_fill_value=null_fill_value,
            )
            for metric_spec, (smi_spec, null_fill_value) in zip(cm_node.computed_metric_specs, metric_items)
        )

        return _SimpleFilteredBranch(
            original_node=branch_node,
            base_node=base_node,
            conditional_metric_specs=cond_specs,
            group_by_specs=group_by_specs,
            aggregated_to_elements=frozenset(cm_node.aggregated_to_elements),
            filter_specs=tuple(filter_specs),
            filter_column_names=frozenset(filter_column_names),
            required_base_specs=required_base_specs,
        )

    def _find_branches_to_merge(self, branches: Sequence[_SimpleFilteredBranch]) -> Sequence[_SimpleFilteredBranch]:
        """Return the branches that can be calculated in one step, or nothing.

        A distinct count or a percentile is left out if its filters don't apply to all branches. For example, all riders
        can be next to electric trips, but electric riders can't be next to all trips:

        * `COUNT(DISTINCT CASE ...)` is 0 instead of NULL if a group has no matching rows.
        * A percentile would be calculated for more groups, and Redshift has a limit for approximate ones.

        Only one of those branches is merged, because Redshift can't calculate percentiles of different values in one
        SELECT.
        """
        filter_key_sets = tuple(
            frozenset(_filter_spec_dedup_key(filter_spec) for filter_spec in branch.filter_specs) for branch in branches
        )
        shared_filter_keys = frozenset.intersection(*filter_key_sets)
        other_branches = tuple(
            branch
            for branch in branches
            if not any(
                self._manifest_object_lookup.simple_metric_name_to_input[spec.simple_metric_input_spec.element_name].agg
                in (AggregationType.COUNT_DISTINCT, AggregationType.PERCENTILE)
                for spec in branch.conditional_metric_specs
            )
        )
        branch_with_shared_filters = next(
            (
                branch
                for branch, filter_keys in zip(branches, filter_key_sets)
                if filter_keys == shared_filter_keys and branch not in other_branches
            ),
            None,
        )
        with_shared_filters = tuple(
            branch for branch in branches if branch is branch_with_shared_filters or branch in other_branches
        )
        # An expression such as `COUNT(DISTINCT LOWER(email))` can't be merged, but the other branches still can.
        for candidates in (with_shared_filters, other_branches):
            if self._can_merge_group(candidates):
                return candidates
        return ()

    def _can_merge_group(self, branches: Sequence[_SimpleFilteredBranch]) -> bool:
        """Verify all safety guards across the candidate merged group before emitting a single-pass node."""
        if len(branches) < 2:
            return False

        # 1. Check bind-parameter key-value conflicts with exact typed equality (distinguishing `True` vs `1`).
        seen_bind_params: Dict[str, Tuple[object, ...]] = {}
        for branch in branches:
            for fs in branch.filter_specs:
                for item in fs.bind_parameters.param_items:
                    typed_val = _bind_param_typed_key(item.value)
                    existing_val = seen_bind_params.get(item.key)
                    if existing_val is not None and existing_val != typed_val:
                        return False
                    seen_bind_params[item.key] = typed_val

        # 2. Verify 1:1 injectivity of `input_column_alias -> intermediate_column_alias` over the projected
        #    `SelectorNode(union_required_specs)` on `base_node`, full coverage of parent SQL select columns,
        #    and that all retained source expressions (measures, dimensions, join keys) are deterministic and safe.
        union_required_specs = InstanceSpecSet.merge_iterable(
            [branch.required_base_specs for branch in branches]
        ).dedupe()
        projected_selector = SelectorNode.create(
            parent_node=branches[0].base_node,
            include_specs=union_required_specs,
        )
        projected_dataset = self._node_data_set_resolver.get_output_data_set(projected_selector)
        input_to_intermediate: Dict[str, str] = {}
        intermediate_to_input: Dict[str, str] = {}
        intermediate_measure_aliases_lower: Set[str] = set()
        for instance in projected_dataset.instance_set.as_tuple:
            input_col = instance.associated_column.column_name
            intermediate_col = self._column_association_resolver.resolve_spec(instance.spec).column_name
            if input_col in input_to_intermediate and input_to_intermediate[input_col] != intermediate_col:
                return False
            if intermediate_col in intermediate_to_input and intermediate_to_input[intermediate_col] != input_col:
                return False
            input_to_intermediate[input_col] = intermediate_col
            intermediate_to_input[intermediate_col] = input_col
        for smi_inst in projected_dataset.instance_set.simple_metric_input_instances:
            intermediate_measure_aliases_lower.add(
                self._column_association_resolver.resolve_spec(smi_inst.spec).column_name.lower()
            )

        for select_col in projected_dataset.checked_sql_select_node.select_columns:
            if select_col.column_alias not in input_to_intermediate:
                return False

        if not source_expressions_are_safe(projected_dataset):
            return False

        # 3. Check resolved output metric column alias collisions against other metrics, group-by aliases,
        #    intermediate measure aliases, and filter `used_columns` (guards ClickHouse alias shadowing).
        all_filter_column_names: Set[str] = set()
        for branch in branches:
            all_filter_column_names.update(branch.filter_column_names)

        group_by_output_aliases_lower = {
            self._column_association_resolver.resolve_spec(spec).column_name.lower()
            for spec in branches[0].group_by_specs.all_specs
        }
        seen_metric_aliases_lower: Set[str] = set()
        for branch in branches:
            for cond_spec in branch.conditional_metric_specs:
                metric_alias_lower = self._column_association_resolver.resolve_spec(
                    cond_spec.metric_spec
                ).column_name.lower()
                if metric_alias_lower in seen_metric_aliases_lower:
                    return False
                if metric_alias_lower in group_by_output_aliases_lower:
                    return False
                if metric_alias_lower in all_filter_column_names:
                    return False
                if metric_alias_lower in intermediate_measure_aliases_lower:
                    return False
                seen_metric_aliases_lower.add(metric_alias_lower)

        return True

    def _build_merged_node(self, branches: Sequence[_SimpleFilteredBranch]) -> ComputeConditionalSimpleMetricsNode:
        """Build a `ComputeConditionalSimpleMetricsNode` over `SelectorNode(union_specs) <- base_node`."""
        union_required_specs = InstanceSpecSet.merge_iterable(
            [branch.required_base_specs for branch in branches]
        ).dedupe()
        union_selector = SelectorNode.create(
            parent_node=branches[0].base_node,
            include_specs=union_required_specs,
        )

        # Filters that all branches have are applied once to all rows, so each metric only needs its other filters.
        branch_filters = [{_filter_spec_dedup_key(fs): fs for fs in branch.filter_specs} for branch in branches]
        shared_keys = frozenset.intersection(*(frozenset(filters) for filters in branch_filters))
        conditional_metric_specs = tuple(
            replace(spec, filter_specs=tuple(fs for key, fs in filters.items() if key not in shared_keys))
            for branch, filters in zip(branches, branch_filters)
            for spec in branch.conditional_metric_specs
        )

        return ComputeConditionalSimpleMetricsNode.create(
            parent_node=union_selector,
            conditional_metric_specs=conditional_metric_specs,
            group_by_specs=branches[0].group_by_specs,
            shared_filter_specs=tuple(fs for key, fs in branch_filters[0].items() if key in shared_keys),
            aggregated_to_elements=set(branches[0].aggregated_to_elements),
        )

    @override
    def _default_handler(self, node: DataflowPlanNode) -> DataflowPlanNode:
        memoized = self._visited.get(node)
        if memoized is not None:
            return memoized

        optimized_parents = tuple(parent.accept(self) for parent in node.parent_nodes)
        result = node if optimized_parents == tuple(node.parent_nodes) else node.with_new_parents(optimized_parents)
        self._visited[node] = result
        return result

    @override
    def visit_combine_aggregated_outputs_node(self, node: CombineAggregatedOutputsNode) -> DataflowPlanNode:
        memoized = self._visited.get(node)
        if memoized is not None:
            return memoized

        optimized_parents = tuple(parent.accept(self) for parent in node.parent_nodes)

        # Group compatible simple-metric branches by `(equivalent base_node, group_by_specs, aggregated_to_elements)`
        # while preserving original parent ordering (first-seen position for merged groups).
        # Each slot holds either a non-mergeable node or a list of compatible `_SimpleFilteredBranch`es.
        slots: List[Tuple[Optional[DataflowPlanNode], Optional[List[_SimpleFilteredBranch]]]] = []
        # Maps `(frozenset(group_by_specs), aggregated_to_elements)` -> list of slot indices with that grain.
        grain_to_slot_indices: Dict[
            Tuple[FrozenSet[InstanceSpec], FrozenSet[LinkableInstanceSpec]],
            List[int],
        ] = {}

        for parent in optimized_parents:
            extracted = self._extract_simple_filtered_branch(parent)
            if extracted is None:
                slots.append((parent, None))
                continue

            grain_key = (frozenset(extracted.group_by_specs.linkable_specs), extracted.aggregated_to_elements)
            matched_slot_idx: Optional[int] = None
            for slot_idx in grain_to_slot_indices.get(grain_key, ()):
                slot_branches = slots[slot_idx][1]
                assert slot_branches is not None
                if self._are_base_subgraphs_equivalent(slot_branches[0].base_node, extracted.base_node):
                    matched_slot_idx = slot_idx
                    break

            if matched_slot_idx is not None:
                slot_branches = slots[matched_slot_idx][1]
                assert slot_branches is not None
                slot_branches.append(extracted)
            else:
                new_slot_idx = len(slots)
                slots.append((None, [extracted]))
                grain_to_slot_indices.setdefault(grain_key, []).append(new_slot_idx)

        new_parents: List[DataflowPlanNode] = []
        for passthrough_node, group_branches in slots:
            if passthrough_node is not None:
                new_parents.append(passthrough_node)
                continue
            assert group_branches is not None
            branches_to_merge = self._find_branches_to_merge(group_branches)
            if branches_to_merge:
                new_parents.append(self._build_merged_node(branches_to_merge))
            new_parents.extend(branch.original_node for branch in group_branches if branch not in branches_to_merge)

        if len(new_parents) == 1:
            result = new_parents[0]
        elif tuple(new_parents) == tuple(node.parent_nodes):
            result = node
        else:
            result = CombineAggregatedOutputsNode.create(parent_nodes=tuple(new_parents))

        self._visited[node] = result
        return result

    @override
    def optimize(self, dataflow_plan: DataflowPlan) -> DataflowPlan:
        self._visited = {}
        self._base_deterministic_cache = {}
        self._structural_eq_cache = {}

        optimized_sink = dataflow_plan.sink_node.accept(self)
        optimized_plan = DataflowPlan(
            plan_id=DagId.from_id_prefix(StaticIdPrefix.OPTIMIZED_DATAFLOW_PLAN_PREFIX),
            sink_nodes=[optimized_sink],
        )

        # Compute O(V + E) unique-node counts lazily so diamond DAGs never incur exponential logging cost.
        logger.debug(
            LazyFormat(
                "Optimized dataflow plan with ConditionalAggregationOptimizer",
                original_unique_node_count=lambda: _count_unique_nodes(dataflow_plan.sink_node),
                optimized_unique_node_count=lambda: _count_unique_nodes(optimized_plan.sink_node),
                sink_node_id=optimized_sink.node_id,
            )
        )
        return optimized_plan
