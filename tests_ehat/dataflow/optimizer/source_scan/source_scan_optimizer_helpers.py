from __future__ import annotations

import logging

from _pytest.fixtures import FixtureRequest
from ehat_semantics.specs.query_spec import EhatQuerySpec
from ehat_semantics.test_helpers.config_helpers import EhatTestConfiguration
from ehat_semantics.test_helpers.snapshot_helpers import (
    assert_plan_snapshot_text_equal,
)
from ehat_semantics.toolkit.ehat_logging.lazy_formattable import LazyFormat

from ehat.dataflow.builder.dataflow_plan_builder import DataflowPlanBuilder
from ehat.dataflow.dataflow_plan import DataflowPlan, DataflowPlanNode
from ehat.dataflow.dataflow_plan_visitor import DataflowPlanNodeVisitor
from ehat.dataflow.nodes.add_generated_uuid import AddGeneratedUuidColumnNode
from ehat.dataflow.nodes.aggregate_simple_metric_inputs import AggregateSimpleMetricInputsNode
from ehat.dataflow.nodes.alias_specs import AliasSpecsNode
from ehat.dataflow.nodes.calculate_dimension import CalculateDimensionNode
from ehat.dataflow.nodes.combine_aggregated_outputs import CombineAggregatedOutputsNode
from ehat.dataflow.nodes.compute_conditional_simple_metrics import ComputeConditionalSimpleMetricsNode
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
from ehat.dataflow.optimizer.source_scan.source_scan_optimizer import SourceScanOptimizer
from tests_ehat.dataflow_plan_to_svg import display_graph_if_requested

logger = logging.getLogger(__name__)


def check_source_scan_optimization(  # noqa: D103
    request: FixtureRequest,
    ehat_test_configuration: EhatTestConfiguration,
    dataflow_plan_builder: DataflowPlanBuilder,
    query_spec: EhatQuerySpec,
    expected_num_sources_in_unoptimized: int,
    expected_num_sources_in_optimized: int,
) -> None:
    dataflow_plan = dataflow_plan_builder.build_plan(query_spec, optimizations=frozenset())

    assert_plan_snapshot_text_equal(
        request=request,
        snapshot_configuration=ehat_test_configuration,
        plan=dataflow_plan,
        plan_snapshot_text=dataflow_plan.structure_text(),
    )

    display_graph_if_requested(
        request=request,
        ehat_test_configuration=ehat_test_configuration,
        dag_graph=dataflow_plan,
    )

    source_counter = _ReadSqlSourceNodeCounter()
    source_node_count_in_unoptimized_plan = source_counter.count_source_nodes(dataflow_plan)

    if source_node_count_in_unoptimized_plan != expected_num_sources_in_unoptimized:
        raise AssertionError(
            LazyFormat(
                "Unexpected source node count in unoptimized dataflow plan",
                source_node_count_in_unoptimized_plan=source_node_count_in_unoptimized_plan,
                expected_num_sources_in_unoptimized=expected_num_sources_in_unoptimized,
            )
        )

    optimizer = SourceScanOptimizer()
    optimized_dataflow_plan = optimizer.optimize(dataflow_plan)

    assert_plan_snapshot_text_equal(
        request=request,
        snapshot_configuration=ehat_test_configuration,
        plan=optimized_dataflow_plan,
        plan_snapshot_text=optimized_dataflow_plan.structure_text(),
    )

    display_graph_if_requested(
        request=request,
        ehat_test_configuration=ehat_test_configuration,
        dag_graph=optimized_dataflow_plan,
    )
    source_node_count_in_optimized_dataflow_plan = source_counter.count_source_nodes(optimized_dataflow_plan)
    if source_node_count_in_optimized_dataflow_plan != expected_num_sources_in_optimized:
        raise AssertionError(
            LazyFormat(
                "Unexpected source node count in optimized dataflow plan",
                source_node_count_in_optimized_dataflow_plan=source_node_count_in_optimized_dataflow_plan,
                expected_num_sources_in_optimized=expected_num_sources_in_optimized,
            )
        )


class _ReadSqlSourceNodeCounter(DataflowPlanNodeVisitor[int]):
    """Counts the number of ReadSqlSourceNodes in the dataflow plan."""

    def _sum_parents(self, node: DataflowPlanNode) -> int:
        return sum(parent_node.accept(self) for parent_node in node.parent_nodes)

    def visit_source_node(self, node: ReadSqlSourceNode) -> int:  # noqa: D102
        return 1

    def visit_join_on_entities_node(self, node: JoinOnEntitiesNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_aggregate_simple_metric_inputs_node(self, node: AggregateSimpleMetricInputsNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_compute_metrics_node(self, node: ComputeMetricsNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_compute_conditional_simple_metrics_node(  # noqa: D102
        self, node: ComputeConditionalSimpleMetricsNode
    ) -> int:
        return self._sum_parents(node)

    def visit_window_reaggregation_node(self, node: WindowReaggregationNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_order_by_limit_node(self, node: OrderByLimitNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_where_constraint_node(self, node: WhereFilterNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_write_to_result_data_table_node(self, node: WriteToResultDataTableNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_selector_node(self, node: SelectorNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_combine_aggregated_outputs_node(self, node: CombineAggregatedOutputsNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_constrain_time_range_node(self, node: ConstrainTimeRangeNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_join_over_time_range_node(self, node: JoinOverTimeRangeNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_semi_additive_join_node(self, node: SemiAdditiveJoinNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_metric_time_dimension_transform_node(self, node: MetricTimeDimensionTransformNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_join_to_time_spine_node(self, node: JoinToTimeSpineNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_min_max_node(self, node: MinMaxNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_add_generated_uuid_column_node(self, node: AddGeneratedUuidColumnNode) -> int:  # noqa :D
        return self._sum_parents(node)

    def visit_join_conversion_events_node(self, node: JoinConversionEventsNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_join_to_custom_granularity_node(self, node: JoinToCustomGranularityNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_join_aggregated_dimensions_node(self, node: JoinAggregatedDimensionsNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_calculate_dimension_node(self, node: CalculateDimensionNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_join_to_each_node(self, node: JoinToEachNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_alias_specs_node(self, node: AliasSpecsNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_offset_base_grain_by_custom_grain_node(self, node: OffsetBaseGrainByCustomGrainNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def visit_offset_custom_granularity_node(self, node: OffsetCustomGranularityNode) -> int:  # noqa: D102
        return self._sum_parents(node)

    def count_source_nodes(self, dataflow_plan: DataflowPlan) -> int:  # noqa: D102
        return dataflow_plan.sink_node.accept(self)
