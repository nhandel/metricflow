"""Map changed dates of fact tables to the periods of a query's output that they affect.

For example, a change on 2024-01-10 affects the days 2024-01-10 to 2024-01-16 of a metric with a 7-day window. Plans where
this can't be worked out exactly require a full rebuild.
"""

from __future__ import annotations

import calendar
import logging
from collections.abc import Iterable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from functools import cached_property
from typing import Literal, Optional

from ehat_semantics.specs.time_dimension_spec import TimeDimensionSpec
from typing_extensions import override

from ehat.compiler_models import AffectedBucketsResult, ChangedDates, DateRange
from ehat.dataflow.dataflow_plan import DataflowPlan, DataflowPlanNode
from ehat.dataflow.dataflow_plan_visitor import DataflowPlanNodeVisitorWithDefaultHandler
from ehat.dataflow.nodes.aggregate_simple_metric_inputs import AggregateSimpleMetricInputsNode
from ehat.dataflow.nodes.calculate_dimension import CalculateDimensionNode
from ehat.dataflow.nodes.compute_metrics import ComputeMetricsNode
from ehat.dataflow.nodes.join_aggregated_dimensions import JoinAggregatedDimensionsNode
from ehat.dataflow.nodes.join_conversion_events import JoinConversionEventsNode
from ehat.dataflow.nodes.join_over_time import JoinOverTimeRangeNode
from ehat.dataflow.nodes.join_to_base import JoinOnEntitiesNode
from ehat.dataflow.nodes.join_to_time_spine import JoinToTimeSpineNode
from ehat.dataflow.nodes.offset_base_grain_by_custom_grain import OffsetBaseGrainByCustomGrainNode
from ehat.dataflow.nodes.offset_custom_granularity import OffsetCustomGranularityNode
from ehat.dataflow.nodes.order_by_limit import OrderByLimitNode
from ehat.dataflow.nodes.read_sql_source import ReadSqlSourceNode
from ehat.dataflow.nodes.semi_additive_join import SemiAdditiveJoinNode
from ehat.dataflow.nodes.where_filter import WhereFilterNode
from ehat.dataflow.nodes.window_reaggregation_node import WindowReaggregationNode
from ehat_semantic_interfaces.protocols import SemanticManifest, SemanticModel
from ehat_semantic_interfaces.type_enums import DimensionType

logger = logging.getLogger(__name__)

# The grains that each grain can be rolled up to. Weeks don't nest in months.
ROLLUP_GRAINS: Mapping[str, tuple[str, ...]] = {
    "hour": ("hour", "day", "week", "month", "quarter", "year"),
    "day": ("day", "week", "month", "quarter", "year"),
    "week": ("week",),
    "month": ("month", "quarter", "year"),
    "quarter": ("quarter", "year"),
    "year": ("year",),
}
_MONTHS_IN_GRAIN = {"month": 1, "quarter": 3, "year": 12}
# The mapper tracks hours, so this is the last one of a day.
_LAST_HOUR = time(23)


class _FullRebuildRequired(Exception):
    """Raised when the affected periods can't be determined."""


@dataclass(frozen=True)
class _TransformStep:
    """A step between a fact table and the output that moves or widens the affected dates."""

    kind: Literal["window", "grain_to_date", "offset", "offset_to_grain"]
    grain: str
    # Number of grains in the window or offset.
    count: int = 0
    # The grain of the dates that are compared in the join.
    join_grain: str = "day"
    # Whether the offset is added to the date of the fact, instead of subtracted from the date in the output.
    shift_fact_date: bool = False


@dataclass(frozen=True)
class _HourSpan:
    """A range of hours. Both ends are included."""

    start: datetime
    end: datetime

    @staticmethod
    def of_days(first: date, last: date) -> _HourSpan:
        return _HourSpan(datetime.combine(first, time()), datetime.combine(last, _LAST_HOUR))


class AffectedBucketMapper:
    """Answers how changes to the sources of a plan affect its output.

    The plan must be built without optimizers, since those can merge the joins and filters that this looks for.
    """

    def __init__(self, plan: DataflowPlan, manifest: SemanticManifest) -> None:  # noqa: D107
        self._sink_node = plan.sink_node
        self._model_by_name = {model.name: model for model in manifest.semantic_models}

    @cached_property
    def full_rebuild_reason(self) -> Optional[str]:
        """Why any change requires a full rebuild, or None if changes can be mapped to periods."""
        visitor = _FullRebuildReasonVisitor()
        return next((reason for node in _iter_nodes(self._sink_node) if (reason := node.accept(visitor))), None)

    @cached_property
    def fact_models(self) -> Sequence[SemanticModel]:
        """The models that metrics are aggregated from."""
        sources = _ModelNameCollector(include_joined=False)
        names = {
            name
            for node in _iter_nodes(self._sink_node)
            for aggregated_node in node.accept(_AggregatedNodeVisitor())
            for name in aggregated_node.accept(sources)
        }
        return tuple(model for name, model in self._model_by_name.items() if name in names)

    def map_changes(
        self,
        changes: Sequence[ChangedDates],
        output_grain: str,
        aggregation_time_dimensions: Mapping[str, Set[str]],
        collection_models: Set[str],
    ) -> AffectedBucketsResult:
        """Return the periods of `output_grain` that the changes affect.

        Args:
            changes: The changed dates of each fact table.
            output_grain: Grain of `metric_time` in the output.
            aggregation_time_dimensions: Model name to the names of the time dimensions that the metrics use.
            collection_models: The names of the models that are read to find the rows of an `EXISTS` or `EACH`.
        """
        try:
            return AffectedBucketsResult(
                full_rebuild_required=False,
                ranges=self._map_changes(changes, output_grain, aggregation_time_dimensions, collection_models),
            )
        except _FullRebuildRequired as exception:
            return AffectedBucketsResult(full_rebuild_required=True, reason=str(exception))

    def _map_changes(
        self,
        changes: Sequence[ChangedDates],
        output_grain: str,
        aggregation_time_dimensions: Mapping[str, Set[str]],
        collection_models: Set[str],
    ) -> tuple[DateRange, ...]:
        if output_grain not in ROLLUP_GRAINS:
            raise _FullRebuildRequired(f"unsupported_output_grain:{output_grain}")
        if self.full_rebuild_reason is not None:
            raise _FullRebuildRequired(self.full_rebuild_reason)

        chains = self._sink_node.accept(_StepChainCollector())
        fact_columns = self._relation_to_time_columns(aggregation_time_dimensions, collection_models)
        periods: list[tuple[date, date]] = []
        for change in changes:
            # e.g. `duckdb:analytics.fct_bookings` -> `analytics.fct_bookings`
            relation = change.relation.rpartition(":")[2].strip().lower()
            if relation not in fact_columns:
                raise _FullRebuildRequired(f"dimension_or_unknown_relation_changed:{relation}")
            if change.time_column.strip().lower() not in fact_columns[relation]:
                raise _FullRebuildRequired(f"changed_time_column_mismatch:{relation}.{change.time_column}")
            relation_chains = tuple(
                steps
                for model_name, steps in chains
                if model_name is not None and relation in _relation_names(self._model_by_name[model_name])
            )
            changed_days = sorted({datetime.fromisoformat(value).date() for value in change.dates})
            # Merge consecutive days. Each range excludes its end.
            for start, end in _merge_ranges([(day, day + timedelta(days=1)) for day in changed_days]):
                for steps in relation_chains:
                    span: Optional[_HourSpan] = _HourSpan.of_days(start, end - timedelta(days=1))
                    for step in steps:
                        span = span and _apply_step(span, step)
                    if span is not None:
                        periods.append(
                            (
                                _period_bounds(span.start.date(), output_grain)[0],
                                _period_bounds(span.end.date(), output_grain)[1],
                            )
                        )
        return tuple(DateRange(start.isoformat(), end.isoformat()) for start, end in _merge_ranges(periods))

    def _relation_to_time_columns(
        self, aggregation_time_dimensions: Mapping[str, Set[str]], collection_models: Set[str]
    ) -> Mapping[str, Set[str]]:
        """Map the names of each fact table to the columns whose dates the metrics are aggregated by.

        A table that's also joined as a dimension, or read to calculate one from many rows or from a metric, or read for an
        `EXISTS` or `EACH`, is left out. Its rows can affect any date of the output. e.g. a tag that's added today to an order from January changes
        the revenue of gift orders in January.
        """
        joined_names = {
            name for node in _iter_nodes(self._sink_node) for name in node.accept(_JoinedModelNameVisitor())
        } | collection_models
        joined_relations = {
            relation for name in joined_names for relation in _relation_names(self._model_by_name[name])
        }
        relation_to_columns: dict[str, set[str]] = {}
        for model in self.fact_models:
            dimension_names = aggregation_time_dimensions.get(model.name, frozenset())
            columns = {
                (dimension.expr or dimension.name).lower()
                for dimension in model.dimensions
                if dimension.type is DimensionType.TIME and dimension.name in dimension_names
            }
            relations = _relation_names(model)
            if columns and relations.isdisjoint(joined_relations):
                for relation in relations:
                    relation_to_columns.setdefault(relation, set()).update(columns)
        return relation_to_columns


def _iter_nodes(sink_node: DataflowPlanNode) -> Iterator[DataflowPlanNode]:
    """Return the nodes of the query, without the separate queries for the metrics of top-level dimensions.

    Any change to a table of those requires a full rebuild, so it doesn't matter how they use it.
    """
    visitor = _ParentNodeVisitor()
    seen = {sink_node}
    stack = [sink_node]
    while stack:
        node = stack.pop()
        yield node
        for parent_node in node.accept(visitor):
            if parent_node not in seen:
                seen.add(parent_node)
                stack.append(parent_node)


def _relation_names(model: SemanticModel) -> Set[str]:
    """The names for a model's table, with and without the schema and database."""
    relation = model.node_relation
    names = (
        relation.relation_name,
        relation.alias,
        f"{relation.schema_name}.{relation.alias}",
        f"{relation.database}.{relation.schema_name}.{relation.alias}",
    )
    return {name.lower() for name in names}


class _ParentNodeVisitor(DataflowPlanNodeVisitorWithDefaultHandler[Sequence[DataflowPlanNode]]):
    """Returns the parents of a node, without the metrics that a top-level dimension is calculated from."""

    @override
    def _default_handler(self, node: DataflowPlanNode) -> Sequence[DataflowPlanNode]:
        return node.parent_nodes

    @override
    def visit_calculate_dimension_node(self, node: CalculateDimensionNode) -> Sequence[DataflowPlanNode]:
        return (node.parent_node,)


class _AggregatedNodeVisitor(DataflowPlanNodeVisitorWithDefaultHandler[Sequence[DataflowPlanNode]]):
    """Returns the input of an aggregation."""

    @override
    def _default_handler(self, node: DataflowPlanNode) -> Sequence[DataflowPlanNode]:
        return ()

    @override
    def visit_aggregate_simple_metric_inputs_node(
        self, node: AggregateSimpleMetricInputsNode
    ) -> Sequence[DataflowPlanNode]:
        return (node.parent_node,)


class _ModelNameCollector(DataflowPlanNodeVisitorWithDefaultHandler[frozenset[str]]):
    """Returns the names of the models that a node reads, with or without the ones joined to add dimensions."""

    def __init__(self, include_joined: bool) -> None:
        self._include_joined = include_joined
        self._node_to_names: dict[DataflowPlanNode, frozenset[str]] = {}

    def _collect(self, node: DataflowPlanNode, parent_nodes: Iterable[DataflowPlanNode]) -> frozenset[str]:
        if node not in self._node_to_names:
            self._node_to_names[node] = frozenset(name for parent in parent_nodes for name in parent.accept(self))
        return self._node_to_names[node]

    @override
    def _default_handler(self, node: DataflowPlanNode) -> frozenset[str]:
        return self._collect(node, node.parent_nodes)

    @override
    def visit_source_node(self, node: ReadSqlSourceNode) -> frozenset[str]:
        reference = node.data_set.semantic_model_reference
        return frozenset((reference.semantic_model_name,) if reference is not None else ())

    @override
    def visit_join_on_entities_node(self, node: JoinOnEntitiesNode) -> frozenset[str]:
        return self._collect(node, node.parent_nodes if self._include_joined else (node.left_node,))

    @override
    def visit_calculate_dimension_node(self, node: CalculateDimensionNode) -> frozenset[str]:
        return self._collect(node, node.parent_nodes if self._include_joined else (node.parent_node,))


class _JoinedModelNameVisitor(DataflowPlanNodeVisitorWithDefaultHandler[frozenset[str]]):
    """Returns the names of the models that a join adds dimensions from."""

    @override
    def _default_handler(self, node: DataflowPlanNode) -> frozenset[str]:
        return frozenset()

    @override
    def visit_join_on_entities_node(self, node: JoinOnEntitiesNode) -> frozenset[str]:
        collector = _ModelNameCollector(include_joined=True)
        return frozenset(name for target in node.join_targets for name in target.join_node.accept(collector))

    @override
    def visit_join_aggregated_dimensions_node(self, node: JoinAggregatedDimensionsNode) -> frozenset[str]:
        return frozenset(reference.semantic_model_name for reference in node.read_models)

    @override
    def visit_calculate_dimension_node(self, node: CalculateDimensionNode) -> frozenset[str]:
        return frozenset(
            reference.semantic_model_name
            for metric_node in node.metric_nodes
            for reference in metric_node.as_plan().source_semantic_models
        )


class _FullRebuildReasonVisitor(DataflowPlanNodeVisitorWithDefaultHandler[Optional[str]]):
    """Returns why a node makes it impossible to map changes to periods."""

    @override
    def _default_handler(self, node: DataflowPlanNode) -> Optional[str]:
        return None

    @override
    def visit_semi_additive_join_node(self, node: SemiAdditiveJoinNode) -> Optional[str]:
        return "semi_additive_join_requires_full_rebuild"

    @override
    def visit_join_conversion_events_node(self, node: JoinConversionEventsNode) -> Optional[str]:
        return "conversion_metric_requires_full_rebuild"

    @override
    def visit_window_reaggregation_node(self, node: WindowReaggregationNode) -> Optional[str]:
        return "window_reaggregation_requires_full_rebuild"

    @override
    def visit_offset_base_grain_by_custom_grain_node(self, node: OffsetBaseGrainByCustomGrainNode) -> Optional[str]:
        return "custom_grain_offset_requires_full_rebuild"

    @override
    def visit_offset_custom_granularity_node(self, node: OffsetCustomGranularityNode) -> Optional[str]:
        return "custom_grain_offset_requires_full_rebuild"

    @override
    def visit_where_constraint_node(self, node: WhereFilterNode) -> Optional[str]:
        if any(filter_spec.linkable_spec_set.group_by_metric_specs for filter_spec in node.filter_specs):
            return "metric_filter_requires_full_rebuild"
        return None

    @override
    def visit_compute_metrics_node(self, node: ComputeMetricsNode) -> Optional[str]:
        return "group_by_metric_requires_full_rebuild" if node.output_group_by_metric_instances else None

    @override
    def visit_order_by_limit_node(self, node: OrderByLimitNode) -> Optional[str]:
        return "limit_top_n_requires_full_rebuild" if node.limit is not None else None

    @override
    def visit_join_over_time_range_node(self, node: JoinOverTimeRangeNode) -> Optional[str]:
        if node.window is None and node.grain_to_date is None:
            return "unbounded_cumulative_requires_full_rebuild"
        return None

    @override
    def visit_join_to_time_spine_node(self, node: JoinToTimeSpineNode) -> Optional[str]:
        if node.standard_offset_window is not None and node.standard_offset_window.count < 0:
            return "negative_offset_window_requires_full_rebuild"
        if node.offset_to_grain is None:
            return None
        anchor_grain = node.offset_to_grain.value
        join_grain = _grain_name(node.join_on_time_dimension_specs[0])
        if anchor_grain == "hour" or anchor_grain not in ROLLUP_GRAINS.get(join_grain, ()):
            return f"unsupported_offset_to_grain:{anchor_grain}_on_{join_grain}"
        # Other grains keep only the first `join_grain` of their period.
        for spec in node.requested_agg_time_dimension_specs:
            if _grain_name(spec) != join_grain:
                return f"offset_to_grain_requested_grain_mismatch:{_grain_name(spec)}_vs_{join_grain}"
        # Recomputing a few dates limits the input of a nested time join to them, which can drop the first day.
        nested = _TimeTransformVisitor()
        if any(ancestor.accept(nested) for parent in node.parent_nodes for ancestor in _iter_nodes(parent)):
            return "offset_to_grain_over_time_transform_requires_full_rebuild"
        return None


class _TimeTransformVisitor(DataflowPlanNodeVisitorWithDefaultHandler[bool]):
    """Returns whether a node joins other dates to a row."""

    @override
    def _default_handler(self, node: DataflowPlanNode) -> bool:
        return False

    @override
    def visit_join_over_time_range_node(self, node: JoinOverTimeRangeNode) -> bool:
        return True

    @override
    def visit_join_to_time_spine_node(self, node: JoinToTimeSpineNode) -> bool:
        return True


# The model that's read, or None for a time spine, and the steps from there to the node in order.
_StepChain = tuple[Optional[str], tuple[_TransformStep, ...]]


class _StepChainCollector(DataflowPlanNodeVisitorWithDefaultHandler[frozenset[_StepChain]]):
    """Returns the steps on each path from a source to a node. Joined dimensions are skipped."""

    def __init__(self) -> None:
        self._node_to_chains: dict[DataflowPlanNode, frozenset[_StepChain]] = {}

    def _collect(
        self, node: DataflowPlanNode, parent_nodes: Iterable[DataflowPlanNode], *steps: _TransformStep
    ) -> frozenset[_StepChain]:
        if node not in self._node_to_chains:
            self._node_to_chains[node] = frozenset(
                (model_name, previous_steps + steps)
                for parent_node in parent_nodes
                for model_name, previous_steps in parent_node.accept(self)
            )
        return self._node_to_chains[node]

    @override
    def _default_handler(self, node: DataflowPlanNode) -> frozenset[_StepChain]:
        return self._collect(node, node.parent_nodes)

    @override
    def visit_source_node(self, node: ReadSqlSourceNode) -> frozenset[_StepChain]:
        reference = node.data_set.semantic_model_reference
        return frozenset(((reference.semantic_model_name if reference is not None else None, ()),))

    @override
    def visit_join_on_entities_node(self, node: JoinOnEntitiesNode) -> frozenset[_StepChain]:
        return self._collect(node, (node.left_node,))

    @override
    def visit_calculate_dimension_node(self, node: CalculateDimensionNode) -> frozenset[_StepChain]:
        return self._collect(node, (node.parent_node,))

    @override
    def visit_join_over_time_range_node(self, node: JoinOverTimeRangeNode) -> frozenset[_StepChain]:
        if node.grain_to_date is not None:
            grain = node.grain_to_date.value
            if grain == "hour" or grain not in ROLLUP_GRAINS:
                raise _FullRebuildRequired(f"unsupported_grain_to_date:{grain}")
            return self._collect(node, node.parent_nodes, _TransformStep(kind="grain_to_date", grain=grain))
        assert node.window is not None, "Unbounded cumulative metrics require a full rebuild"
        count, grain = node.window.count, node.window.granularity.lower()
        if count < 0 or grain not in ROLLUP_GRAINS:
            raise _FullRebuildRequired(f"unsupported_window:{count}:{grain}")
        by_hour = any(_grain_name(spec) == "hour" for spec in node.queried_agg_time_dimension_specs)
        step = _TransformStep(kind="window", count=count, grain=grain, join_grain="hour" if by_hour else "day")
        return self._collect(node, node.parent_nodes, step)

    @override
    def visit_join_to_time_spine_node(self, node: JoinToTimeSpineNode) -> frozenset[_StepChain]:
        join_grain = _grain_name(node.join_on_time_dimension_specs[0])
        if node.offset_to_grain is not None:
            step = _TransformStep(kind="offset_to_grain", grain=node.offset_to_grain.value, join_grain=join_grain)
            return self._collect(node, node.parent_nodes, step)
        if node.standard_offset_window is None:
            return self._collect(node, node.parent_nodes)
        count, grain = node.standard_offset_window.count, node.standard_offset_window.granularity.lower()
        if grain not in ROLLUP_GRAINS or join_grain not in ROLLUP_GRAINS:
            raise _FullRebuildRequired(f"unsupported_offset_window:{count}:{grain}_on_{join_grain}")
        step = _TransformStep(
            kind="offset", count=count, grain=grain, join_grain=join_grain, shift_fact_date=node.shift_fact_date
        )
        return self._collect(node, node.parent_nodes, step)


def _grain_name(spec: TimeDimensionSpec) -> str:
    return spec.time_granularity.name.lower() if spec.time_granularity is not None else ""


def _merge_ranges(ranges: Iterable[tuple[date, date]]) -> Sequence[tuple[date, date]]:
    """Merge ranges that overlap or touch. The ranges exclude their ends."""
    merged: list[tuple[date, date]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _add_months(day: date, months: int) -> date:
    """Add months like a warehouse does, e.g. 2024-01-31 + 1 month = 2024-02-29."""
    year, month = divmod(day.year * 12 + day.month - 1 + months, 12)
    return date(year, month + 1, min(day.day, calendar.monthrange(year, month + 1)[1]))


def _last_day_of_month(day: date) -> date:
    return day.replace(day=calendar.monthrange(day.year, day.month)[1])


def _period_bounds(day: date, grain: str) -> tuple[date, date]:
    """Return the first day of the period with the given day, and the first day after it."""
    if grain in ("hour", "day"):
        return day, day + timedelta(days=1)
    if grain == "week":
        monday = day - timedelta(days=day.weekday())
        return monday, monday + timedelta(days=7)
    months = _MONTHS_IN_GRAIN[grain]
    start = date(day.year, (day.month - 1) // months * months + 1, 1)
    return start, _add_months(start, months)


def _apply_step(span: _HourSpan, step: _TransformStep) -> Optional[_HourSpan]:
    """Return the span of the step's output that the span of its input affects, or None if there's none."""
    if step.kind == "grain_to_date":
        # A change affects the rest of its period.
        last_day = _period_bounds(span.end.date(), step.grain)[1] - timedelta(days=1)
        return _HourSpan(span.start, datetime.combine(last_day, _LAST_HOUR))
    if step.kind == "window":
        return _HourSpan(span.start, max(span.end, _last_hour_with_window(span.end, step)))
    if step.kind == "offset":
        return _apply_offset(span, step) if step.count else span
    return _apply_offset_to_grain(span, step)


def _last_hour_with_window(source: datetime, step: _TransformStep) -> datetime:
    """Return the last hour `t` whose window has the source, i.e. `t - window < source <= t`."""
    if step.count == 0:
        return source
    if step.grain in _MONTHS_IN_GRAIN:
        months = step.count * _MONTHS_IN_GRAIN[step.grain]
        source_day = source.date()
        # Months have different lengths, so several days can be one month after the same day. Start from the last one.
        day = _last_day_of_month(_add_months(source_day, months))
        while _add_months(day, -months) > source_day:
            day -= timedelta(days=1)
        if _add_months(day, -months) == source_day:
            if step.join_grain == "hour":
                # On this day, the window has the source until just before the source's hour.
                return datetime.combine(day, source.time()) - timedelta(hours=1)
            while _add_months(day, -months) == source_day:
                day -= timedelta(days=1)
        return datetime.combine(day, _LAST_HOUR)
    window = timedelta(**{f"{step.grain}s": step.count})
    if step.join_grain == "hour":
        return source + window - timedelta(hours=1)
    # The output has one row per day, which starts at midnight.
    source_day = source.date()
    last_day = source_day + (
        timedelta(days=(step.count - 1) // 24) if step.grain == "hour" else window - timedelta(days=1)
    )
    return datetime.combine(last_day, _LAST_HOUR)


def _apply_offset(span: _HourSpan, step: _TransformStep) -> Optional[_HourSpan]:
    unsupported = _FullRebuildRequired(f"unsupported_cross_grain_offset:{step.grain}_on_{step.join_grain}")
    if step.grain not in _MONTHS_IN_GRAIN:
        offset = timedelta(**{f"{step.grain}s": step.count})
        if step.join_grain == "hour":
            return _HourSpan(span.start + offset, span.end + offset)
        # An offset in hours has to be a number of whole days for daily output.
        if offset % timedelta(days=1) or step.join_grain not in ("day", "week"):
            raise unsupported
        first, last = span.start.date(), span.end.date()
        if step.join_grain == "week":
            if step.grain != "week":
                raise unsupported
            first, last = _period_bounds(first, "week")[0], _period_bounds(last, "week")[1] - timedelta(days=1)
        return _HourSpan.of_days(first + offset, last + offset)

    months = step.count * _MONTHS_IN_GRAIN[step.grain]
    first, last = span.start.date(), span.end.date()
    if step.join_grain == "day":
        if step.shift_fact_date:
            return _HourSpan.of_days(_add_months(first, months), _add_months(last, months))
        return _days_with_lookback_in(first, last, months)
    if step.join_grain not in _MONTHS_IN_GRAIN or months % _MONTHS_IN_GRAIN[step.join_grain]:
        raise unsupported
    return _HourSpan.of_days(
        _add_months(_period_bounds(first, step.join_grain)[0], months),
        _add_months(_period_bounds(last, step.join_grain)[1], months) - timedelta(days=1),
    )


def _days_with_lookback_in(first: date, last: date, months: int) -> Optional[_HourSpan]:
    """Return the days `t` with `first <= t - months <= last`.

    e.g. a lookback of one month from any of March 29 to 31 is February 29 in 2024, and none is February 30.
    """
    # Both ends are in the months that are `months` later, or on the day after one.
    start = _add_months(first, months).replace(day=1)
    while _add_months(start, -months) < first:
        start += timedelta(days=1)
    end = _last_day_of_month(_add_months(last, months))
    while _add_months(end, -months) > last:
        end -= timedelta(days=1)
    return _HourSpan.of_days(start, end) if start <= end else None


def _apply_offset_to_grain(span: _HourSpan, step: _TransformStep) -> Optional[_HourSpan]:
    """Return the periods whose first `join_grain` is in the span. Each of their rows shows that first value."""
    first = span.start.date()
    if step.join_grain == "hour":
        # Only midnight can be the first hour of a period.
        first += timedelta(days=1 if span.start.hour else 0)
    else:
        first = _period_bounds(first, step.join_grain)[0]
    last = _period_bounds(span.end.date(), step.join_grain)[0]
    period_start, next_period_start = _period_bounds(first, step.grain)
    first_start = period_start if period_start >= first else next_period_start
    last_start, end = _period_bounds(last, step.grain)
    return _HourSpan.of_days(first_start, end - timedelta(days=1)) if first_start <= last_start else None
