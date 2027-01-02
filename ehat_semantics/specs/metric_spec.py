from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from typing import Optional, Tuple

from ehat_semantics.specs.instance_spec import InstanceSpec, InstanceSpecVisitor
from ehat_semantics.specs.time_window import TimeWindow
from ehat_semantics.specs.where_filter.where_filter_spec import WhereFilterSpec
from ehat_semantics.toolkit.dataclass_helpers import fast_frozen_dataclass
from ehat_semantics.toolkit.visitor import VisitorOutputT

from ehat_semantic_interfaces.references import MetricReference
from ehat_semantic_interfaces.type_enums import TimeGranularity


@dataclass(frozen=True, order=True)
class MetricSpec(InstanceSpec):  # noqa: D101
    # Time-over-time could go here
    element_name: str
    where_filter_specs: Tuple[WhereFilterSpec, ...]
    alias: Optional[str]
    offset_window: Optional[TimeWindow]
    offset_to_grain: Optional[TimeGranularity]

    @staticmethod
    def create(  # noqa: D102
        element_name: str,
        where_filter_specs: Iterable[WhereFilterSpec] = (),
        alias: Optional[str] = None,
        offset_window: Optional[TimeWindow] = None,
        offset_to_grain: Optional[TimeGranularity] = None,
    ) -> MetricSpec:
        return MetricSpec(
            element_name=element_name,
            where_filter_specs=tuple(where_filter_specs),
            alias=alias,
            offset_window=offset_window,
            offset_to_grain=offset_to_grain,
        )

    @property
    def dunder_name(self) -> str:  # noqa: D102
        return self.element_name

    @staticmethod
    def from_reference(reference: MetricReference) -> MetricSpec:
        """Initialize from a metric reference instance."""
        return MetricSpec.create(element_name=reference.element_name)

    def accept(self, visitor: InstanceSpecVisitor[VisitorOutputT]) -> VisitorOutputT:  # noqa: D102
        return visitor.visit_metric_spec(self)

    @property
    def reference(self) -> MetricReference:
        """Return the reference object that is used for referencing the associated metric in the manifest."""
        return MetricReference(element_name=self.element_name)

    @property
    def has_time_offset(self) -> bool:  # noqa: D102
        return bool(self.offset_window or self.offset_to_grain)

    def with_alias(self, alias: Optional[str]) -> MetricSpec:
        """Add the alias to the metric spec."""
        return MetricSpec.create(
            element_name=self.element_name,
            where_filter_specs=self.where_filter_specs,
            alias=alias,
            offset_window=self.offset_window,
            offset_to_grain=self.offset_to_grain,
        )

    def without_filter_specs(self) -> MetricSpec:  # noqa: D102
        return MetricSpec.create(
            element_name=self.element_name,
            alias=self.alias,
            offset_window=self.offset_window,
            offset_to_grain=self.offset_to_grain,
        )

    @property
    def standard_offset_window(self) -> Optional[TimeWindow]:
        """Return the offset window if it exists and uses a standard granularity."""
        if self.offset_window and self.offset_window.is_standard_granularity:
            return self.offset_window
        return None

    @property
    def custom_offset_window(self) -> Optional[TimeWindow]:
        """Return the offset window if it exists and uses a custom granularity."""
        if self.offset_window and not self.offset_window.is_standard_granularity:
            return self.offset_window
        return None

    def with_where_filter_specs(self, where_filter_specs: Iterable[WhereFilterSpec]) -> MetricSpec:  # noqa: D102
        return MetricSpec(
            element_name=self.element_name,
            where_filter_specs=tuple(where_filter_specs),
            alias=self.alias,
            offset_window=self.offset_window,
            offset_to_grain=self.offset_to_grain,
        )

    @cached_property
    def metric_modifier(self) -> MetricModifier:  # noqa: D102
        return MetricModifier(
            where_filter_specs=self.where_filter_specs,
            alias=self.alias,
            offset_window=self.offset_window,
            offset_to_grain=self.offset_to_grain,
        )


@fast_frozen_dataclass()
class MetricModifier:
    """Describes how a metric should be modified.

    This is used to help group metrics that can be consolidated into a single query. e.g. metrics that have the same
    filter.
    """

    where_filter_specs: tuple[WhereFilterSpec, ...]
    alias: Optional[str]
    offset_window: Optional[TimeWindow]
    offset_to_grain: Optional[TimeGranularity]
