from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Tuple

from ehat_semantics.dag.ehat_dag import DisplayedProperty
from ehat_semantics.dag.id_prefix import IdPrefix, StaticIdPrefix
from ehat_semantics.specs.dimension_spec import DimensionSpec
from ehat_semantics.specs.entity_spec import EntitySpec
from ehat_semantics.specs.group_by_metric_spec import GroupByMetricSpec
from ehat_semantics.toolkit.visitor import VisitorOutputT

from ehat.dataflow.dataflow_plan import DataflowPlanNode
from ehat.dataflow.dataflow_plan_visitor import DataflowPlanNodeVisitor

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DimensionCalculation:
    """How to get a top-level dimension from other columns in the same row and from metrics, e.g. `item__order__order_kind`."""

    output_spec: DimensionSpec
    # e.g. `item__order__is_gift` and `item__order__status`. The `expr` uses only the last part of the names.
    input_specs: Tuple[DimensionSpec, ...]
    # Says whether the row has an entity, e.g. `item__order`.
    key_spec: EntitySpec
    expr: str
    # e.g. `revenue` for each `customer`, which is joined to the key.
    metric_specs: Tuple[GroupByMetricSpec, ...] = ()


@dataclass(frozen=True, eq=False)
class CalculateDimensionNode(DataflowPlanNode):
    """Add a top-level dimension to rows that have its input dimensions. It's NULL for a row without the entity.

    The first parent node has the rows. The others are for `metric_specs`, and each of them has one row for each entity.

    There is one node for each dimension, as two of them can have inputs with the same name that are for different entities.
    """

    calculation: DimensionCalculation

    def __post_init__(self) -> None:  # noqa: D105
        super().__post_init__()
        assert len(self.metric_nodes) == len(self.calculation.metric_specs)

    @staticmethod
    def create(  # noqa: D102
        parent_node: DataflowPlanNode, calculation: DimensionCalculation, metric_nodes: Sequence[DataflowPlanNode]
    ) -> CalculateDimensionNode:
        return CalculateDimensionNode(parent_nodes=(parent_node, *metric_nodes), calculation=calculation)

    @classmethod
    def id_prefix(cls) -> IdPrefix:  # noqa: D102
        return StaticIdPrefix.DATAFLOW_NODE_CALCULATE_DIMENSION_ID_PREFIX

    def accept(self, visitor: DataflowPlanNodeVisitor[VisitorOutputT]) -> VisitorOutputT:  # noqa: D102
        return visitor.visit_calculate_dimension_node(self)

    @property
    def description(self) -> str:  # noqa: D102
        inputs = " and ".join(
            (
                *(("Other Dimensions",) if self.calculation.input_specs else ()),
                *(("Metrics",) if self.calculation.metric_specs else ()),
            )
        )
        return f"Calculate `{self.calculation.output_spec.dunder_name}` From {inputs}"

    @property
    def displayed_properties(self) -> Sequence[DisplayedProperty]:  # noqa: D102
        return tuple(super().displayed_properties) + (DisplayedProperty("calculation", self.calculation),)

    @property
    def parent_node(self) -> DataflowPlanNode:  # noqa: D102
        return self.parent_nodes[0]

    @property
    def metric_nodes(self) -> Sequence[DataflowPlanNode]:
        """The queries of `metric_specs`, in the same order."""
        return self.parent_nodes[1:]

    def functionally_identical(self, other_node: DataflowPlanNode) -> bool:  # noqa: D102
        return isinstance(other_node, self.__class__) and other_node.calculation == self.calculation

    def with_new_parents(self, new_parent_nodes: Sequence[DataflowPlanNode]) -> CalculateDimensionNode:  # noqa: D102
        return CalculateDimensionNode.create(
            parent_node=new_parent_nodes[0], calculation=self.calculation, metric_nodes=new_parent_nodes[1:]
        )
