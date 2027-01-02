from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Tuple

from ehat_semantics.dag.ehat_dag import DisplayedProperty
from ehat_semantics.dag.id_prefix import IdPrefix, StaticIdPrefix
from ehat_semantics.toolkit.visitor import VisitorOutputT
from typing_extensions import override

from ehat.dataflow.dataflow_plan import DataflowPlanNode
from ehat.dataflow.dataflow_plan_visitor import DataflowPlanNodeVisitor
from ehat_semantic_interfaces.references import EntityReference, SemanticModelElementReference, SemanticModelReference

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AggregatedDimensionJoin:
    """A dimension that is calculated from many rows, and the entity to join it on."""

    # The name of the entity in the rows that get the value, which can be a role. e.g. `buyer`.
    entity_reference: EntityReference
    # The dimension in the semantic model that it's calculated from.
    element_reference: SemanticModelElementReference


@dataclass(frozen=True, eq=False)
class JoinAggregatedDimensionsNode(DataflowPlanNode):
    """Add dimensions with a `measure` to rows that have the key of the entity. e.g. `order__is_gift` to items.

    There is one value for each entity, so this keeps the rows as they are. It never adds the entities that only the joined
    rows have, such as an order that is in the tags but not in the items.

    Attributes:
        joins: The dimensions to add. The parent node has to output the entities without any entity links.
    """

    joins: Tuple[AggregatedDimensionJoin, ...]

    def __post_init__(self) -> None:  # noqa: D105
        super().__post_init__()
        assert len(self.parent_nodes) == 1

    @staticmethod
    def create(  # noqa: D102
        parent_node: DataflowPlanNode, joins: Sequence[AggregatedDimensionJoin]
    ) -> JoinAggregatedDimensionsNode:
        return JoinAggregatedDimensionsNode(parent_nodes=(parent_node,), joins=tuple(joins))

    @classmethod
    def id_prefix(cls) -> IdPrefix:  # noqa: D102
        return StaticIdPrefix.DATAFLOW_NODE_JOIN_AGGREGATED_DIMENSIONS_ID_PREFIX

    def accept(self, visitor: DataflowPlanNodeVisitor[VisitorOutputT]) -> VisitorOutputT:  # noqa: D102
        return visitor.visit_join_aggregated_dimensions_node(self)

    @property
    def read_models(self) -> Sequence[SemanticModelReference]:
        """The semantic models that the dimensions are calculated from."""
        return tuple(dict.fromkeys(join.element_reference.semantic_model_reference for join in self.joins))

    @override
    @property
    def _input_semantic_models(self) -> Sequence[SemanticModelReference]:
        return self.read_models

    @override
    @property
    def joined_model_names(self) -> Tuple[str, ...]:
        """Without the ones that the dimensions are calculated from, as those don't lead to other tables."""
        return self.parent_node.joined_model_names

    @property
    def description(self) -> str:  # noqa: D102
        return "Join Dimensions That Are Calculated From Many Rows"

    @property
    def displayed_properties(self) -> Sequence[DisplayedProperty]:  # noqa: D102
        return tuple(super().displayed_properties) + (DisplayedProperty("joins", self.joins),)

    @property
    def parent_node(self) -> DataflowPlanNode:  # noqa: D102
        return self.parent_nodes[0]

    def functionally_identical(self, other_node: DataflowPlanNode) -> bool:  # noqa: D102
        return isinstance(other_node, self.__class__) and other_node.joins == self.joins

    def with_new_parents(  # noqa: D102
        self, new_parent_nodes: Sequence[DataflowPlanNode]
    ) -> JoinAggregatedDimensionsNode:
        (parent_node,) = new_parent_nodes
        return JoinAggregatedDimensionsNode.create(parent_node=parent_node, joins=self.joins)
