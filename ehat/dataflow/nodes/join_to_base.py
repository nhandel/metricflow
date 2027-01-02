from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import Optional, Sequence, Tuple

from ehat_semantics.dag.ehat_dag import DisplayedProperty
from ehat_semantics.dag.id_prefix import IdPrefix, StaticIdPrefix
from ehat_semantics.specs.time_dimension_spec import TimeDimensionSpec
from ehat_semantics.specs.where_filter.where_filter_spec import WhereFilterSpec
from ehat_semantics.sql.sql_join_type import SqlJoinType
from ehat_semantics.toolkit.visitor import VisitorOutputT
from typing_extensions import override

from ehat.dataflow.builder.partitions import (
    PartitionDimensionJoinDescription,
    PartitionTimeDimensionJoinDescription,
)
from ehat.dataflow.dataflow_plan import DataflowPlanNode
from ehat.dataflow.dataflow_plan_visitor import DataflowPlanNodeVisitor
from ehat.dataflow.nodes.alias_specs import SpecToAlias
from ehat_semantic_interfaces.references import EntityReference, SemanticModelReference

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ValidityWindowJoinDescription:
    """Encapsulates details about join constraints around validity windows."""

    window_start_dimension: TimeDimensionSpec
    window_end_dimension: TimeDimensionSpec


@dataclass(frozen=True)
class JoinDescription:
    """Describes how data from a node should be joined to data from another node."""

    join_node: DataflowPlanNode
    join_on_entity: Optional[EntityReference]
    join_type: SqlJoinType

    join_on_partition_dimensions: Tuple[PartitionDimensionJoinDescription, ...]
    join_on_partition_time_dimensions: Tuple[PartitionTimeDimensionJoinDescription, ...]

    validity_window: Optional[ValidityWindowJoinDescription] = None
    # The name of `join_on_entity` in `join_node`, if it's a different one. e.g. `user` when joining on `buyer`.
    join_node_entity: Optional[EntityReference] = None
    # Names in the query for elements of `join_node` after the join. e.g. `customer__country` for `order__customer__country`. The
    # output has both names.
    asked_names: Tuple[SpecToAlias, ...] = ()
    # An existence join filters the left rows without projecting right-hand columns.
    existence_filters: Tuple[WhereFilterSpec, ...] = field(default=(), repr=False)
    # Whether this is the value of a metric for each entity, e.g. for a filter by the number of tags of an order.
    is_metric: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:  # noqa: D105
        if self.join_type is SqlJoinType.SEMI:
            assert self.existence_filters and self.join_on_entity is None
        elif self.join_on_entity is None and self.join_type != SqlJoinType.CROSS_JOIN:
            raise RuntimeError("`join_on_entity` is required unless using CROSS JOIN.")

    @property
    def has_partition_further_along(self) -> bool:
        """Whether a row of `join_node` only matches if another table that is joined to it has a row in the right partition.

        e.g. if `join_node` has customers with their regions, and the region must be in the same partition as the left row.
        """
        return (
            any(join.node_to_join_dimension_spec.entity_links for join in self.join_on_partition_dimensions)
            or any(
                join.node_to_join_time_dimension_spec.entity_links for join in self.join_on_partition_time_dimensions
            )
            # The join can also be inside, e.g. from orders to the customers with their regions.
            or self.join_node.joins_by_later_partition
        )

    @property
    def partition_match_count(self) -> int:
        """How many semantic models all have to match because of a partition, or 0 if only the first one has to."""
        return len(self.join_node.joined_model_names) if self.has_partition_further_along else 0


@dataclass(frozen=True, eq=False)
class JoinOnEntitiesNode(DataflowPlanNode):
    """A node that joins data from other nodes via the entities in the inputs.

    Attributes:
        left_node: Node with standard output.
        join_targets: Other sources that should be joined to this node.
    """

    left_node: DataflowPlanNode
    join_targets: Tuple[JoinDescription, ...]

    @staticmethod
    def create(  # noqa: D102
        left_node: DataflowPlanNode,
        join_targets: Sequence[JoinDescription],
    ) -> JoinOnEntitiesNode:
        parent_nodes = [left_node] + [join_target.join_node for join_target in join_targets]
        return JoinOnEntitiesNode(
            parent_nodes=tuple(parent_nodes),
            left_node=left_node,
            join_targets=tuple(join_targets),
        )

    @classmethod
    def id_prefix(cls) -> IdPrefix:  # noqa: D102
        return StaticIdPrefix.DATAFLOW_NODE_JOIN_TO_STANDARD_OUTPUT_ID_PREFIX

    def accept(self, visitor: DataflowPlanNodeVisitor[VisitorOutputT]) -> VisitorOutputT:  # noqa: D102
        return visitor.visit_join_on_entities_node(self)

    @override
    @property
    def _input_semantic_models(self) -> Sequence[SemanticModelReference]:
        return tuple(
            model_reference
            for join_target in self.join_targets
            for filter_spec in join_target.existence_filters
            for exists_match in filter_spec.exists_matches
            for model_reference in exists_match.model_references
        )

    @override
    @property
    def joins_by_later_partition(self) -> bool:  # noqa: D102
        return super().joins_by_later_partition or any(
            join_target.has_partition_further_along for join_target in self.join_targets
        )

    @property
    def description(self) -> str:  # noqa: D102
        return """Join Standard Outputs"""

    @property
    def displayed_properties(self) -> Sequence[DisplayedProperty]:  # noqa: D102
        return tuple(super().displayed_properties) + tuple(
            DisplayedProperty(f"join{i}_for_node_id_{join_description.join_node.node_id}", join_description)
            for i, join_description in enumerate(self.join_targets)
        )

    def functionally_identical(self, other_node: DataflowPlanNode) -> bool:  # noqa: D102
        if not isinstance(other_node, self.__class__) or len(self.join_targets) != len(other_node.join_targets):
            return False

        for i in range(len(self.join_targets)):
            if (
                self.join_targets[i].join_type != other_node.join_targets[i].join_type
                or self.join_targets[i].existence_filters != other_node.join_targets[i].existence_filters
                or self.join_targets[i].join_on_entity != other_node.join_targets[i].join_on_entity
                or self.join_targets[i].join_node_entity != other_node.join_targets[i].join_node_entity
                or self.join_targets[i].join_on_partition_dimensions
                != other_node.join_targets[i].join_on_partition_dimensions
                or self.join_targets[i].join_on_partition_time_dimensions
                != other_node.join_targets[i].join_on_partition_time_dimensions
                or self.join_targets[i].validity_window != other_node.join_targets[i].validity_window
                or self.join_targets[i].is_metric != other_node.join_targets[i].is_metric
                or self.join_targets[i].asked_names != other_node.join_targets[i].asked_names
            ):
                return False
        return True

    def with_new_parents(self, new_parent_nodes: Sequence[DataflowPlanNode]) -> JoinOnEntitiesNode:  # noqa: D102
        assert len(new_parent_nodes) > 1
        new_left_node = new_parent_nodes[0]
        new_join_nodes = new_parent_nodes[1:]
        assert len(new_join_nodes) == len(self.join_targets)

        return JoinOnEntitiesNode.create(
            left_node=new_left_node,
            join_targets=[
                replace(old_join_target, join_node=new_join_nodes[i])
                for i, old_join_target in enumerate(self.join_targets)
            ],
        )
