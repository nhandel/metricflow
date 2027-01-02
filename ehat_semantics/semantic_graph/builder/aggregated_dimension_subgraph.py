from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterable

from ehat_semantics.semantic_graph.attribute_resolution.attribute_recipe_step import (
    AttributeRecipeStep,
)
from ehat_semantics.semantic_graph.builder.subgraph_generator import (
    SemanticSubgraphGenerator,
)
from ehat_semantics.semantic_graph.edges.sg_edges import (
    EntityAttributeEdge,
    EntityRelationshipEdge,
    JoinToModelEdge,
)
from ehat_semantics.semantic_graph.model_id import SemanticModelId
from ehat_semantics.semantic_graph.nodes.attribute_nodes import CategoricalDimensionAttributeNode
from ehat_semantics.semantic_graph.nodes.entity_nodes import (
    AggregatedRowsNode,
    JoinedModelNode,
    LocalModelNode,
    TimeDimensionNode,
    TimeNode,
)
from ehat_semantics.semantic_graph.sg_interfaces import SemanticGraphEdge
from typing_extensions import override

from ehat_semantic_interfaces.aggregated_dimensions import find_aggregated_dimensions
from ehat_semantic_interfaces.enum_extension import assert_values_exhausted
from ehat_semantic_interfaces.protocols import Dimension
from ehat_semantic_interfaces.type_enums import DimensionType

logger = logging.getLogger(__name__)


class AggregatedDimensionSubgraphGenerator(SemanticSubgraphGenerator):
    """Generator that adds edges for dimensions that are calculated from many rows, e.g. `is_gift` from the tags of an order.

    Every semantic model that has the key of an order leads to them, so this doesn't need one for the orders:

        LocalModel(items) -> AggregatedRows(tags.order) -> CategoricalDimension(is_gift)
    """

    @override
    def add_edges_for_manifest(self, edge_list: list[SemanticGraphEdge]) -> None:
        # A semantic model can have several of the dimensions for the same entity, and those have the same nodes.
        entity_and_model_to_dimensions: defaultdict[tuple[str, SemanticModelId], list[Dimension]] = defaultdict(list)
        for aggregated_dimension in find_aggregated_dimensions(self._manifest_object_lookup.semantic_models):
            rows_model_id = SemanticModelId.get_instance(aggregated_dimension.semantic_model.name)
            entity_and_model_to_dimensions[(aggregated_dimension.entity.name, rows_model_id)].append(
                aggregated_dimension.dimension
            )
        for (entity_name, rows_model_id), dimensions in entity_and_model_to_dimensions.items():
            for rows_node in self._add_edges_to_rows(entity_name, rows_model_id, edge_list):
                for dimension in dimensions:
                    self._add_edge_to_dimension(rows_node, dimension, edge_list)

        time_dimension_names = dict.fromkeys(
            dimension.name
            for dimensions in entity_and_model_to_dimensions.values()
            for dimension in dimensions
            if dimension.type is DimensionType.TIME
        )
        for dimension_name in time_dimension_names:
            edge_list.append(
                EntityRelationshipEdge.create(
                    tail_node=TimeDimensionNode.get_instance(dimension_name), head_node=TimeNode.get_instance()
                )
            )

    def _add_edges_to_rows(
        self, entity_name: str, rows_model_id: SemanticModelId, edge_list: list[SemanticGraphEdge]
    ) -> Iterable[AggregatedRowsNode]:
        """Add the edges from every semantic model that has the entity, and return the nodes that they lead to.

        There is a node for each name of the entity, e.g. `customer` and the role `payer`.
        """
        models_and_names = tuple(
            (SemanticModelId.get_instance(semantic_model.name), entity.reference.element_name)
            for semantic_model in self._manifest_object_lookup.semantic_models
            for entity in semantic_model.entities
            if entity.name == entity_name
        )
        roles = tuple(sorted({name for _, name in models_and_names if name != entity_name}))
        rows_nodes: dict[AggregatedRowsNode, None] = {}
        for left_model_id, link_name in models_and_names:
            rows_node = AggregatedRowsNode.get_instance(
                entity_name=link_name, model_id=rows_model_id, roles=roles if link_name == entity_name else ()
            )
            rows_nodes[rows_node] = None
            for left_node in (LocalModelNode.get_instance(left_model_id), JoinedModelNode.get_instance(left_model_id)):
                edge_list.append(
                    JoinToModelEdge.create(
                        tail_node=left_node,
                        head_node=rows_node,
                        right_model_id=rows_model_id,
                        # As with a role, it's not the same row if it's the same semantic model. e.g. for an order, the date
                        # of the customer's first order.
                        joined_by_role=True,
                        # Such a semantic model can't have a `measure` for a dimension, see `AggregatedDimensionRule`.
                        is_history=False,
                    )
                )
        return rows_nodes

    def _add_edge_to_dimension(
        self, rows_node: AggregatedRowsNode, dimension: Dimension, edge_list: list[SemanticGraphEdge]
    ) -> None:
        if dimension.type is DimensionType.CATEGORICAL:
            edge_list.append(
                EntityAttributeEdge.create(
                    tail_node=rows_node, head_node=CategoricalDimensionAttributeNode.get_instance(dimension.name)
                )
            )
        elif dimension.type is DimensionType.TIME:
            model_lookup = self._manifest_object_lookup.model_id_to_lookup[rows_node.model_id]
            edge_list.append(
                EntityRelationshipEdge.create(
                    tail_node=rows_node,
                    head_node=TimeDimensionNode.get_instance(dimension.name),
                    recipe_update=AttributeRecipeStep(
                        set_source_time_grain=model_lookup.time_dimension_name_to_grain[dimension.name]
                    ),
                )
            )
        else:
            assert_values_exhausted(dimension.type)
