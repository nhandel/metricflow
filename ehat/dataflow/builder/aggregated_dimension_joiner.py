from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Dict, Tuple

from ehat_semantics.errors.error_classes import MissingMetricError
from ehat_semantics.model.semantic_manifest_lookup import SemanticManifestLookup
from ehat_semantics.specs.entity_spec import EntitySpec
from ehat_semantics.specs.instance_spec import LinkableInstanceSpec
from ehat_semantics.specs.linkable_spec_set import LinkableSpecSet
from ehat_semantics.specs.spec_set import InstanceSpecSet

from ehat.dataflow.dataflow_plan import DataflowPlanNode
from ehat.dataflow.nodes.alias_specs import AliasSpecsNode, SpecToAlias
from ehat.dataflow.nodes.filter_elements import SelectorNode
from ehat.dataflow.nodes.join_aggregated_dimensions import AggregatedDimensionJoin, JoinAggregatedDimensionsNode
from ehat.plan_conversion.to_sql_plan.dataflow_to_subquery import DataflowNodeToSqlSubqueryVisitor
from ehat_semantic_interfaces.aggregated_dimensions import AggregatedDimension
from ehat_semantic_interfaces.protocols import Entity
from ehat_semantic_interfaces.references import EntityReference, SemanticModelElementReference, SemanticModelReference
from ehat_semantic_interfaces.type_enums import EntityType

logger = logging.getLogger(__name__)


class AggregatedDimensionJoiner:
    """Adds dimensions with a `measure` to the nodes that have the key of the entity, so that they can be used in joins.

    e.g. `is_gift` for each `order` is calculated from the tags. It's joined to the `order` of any table, such as items. No
    table with a row for each order is needed, and it doesn't matter if there is one.
    """

    def __init__(  # noqa: D107
        self,
        semantic_manifest_lookup: SemanticManifestLookup,
        node_data_set_resolver: DataflowNodeToSqlSubqueryVisitor,
    ) -> None:
        self._semantic_model_lookup = semantic_manifest_lookup.semantic_model_lookup
        self._aggregated_dimension_lookup = semantic_manifest_lookup.aggregated_dimension_lookup
        self._top_level_dimension_lookup = semantic_manifest_lookup.top_level_dimension_lookup
        self._node_data_set_resolver = node_data_set_resolver

    def select_specs(self, linkable_specs: LinkableSpecSet) -> Tuple[LinkableInstanceSpec, ...]:
        """Return the specs of dimensions with a `measure`, e.g. `item__order__is_gift`."""
        return tuple(
            spec
            for spec in (*linkable_specs.dimension_specs, *linkable_specs.time_dimension_specs)
            if self._aggregated_dimension_lookup.find_for_spec(spec) is not None
        )

    def join_to_left_nodes(
        self, nodes: Sequence[DataflowPlanNode], specs: Sequence[LinkableInstanceSpec]
    ) -> Sequence[DataflowPlanNode]:
        """Add the dimensions of entities in the same row, e.g. `order__is_gift` to items."""
        return tuple(self._join(node, tuple(spec for spec in specs if len(spec.entity_links) == 1)) for node in nodes)

    def join_to_right_nodes(
        self, nodes: Sequence[DataflowPlanNode], specs: Sequence[LinkableInstanceSpec]
    ) -> Sequence[DataflowPlanNode]:
        """Add the dimensions that need another table first, e.g. `order__customer__first_order_at` to orders."""
        return tuple(
            self._join(
                node,
                tuple(
                    spec
                    for spec in specs
                    if len(spec.entity_links) > 1 and self._can_be_joined_on(node, spec.entity_links[-2])
                ),
            )
            for node in nodes
        )

    def add_row_markers(
        self, nodes: Sequence[DataflowPlanNode], specs: Sequence[LinkableInstanceSpec]
    ) -> Tuple[Sequence[DataflowPlanNode], Sequence[EntitySpec]]:
        """For a query without a metric, return the nodes and a spec for each entity that has one of the dimensions.

        The specs are for dimensions with a `measure`, or for top-level dimensions.

        e.g. for `order__is_gift`, the spec is `order__ehat__row_of_order`. Only the table with a row for each order has it, so the
        query reads that table and lists its orders. The values are added after the joins, see `create_joins`. Before that, it
        isn't known which order a row has, as an item can have one that isn't in `orders`.

        With a metric, its rows are the ones that get the values. Otherwise, it's not known which orders to use if there isn't
        exactly one table for them, so that's an error.
        """
        entity_to_node: Dict[EntityReference, DataflowPlanNode] = {}
        node_to_marked_node: Dict[DataflowPlanNode, DataflowPlanNode] = {}
        role_to_node: Dict[EntityReference, DataflowPlanNode] = {}
        marker_specs: Dict[EntitySpec, None] = {}
        for spec in specs:
            # Without a metric, no other table has to be joined to get to the key.
            (entity_link,) = spec.entity_links
            entity_reference = EntityReference(self._get_entity_name(spec))
            # This has the name of the entity, so that it's never the key of something else in the same table.
            marker_name = f"ehat__row_of_{entity_reference.element_name}"
            marker_spec = EntitySpec(marker_name, (entity_link,))
            if marker_spec in marker_specs:
                continue
            marker_specs[marker_spec] = None
            if entity_reference not in entity_to_node:
                entity_to_node[entity_reference] = self._find_primary_node(
                    nodes, entity_reference, f"{entity_link.element_name}__{spec.element_name}"
                )
            node = entity_to_node[entity_reference]
            key_spec = EntitySpec.create_from_reference(entity_reference)
            node_to_marked_node[node] = AliasSpecsNode.create(
                node,
                tuple(
                    SpecToAlias(input_spec=key_spec, output_spec=output_spec)
                    for output_spec in (
                        key_spec,
                        EntitySpec(marker_name, ()),
                        EntitySpec(marker_name, (entity_reference,)),
                    )
                ),
            )
            if entity_link != entity_reference:
                # The customers are also the ones to list for a role such as `payer`, if nothing else is in the query.
                role_to_node[entity_link] = AliasSpecsNode.create(
                    SelectorNode.create(node, InstanceSpecSet.create_from_specs((key_spec,))),
                    (
                        SpecToAlias(input_spec=key_spec, output_spec=EntitySpec.create_from_reference(entity_link)),
                        SpecToAlias(input_spec=key_spec, output_spec=marker_spec),
                    ),
                )
        return (
            (*(node_to_marked_node.get(node, node) for node in nodes), *role_to_node.values()),
            tuple(marker_specs),
        )

    def _find_primary_node(
        self, nodes: Sequence[DataflowPlanNode], entity_reference: EntityReference, dimension_name: str
    ) -> DataflowPlanNode:
        model_name_to_node = {
            model_reference.semantic_model_name: node
            for node in nodes
            for model_reference, entity in self._get_entities(node)
            if entity.type is EntityType.PRIMARY and entity.reference == entity_reference
        }
        if len(model_name_to_node) != 1:
            found = (
                "there are several: " + ", ".join(f"`{name}`" for name in sorted(model_name_to_node))
                if model_name_to_node
                else "there is none"
            )
            entity_name = entity_reference.element_name
            raise MissingMetricError(
                f"`{dimension_name}` is calculated for each `{entity_name}`. Without a metric, this needs exactly one semantic "
                f"model with `{entity_name}` as the primary entity, to know which ones to list, but {found}. Add a metric to "
                f"the query.",
                dimension_name=dimension_name,
            )
        (node,) = model_name_to_node.values()
        return node

    def create_joins(self, specs: Sequence[LinkableInstanceSpec]) -> Sequence[AggregatedDimensionJoin]:
        """Return the joins that add the dimensions to rows with the key of the entity."""
        joins: Dict[AggregatedDimensionJoin, None] = {}
        for spec in specs:
            aggregated_dimension = self._get_aggregated_dimension(spec)
            element_reference = SemanticModelElementReference(
                aggregated_dimension.semantic_model.name, aggregated_dimension.dimension.name
            )
            joins[AggregatedDimensionJoin(spec.entity_links[-1], element_reference)] = None
        return tuple(joins)

    def _get_entity_name(self, spec: LinkableInstanceSpec) -> str:
        """Return the entity that the dimension belongs to, e.g. `customer` if the spec has the role `payer`."""
        top_level_dimension = self._top_level_dimension_lookup.find_for_spec(spec)
        if top_level_dimension is not None:
            return top_level_dimension.entity
        return self._get_aggregated_dimension(spec).entity.name

    def _get_aggregated_dimension(self, spec: LinkableInstanceSpec) -> AggregatedDimension:
        aggregated_dimension = self._aggregated_dimension_lookup.find_for_spec(spec)
        assert aggregated_dimension is not None, f"{spec} isn't for a dimension with a measure"
        return aggregated_dimension

    def create_no_join_error(self, specs: Sequence[LinkableInstanceSpec]) -> MissingMetricError:
        """The error for a query without a metric, if there's no way to get everything."""
        name_to_description: Dict[str, str] = {}
        for spec in specs:
            aggregated_dimension = self._aggregated_dimension_lookup.find_for_spec(spec)
            name = "__".join((*(link.element_name for link in spec.entity_links), spec.element_name))
            name_to_description[name] = f"`{name}`" + (
                f" (calculated from `{aggregated_dimension.semantic_model.name}`)" if aggregated_dimension else ""
            )
        return MissingMetricError(
            f"There is no way to get {', '.join(name_to_description.values())} together with the rest of the query without a "
            f"metric. Add a metric to the query.",
            dimension_name=next(iter(name_to_description)) if len(name_to_description) == 1 else None,
        )

    def _join(self, node: DataflowPlanNode, specs: Sequence[LinkableInstanceSpec]) -> DataflowPlanNode:
        entity_references = {entity.reference for _, entity in self._get_entities(node)} if specs else set()
        joins = self.create_joins(tuple(spec for spec in specs if spec.entity_links[-1] in entity_references))
        return JoinAggregatedDimensionsNode.create(node, joins) if joins else node

    def _can_be_joined_on(self, node: DataflowPlanNode, entity_reference: EntityReference) -> bool:
        joined_references = self._semantic_model_lookup.get_joined_entity_references(entity_reference)
        return any(
            entity.type is not EntityType.FOREIGN and entity.reference in joined_references
            for _, entity in self._get_entities(node)
        )

    def _get_entities(self, node: DataflowPlanNode) -> Sequence[Tuple[SemanticModelReference, Entity]]:
        """Return the entities of the table in the node, and not those of tables that were joined to it."""
        entities = []
        for instance in self._node_data_set_resolver.get_output_data_set(node).instance_set.entity_instances:
            if len(instance.spec.entity_links) > 0:
                continue
            (element,) = instance.defined_from
            entity = self._semantic_model_lookup.get_entity_in_semantic_model(element)
            assert entity is not None, f"{element} isn't in the semantic manifest"
            entities.append((element.semantic_model_reference, entity))
        return entities
