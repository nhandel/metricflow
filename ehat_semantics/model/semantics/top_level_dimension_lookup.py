from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import AbstractSet, Optional, Tuple

from ehat_semantics.specs.instance_spec import LinkableInstanceSpec

from ehat_semantic_interfaces.protocols import SemanticManifest, TopLevelDimension
from ehat_semantic_interfaces.references import EntityReference

logger = logging.getLogger(__name__)


class TopLevelDimensionLookup:
    """Finds the dimensions that are calculated from other dimensions and metrics, e.g. `order_kind` of an `order`."""

    def __init__(self, semantic_manifest: SemanticManifest) -> None:  # noqa: D107
        entity_name_to_query_names: defaultdict[str, set[str]] = defaultdict(set)
        roles = {
            entity.role for semantic_model in semantic_manifest.semantic_models for entity in semantic_model.entities
        }
        for semantic_model in semantic_manifest.semantic_models:
            for entity in semantic_model.entities:
                entity_name_to_query_names[entity.name].add(entity.reference.element_name)
        query_name_to_dimensions: defaultdict[str, list[TopLevelDimension]] = defaultdict(list)
        for dimension in semantic_manifest.dimensions:
            query_names = set(entity_name_to_query_names[dimension.entity])
            # The entity's own name also works if there are only roles, and one of them is the default for it. But if it's a role
            # as well, that can be of another entity, e.g. a `location` with the role `store`.
            if dimension.entity not in roles:
                query_names.add(dimension.entity)
            for query_name in sorted(query_names):
                query_name_to_dimensions[query_name].append(dimension)
        self._query_name_to_dimensions: Mapping[str, Sequence[TopLevelDimension]] = dict(query_name_to_dimensions)
        self._entity_name_to_query_names: Mapping[str, AbstractSet[str]] = dict(entity_name_to_query_names)
        self._dimensions = semantic_manifest.dimensions

    @property
    def has_dimensions(self) -> bool:
        """Return whether the manifest has a top-level dimension."""
        return len(self._dimensions) > 0

    @property
    def has_dimensions_from_metrics(self) -> bool:
        """Return whether there is a dimension that only uses metrics, so that the key of the entity is enough for it."""
        return any(len(dimension.dimensions) == 0 for dimension in self._dimensions)

    def get_for_query_entity(self, query_name: str) -> Sequence[TopLevelDimension]:
        """Return the dimensions for the name of an entity in queries, which can be a role. e.g. `first_order`."""
        return self._query_name_to_dimensions.get(query_name, ())

    def get_query_entities(self, dimension: TopLevelDimension) -> Tuple[EntityReference, ...]:
        """Return the entities that have the dimension in queries, e.g. `order` and the role `first_order`.

        These are only names that a semantic model has.
        """
        query_names = self._entity_name_to_query_names.get(dimension.entity, frozenset())
        return tuple(EntityReference(query_name) for query_name in sorted(query_names))

    def find_for_spec(self, spec: LinkableInstanceSpec) -> Optional[TopLevelDimension]:
        """Return the definition, e.g. for `item__order__order_kind`. It's `None` if it's another kind of item."""
        if len(spec.entity_links) == 0:
            return None
        for dimension in self.get_for_query_entity(spec.entity_links[-1].element_name):
            if dimension.name == spec.element_name:
                return dimension
        return None
