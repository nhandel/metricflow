"""Helpers for dimensions with a `measure`, which are calculated from many rows."""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from ehat_semantic_interfaces.protocols import Dimension, Entity, Measure, SemanticModel, TopLevelDimension
from ehat_semantic_interfaces.type_enums import AggregationType, EntityType

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AggregatedDimension:
    """A dimension with a `measure`, e.g. `is_gift` for each `order`, which is calculated from the tags.

    It belongs to the entity and not to a semantic model, so it can be used in every table that has the key of an order.
    """

    # The foreign entity in `semantic_model`. In queries, every entity with the same `name` has the dimension, whatever its role.
    entity: Entity
    # Has the rows that the value is calculated from.
    semantic_model: SemanticModel
    dimension: Dimension
    measure: Measure


def find_aggregated_dimensions(semantic_models: Sequence[SemanticModel]) -> Tuple[AggregatedDimension, ...]:
    """Return all dimensions with a `measure`. If that or the `entity` isn't valid, they're left out.

    See `AggregatedDimensionRule`.
    """
    return tuple(
        AggregatedDimension(entity=entity, semantic_model=semantic_model, dimension=dimension, measure=measure)
        for semantic_model in semantic_models
        for dimension in semantic_model.dimensions
        if (measure := find_measure(semantic_model, dimension.measure)) is not None
        and (entity := find_foreign_entity(semantic_model, dimension.entity)) is not None
    )


def find_entities_without_need_for_model(
    semantic_models: Sequence[SemanticModel], top_level_dimensions: Sequence[TopLevelDimension]
) -> FrozenSet[str]:
    """Return the names of entities with a dimension that only needs a key, e.g. `store` if no semantic model has the stores.

    That's a dimension with a `measure`, or a top-level dimension that only uses metrics.
    """
    return frozenset(
        (
            *(aggregated_dimension.entity.name for aggregated_dimension in find_aggregated_dimensions(semantic_models)),
            *(dimension.entity for dimension in top_level_dimensions if len(dimension.dimensions) == 0),
        )
    )


def find_dimensions_of_entities(
    semantic_models: Sequence[SemanticModel],
) -> Mapping[Tuple[str, str], Sequence[Tuple[SemanticModel, Dimension]]]:
    """Return the dimensions by the names of their entity and the dimension, e.g. `(order, status)`.

    These are the values in the rows of a semantic model. `find_aggregated_dimensions` has the ones that are calculated.
    """
    names_to_dimensions: Dict[Tuple[str, str], List[Tuple[SemanticModel, Dimension]]] = defaultdict(list)
    for semantic_model in semantic_models:
        # A foreign entity isn't in the names of the semantic model's own dimensions, and only those can have a role.
        entity_names = {entity.name for entity in semantic_model.entities if entity.type is not EntityType.FOREIGN}
        if semantic_model.primary_entity is not None:
            entity_names.add(semantic_model.primary_entity)
        for dimension in semantic_model.dimensions:
            if dimension.measure is None:
                for entity_name in sorted(entity_names):
                    names_to_dimensions[(entity_name, dimension.name)].append((semantic_model, dimension))
    return names_to_dimensions


def find_measure(semantic_model: SemanticModel, measure_name: Optional[str]) -> Optional[Measure]:
    """Return the measure of the semantic model with this name. As in other names, the case doesn't matter."""
    for measure in semantic_model.measures:
        # The validation also runs before `LowerCaseNamesRule`.
        if measure_name is not None and measure.name == measure_name.lower():
            return measure
    return None


def find_foreign_entity(semantic_model: SemanticModel, entity_name: Optional[str]) -> Optional[Entity]:
    """Return the foreign entity with this name in queries, which is the role if it has one."""
    for entity in semantic_model.entities:
        if (
            entity_name is not None
            and entity.type is EntityType.FOREIGN
            and entity.reference.element_name == entity_name.lower()
        ):
            return entity
    return None


def find_row_key(semantic_model: SemanticModel) -> Optional[Entity]:
    """Return an entity that is different for each row, or None if the semantic model doesn't have one."""
    for entity_type in (EntityType.PRIMARY, EntityType.UNIQUE):
        for entity in semantic_model.entities:
            if entity.type is entity_type:
                return entity
    return None


def find_problem_with_row_key(agg: AggregationType, semantic_model: SemanticModel) -> Optional[str]:
    """Return what `min_by` or `max_by` needs from the semantic model, or None if it's there."""
    if not agg.uses_one_row or find_row_key(semantic_model) is not None:
        return None
    return (
        f"`{agg.value}` needs a primary or unique entity with a column in semantic model `{semantic_model.name}`, so that "
        "it's always the same row if several have the same `order_by`."
    )


def find_reason_for_many_versions(semantic_model: SemanticModel) -> Optional[str]:
    """Say why the rows that belong to an entity depend on a date or a partition, and not only on the entity."""
    if semantic_model.has_validity_dimensions:
        return "has rows that are only valid for a period"
    if any(dimension.is_partition for dimension in semantic_model.dimensions):
        return "has partitions"
    return None
