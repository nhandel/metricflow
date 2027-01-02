from __future__ import annotations

import logging

from ehat_semantic_interfaces.enum_extension import assert_values_exhausted
from ehat_semantic_interfaces.protocols.entity import Entity
from ehat_semantic_interfaces.protocols.semantic_model import SemanticModel
from ehat_semantic_interfaces.type_enums import EntityType

logger = logging.getLogger(__name__)

# The number of semantic models that can be joined, one after the other, to get to an element.
MAX_JOIN_HOPS = 3


def is_valid_entity_join(
    left_model: SemanticModel, left_entity: Entity, right_model: SemanticModel, right_entity: Entity
) -> bool:
    """Return whether the semantic models can be joined by the given entities without repeating rows of the left one."""
    if left_model.has_validity_dimensions and right_model.has_validity_dimensions:
        # We cannot join two semantic models with validity dimensions due to concerns with unexpected fanout
        # due to the key structure of these semantic models. Applying multi-stage validity window filters can
        # also lead to unexpected removal of interim join keys. Note this will need to be updated if we enable
        # simple-metric inputs in such semantic models, since those will need to be converted to a different type of semantic model
        # to support measure computation.
        return False

    right_entity_type = right_entity.type
    if right_entity_type is EntityType.FOREIGN:
        return False
    elif right_entity_type is EntityType.PRIMARY or right_entity_type is EntityType.UNIQUE:
        return True
    elif right_entity_type is EntityType.NATURAL:
        # Without validity dimensions, there is no way to refine this to a single row per key. Natural -> Natural joins are
        # not allowed due to hidden fanout or missing value concerns with multiple validity windows in play.
        return right_model.has_validity_dimensions and left_entity.type is not EntityType.NATURAL
    else:
        assert_values_exhausted(right_entity_type)
