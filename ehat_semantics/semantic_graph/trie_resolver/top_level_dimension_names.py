from __future__ import annotations

import logging

from ehat_semantics.model.semantics.linkable_element import LinkableElementType
from ehat_semantics.model.semantics.top_level_dimension_lookup import TopLevelDimensionLookup
from ehat_semantics.semantic_graph.trie_resolver.dunder_name_trie import DunderNameTrie, MutableDunderNameTrie
from ehat_semantics.toolkit.syntactic_sugar import ehat_first_item

logger = logging.getLogger(__name__)


def add_top_level_dimensions(trie: DunderNameTrie, lookup: TopLevelDimensionLookup) -> DunderNameTrie:
    """Return the trie with the names of the top-level dimensions that can be calculated, e.g. `order__order_kind`.

    That's the case if all inputs are available, e.g. `order__is_gift` and `order__status`. If one of them has multiple join
    paths, the same is true for the top-level dimension.
    """
    if not lookup.has_dimensions:
        return trie
    new_trie = trie.mutable_copy()
    _add_names(new_trie, lookup)
    return new_trie


def _add_names(trie: MutableDunderNameTrie, lookup: TopLevelDimensionLookup) -> None:
    for entity_name, entity_trie in trie.name_element_to_next_trie_dict.items():
        _add_names(entity_trie, lookup)
        name_to_descriptor = entity_trie.name_element_to_descriptor_dict
        ambiguous_name_to_descriptor = entity_trie.ambiguous_name_element_to_descriptor_dict
        for dimension in lookup.get_for_query_entity(entity_name):
            inputs = tuple(
                name_to_descriptor.get(input_name) or ambiguous_name_to_descriptor.get(input_name)
                for input_name in dimension.dimensions
            )
            descriptors = tuple(
                descriptor
                for descriptor in inputs
                if descriptor is not None and descriptor.element_type is LinkableElementType.DIMENSION
            )
            if len(descriptors) != len(inputs) or len(descriptors) == 0:
                continue
            merged_descriptor = ehat_first_item(descriptors)
            for descriptor in descriptors[1:]:
                merged_descriptor = merged_descriptor.merge(descriptor)
            is_clear = all(input_name in name_to_descriptor for input_name in dimension.dimensions)
            (name_to_descriptor if is_clear else ambiguous_name_to_descriptor)[dimension.name] = merged_descriptor
