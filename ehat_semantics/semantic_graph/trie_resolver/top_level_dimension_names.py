from __future__ import annotations

import logging
from dataclasses import replace
from typing import Optional

from ehat_semantics.model.linkable_element_property import GroupByItemProperty
from ehat_semantics.model.semantics.element_filter import GroupByItemSetFilter
from ehat_semantics.model.semantics.linkable_element import LinkableElementType
from ehat_semantics.model.semantics.top_level_dimension_lookup import TopLevelDimensionLookup
from ehat_semantics.semantic_graph.trie_resolver.dunder_name_trie import DunderNameTrie, MutableDunderNameTrie
from ehat_semantics.toolkit.syntactic_sugar import ehat_first_item

logger = logging.getLogger(__name__)


def add_top_level_dimensions(trie: DunderNameTrie, lookup: TopLevelDimensionLookup) -> DunderNameTrie:
    """Return the trie with the names of the top-level dimensions that can be calculated, e.g. `order__order_kind`.

    That's the case if all input dimensions are available, e.g. `order__is_gift` and `order__status`. If one of them has multiple
    join paths, the same is true for the top-level dimension. See `add_dimensions_from_metrics` if there are only metrics.
    """
    if not lookup.has_dimensions:
        return trie
    new_trie = trie.mutable_copy()
    _add_names(new_trie, lookup)
    return new_trie


def add_dimensions_from_metrics(
    trie: DunderNameTrie,
    key_trie: DunderNameTrie,
    lookup: TopLevelDimensionLookup,
    set_filter: Optional[GroupByItemSetFilter],
) -> DunderNameTrie:
    """Return the trie with the names of the top-level dimensions that only use metrics, e.g. `customer__customer_group`.

    Those only need the key of the entity, which is in `key_trie`. e.g. `customer` in orders, also if no semantic model has a row
    for each customer.
    """
    new_trie = trie.mutable_copy()
    for key_items, is_clear in ((key_trie.name_items(), True), (key_trie.ambiguous_name_items(), False)):
        for key_name, key_descriptor in key_items:
            # In orders, `order__customer` is another name for `customer`, and only the short one has dimensions.
            if key_descriptor.element_type is not LinkableElementType.ENTITY or (
                len(key_name) > 1 and GroupByItemProperty.LOCAL in key_descriptor.element_properties
            ):
                continue
            descriptor = replace(
                key_descriptor,
                element_type=LinkableElementType.DIMENSION,
                element_properties=(
                    GroupByItemProperty.JOINED,
                    *((GroupByItemProperty.MULTI_HOP,) if len(key_name) > 1 else ()),
                ),
            )
            for dimension in lookup.get_for_query_entity(key_name[-1]):
                # e.g. `buyer__customer` is another name for the `buyer`.
                is_other_name = (
                    len(key_name) > 1
                    and key_name[-1] == dimension.entity
                    and dimension in lookup.get_for_query_entity(key_name[-2])
                )
                is_allowed = set_filter is None or set_filter.allow(dimension.name, descriptor.element_properties)
                if len(dimension.dimensions) > 0 or is_other_name or not is_allowed:
                    continue
                entity_trie = new_trie
                for name_element in key_name:
                    entity_trie = entity_trie.name_element_to_next_trie_dict.setdefault(
                        name_element, MutableDunderNameTrie()
                    )
                (
                    entity_trie.name_element_to_descriptor_dict
                    if is_clear
                    else entity_trie.ambiguous_name_element_to_descriptor_dict
                )[dimension.name] = descriptor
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
