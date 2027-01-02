from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import replace

from ehat_semantics.model.linkable_element_property import GroupByItemProperty
from ehat_semantics.model.semantics.collection_lookup import Collection, CollectionField, CollectionLookup
from ehat_semantics.model.semantics.linkable_element_set_base import AnnotatedSpec
from ehat_semantics.specs.dimension_spec import DimensionSpec
from ehat_semantics.specs.each_group_by import EachGroupBy
from ehat_semantics.specs.entity_spec import EntitySpec
from ehat_semantics.specs.where_filter.exists_match import ExistsMatch
from ehat_semantics.sql.field_condition import FieldConditionError, parse_field_condition

from ehat_semantic_interfaces.call_parameter_sets import (
    EachCallParameterSet,
    ExistsCallParameterSet,
    InvalidExistsException,
)
from ehat_semantic_interfaces.references import EntityReference

logger = logging.getLogger(__name__)


class ExistsResolver:
    """Resolves `EXISTS(order__tags WHERE ...)` to the model and fields that it needs.

    Also resolves `EACH(order__tags.tag_name WHERE ...)` in a group-by, which uses the same rows.
    """

    def __init__(self, collection_lookup: CollectionLookup) -> None:  # noqa: D107
        self._collection_lookup = collection_lookup

    def resolve(self, call: ExistsCallParameterSet, entity: AnnotatedSpec) -> ExistsMatch:
        """Resolve the call, given the group-by item of the entity that it starts with."""
        collection = self._find_collection("EXISTS", call, self._collection_lookup.get_collections(entity))
        return self._create_match(call.text, "EXISTS", call, self._create_row_entity(entity), collection)

    def resolve_each(self, call: EachCallParameterSet, column_name: str, entity: AnnotatedSpec) -> EachGroupBy:
        """Resolve the call, given the column for it and the group-by item of the entity that it starts with."""
        collection = self._find_each_collection(call, entity)
        field = self._find_each_field(call, collection)
        rows = self._create_match(call.text, "EACH", call.rows, self.get_each_entity(entity), collection)
        return EachGroupBy(
            specs=(DimensionSpec(element_name=column_name, entity_links=()),),
            field_names=(field.name,),
            rows=replace(rows, fields=tuple(dict.fromkeys((field, *rows.fields)))),
        )

    def get_each_entity(self, entity: AnnotatedSpec) -> EntitySpec:
        """Return the entity that the rows are for, which is the same for all names of a local entity.

        e.g. for a metric of the orders, `order__customer` is the same as `customer`, so both are about the same visits.
        """
        row_entity = self._create_row_entity(entity)
        if GroupByItemProperty.LOCAL in entity.property_set and GroupByItemProperty.JOINED not in entity.property_set:
            return EntitySpec.create_from_reference(row_entity.reference)
        return row_entity

    def _find_each_collection(self, call: EachCallParameterSet, entity: AnnotatedSpec) -> Collection:
        return self._find_collection("EACH", call.rows, self._collection_lookup.get_collections(entity))

    def _find_each_field(
        self, call: EachCallParameterSet, collection: Collection, allow_date: bool = False
    ) -> CollectionField:
        """Return the field that has the groups."""
        fields = self._find_fields(call.text, collection, (call.field_name,))
        if len(fields) == 0 or (self._collection_lookup.is_date(fields[0]) and not allow_date):
            problem = (
                f"`{call.rows.path}` has no `{call.field_name}`."
                if len(fields) == 0
                else "EACH can't group by a date yet."
            )
            names = ", ".join(field.name for field in self._collection_lookup.get_each_fields(collection))
            raise InvalidExistsException(f"{problem} The fields for EACH({call.rows.path}. ...) are: {names}.")
        return fields[0]

    def has_one_row(self, call: EachCallParameterSet, entity: AnnotatedSpec) -> bool:
        """See `CollectionLookup.has_one_row`."""
        return self._collection_lookup.has_one_row(self._find_each_collection(call, entity), entity)

    def get_normal_name(self, call: EachCallParameterSet, entity: AnnotatedSpec) -> str:
        """Return the name of the field in a group-by without `EACH`, e.g. `tag__tag_name`."""
        collection = self._find_each_collection(call, entity)
        field = self._find_each_field(call, collection, allow_date=True)
        return self._collection_lookup.get_group_by_name(collection, field)

    @staticmethod
    def _create_row_entity(entity: AnnotatedSpec) -> EntitySpec:
        return EntitySpec(
            element_name=entity.element_name,
            entity_links=tuple(EntityReference(name) for name in entity.entity_link_names),
        )

    @staticmethod
    def _find_collection(keyword: str, call: ExistsCallParameterSet, collections: Sequence[Collection]) -> Collection:
        path = call.path
        matching_collections = tuple(
            collection for collection in collections if collection.name == call.collection_name
        )
        if len(matching_collections) == 0:
            entity_path = path.removesuffix(call.collection_name)
            names = ", ".join(dict.fromkeys(f"`{entity_path}{collection.name}`" for collection in collections))
            raise InvalidExistsException(
                f"There is no `{path}`. "
                + (
                    f"{keyword} can be used with {names}."
                    if names
                    else f"`{call.entity.entity_reference.element_name}` has nothing for {keyword}."
                )
            )
        if len(matching_collections) > 1:
            links = " and ".join(
                f"`{collection.entity_reference.element_name}` in `{collection.model_reference.semantic_model_name}`"
                for collection in matching_collections
            )
            raise InvalidExistsException(
                f"`{path}` isn't clear, as it's the name for {links}. Give the entities a different `related_name`."
            )
        (collection,) = matching_collections
        if collection.unsupported_reason is not None:
            raise InvalidExistsException(
                f"{keyword} can't be used with `{path}`, as semantic model "
                f"`{collection.model_reference.semantic_model_name}` {collection.unsupported_reason}."
            )
        return collection

    @staticmethod
    def _find_fields(written: str, collection: Collection, field_names: Sequence[str]) -> Sequence[CollectionField]:
        """Return the fields with these names. `written` is the call in the query, for the message."""
        fields: list[CollectionField] = []
        for field_name in field_names:
            matching_fields = tuple(field for field in collection.fields if field.name == field_name)
            if len(matching_fields) > 1:
                model_names = " and ".join(
                    f"`{field.model_reference.semantic_model_name}`" for field in matching_fields
                )
                raise InvalidExistsException(
                    f"In {written}: `{field_name}` isn't clear, as it's defined in {model_names}."
                )
            fields.extend(matching_fields)
        return fields

    def _create_match(
        self, written: str, keyword: str, call: ExistsCallParameterSet, row_entity: EntitySpec, collection: Collection
    ) -> ExistsMatch:
        condition_sql = None
        fields: Sequence[CollectionField] = ()
        if call.condition is not None:
            try:
                condition = parse_field_condition(call.condition, collection.field_names)
            except FieldConditionError as e:
                raise InvalidExistsException(
                    f"In {written}: {e}\n"
                    f"The fields of `{call.path}` are: {', '.join(collection.field_names)}.\n"
                    f"Conditions on anything else go outside of {keyword}."
                ) from e
            condition_sql = condition.sql
            fields = self._find_fields(written, collection, condition.field_names)

        return ExistsMatch(
            row_entity=row_entity,
            model_reference=collection.model_reference,
            entity_reference=collection.entity_reference,
            fields=tuple(fields),
            condition_sql=condition_sql,
        )
