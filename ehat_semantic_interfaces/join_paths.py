from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

from ehat_semantic_interfaces.aggregated_dimensions import (
    find_aggregated_dimensions,
    find_entities_without_need_for_model,
)
from ehat_semantic_interfaces.entity_joins import MAX_JOIN_HOPS, is_valid_entity_join
from ehat_semantic_interfaces.protocols.entity import Entity
from ehat_semantic_interfaces.protocols.semantic_model import SemanticModel
from ehat_semantic_interfaces.protocols.top_level_dimension import TopLevelDimension
from ehat_semantic_interfaces.type_enums import EntityType

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class JoinedModels:
    """The names of semantic models that are joined one after the other, e.g. `(events, orders, customers)`."""

    model_names: Tuple[str, ...]
    # The ones that were joined through a role. That's another row, so those can be joined again.
    model_names_with_role: FrozenSet[str] = frozenset()


@dataclass(frozen=True)
class JoinPlace:
    """Where the next entity of a join path is looked up.

    That's the semantic model of a metric, or all semantic models that can be joined by the same entity. Those have the same
    path, so a query can't tell them apart.
    """

    # How to get to each semantic model at this place.
    joined_models: Tuple[JoinedModels, ...]
    # The `name` of the entity that the semantic models were joined by. It's the same row, so it doesn't lead anywhere else.
    joined_entity_name: Optional[str] = None
    # The entities in the name so far, e.g. `{order, customer}`. An entity is never twice in a name.
    entity_names: FrozenSet[str] = frozenset()

    @staticmethod
    def for_model(model_name: str) -> JoinPlace:
        """Return the place without any joins."""
        return JoinPlace(joined_models=(JoinedModels((model_name,)),))

    @property
    def model_names(self) -> Tuple[str, ...]:
        """The semantic models at this place."""
        return tuple(sorted({joined_models.model_names[-1] for joined_models in self.joined_models}))


@dataclass(frozen=True)
class EntityPath:
    """The full path for the name of an entity. e.g. `(order, customer)` for `customer` in `events`."""

    entity_names: Tuple[str, ...]
    # Where the last entity is.
    place: JoinPlace


@dataclass(frozen=True)
class JoinPathWalk:
    """The default way to an entity, as far as it goes."""

    # All entities of the path if it's complete, e.g. `(order, customer)`. Otherwise, the ones before it ended.
    entity_names: Tuple[str, ...]
    # Where each of the entities was looked up, and the place where the next one is missing.
    places: Tuple[JoinPlace, ...]
    is_complete: bool


class JoinPathLookup:
    """Finds the full path for a short name such as `customer`, from what the semantic models declare.

    An entity has the name that it has in queries, so that's the role if there is one. At each place:

    * An entity with that name is used.
    * If multiple entities lead to it, `default_path_to` says which one to use. Without that, there is no path.
    * If there is a single one, it's used. That's different for a role of the entity. e.g. if `sales` only has a `buyer`, that
      isn't used for `customer` without `default_path_to`.

    The same rules apply at the place that the entity leads to. Nothing else has an influence, such as the other metrics in a
    query or the dimension that is asked for.
    """

    def __init__(  # noqa: D107
        self, semantic_models: Sequence[SemanticModel], top_level_dimensions: Sequence[TopLevelDimension]
    ) -> None:
        self._models: Mapping[str, SemanticModel] = {model.name: model for model in semantic_models}
        name_to_right_entities: Dict[str, List[Tuple[SemanticModel, Entity]]] = defaultdict(list)
        for model in semantic_models:
            for entity in model.entities:
                if entity.type is not EntityType.FOREIGN:
                    name_to_right_entities[entity.name].append((model, entity))
        # For each entity of a semantic model, the semantic models that can be joined by it.
        self._joined_model_names: Mapping[Tuple[str, str], Tuple[str, ...]] = {
            (left_model.name, left_entity.reference.element_name): tuple(
                right_model.name
                for right_model, right_entity in name_to_right_entities[left_entity.name]
                # With a role, the same semantic model has another row. e.g. the `manager` of an employee.
                if (right_model.name != left_model.name or left_entity.role is not None)
                and is_valid_entity_join(
                    left_model=left_model, left_entity=left_entity, right_model=right_model, right_entity=right_entity
                )
            )
            for left_model in semantic_models
            for left_entity in left_model.entities
        }
        # Each of them is the name of an entity and of a dimension. These can be used without a semantic model for the entity.
        self._aggregated_dimension_names = frozenset(
            (aggregated_dimension.entity.name, aggregated_dimension.dimension.name)
            for aggregated_dimension in find_aggregated_dimensions(semantic_models)
        )
        self._top_level_dimension_names = frozenset(
            (dimension.entity, dimension.name) for dimension in top_level_dimensions
        )
        self._entities_without_need_for_model = find_entities_without_need_for_model(
            semantic_models, top_level_dimensions
        )
        # The results are for a few hundred places at most, and they're the same for each query.
        self.find_steps = lru_cache(maxsize=None)(self._find_steps)
        self.find_joined_models = lru_cache(maxsize=None)(self._find_joined_models)

    def get_models(self, place: JoinPlace) -> Sequence[SemanticModel]:  # noqa: D102
        return tuple(self._models[model_name] for model_name in place.model_names)

    def _join(self, joined_models: JoinedModels, entity: Entity) -> Sequence[JoinedModels]:
        """Return each way to join another semantic model by an entity of the last one.

        The rules are the same as for the names in the semantic graph: the number of joins is limited, a semantic model is
        only repeated through a role, and only one can have validity dimensions.
        """
        model_names = joined_models.model_names
        if len(model_names) > MAX_JOIN_HOPS:
            return ()
        has_role = entity.role is not None
        has_history = any(self._models[model_name].has_validity_dimensions for model_name in model_names)
        return tuple(
            JoinedModels(
                model_names=model_names + (next_name,),
                model_names_with_role=joined_models.model_names_with_role | ({next_name} if has_role else set()),
            )
            for next_name in self._joined_model_names[(model_names[-1], entity.reference.element_name)]
            if (has_role or next_name not in model_names or next_name in joined_models.model_names_with_role)
            and not (has_history and self._models[next_name].has_validity_dimensions)
        )

    def get_entities(self, place: JoinPlace) -> Sequence[Tuple[SemanticModel, Entity]]:
        """Return the entities at the place, without the ones that were used to get there."""
        return tuple(
            (model, entity)
            for model in self.get_models(place)
            for entity in model.entities
            if entity.reference.element_name not in {place.joined_entity_name, *place.entity_names}
        )

    def has_entity(self, place: JoinPlace, entity_name: str) -> bool:  # noqa: D102
        return any(entity.reference.element_name == entity_name for _, entity in self.get_entities(place))

    def get_next_place(self, place: JoinPlace, entity_name: str) -> Optional[JoinPlace]:
        """Return the place after joining by the entity, or None if there is nothing to join."""
        if entity_name in {place.joined_entity_name, *place.entity_names}:
            return None
        joined_entity_names: Set[str] = set()
        next_joined_models: List[JoinedModels] = []
        for joined_models in place.joined_models:
            for entity in self._models[joined_models.model_names[-1]].entities:
                if entity_name == entity.reference.element_name:
                    joined_entity_names.add(entity.name)
                    next_joined_models.extend(self._join(joined_models, entity))
        if not next_joined_models and self._entities_without_need_for_model.isdisjoint(joined_entity_names):
            return None
        # A name is only a role of one entity, which is checked by another validation rule.
        return JoinPlace(
            joined_models=tuple(dict.fromkeys(next_joined_models)),
            joined_entity_name=min(joined_entity_names),
            entity_names=place.entity_names | {entity_name},
        )

    @staticmethod
    def _leads_to_same_entity(model: SemanticModel, entity: Entity) -> bool:
        """True for the `manager` of an employee. Without that role in a name, it's always about the employee itself."""
        return entity.role is not None and any(
            other_entity.name == entity.name and other_entity.type is not EntityType.FOREIGN
            for other_entity in model.entities
        )

    def _find_joined_models(
        self, model_name: str, entity_names: Tuple[str, ...], is_joined_by_role: bool = False
    ) -> FrozenSet[Tuple[str, ...]]:
        """Return the semantic models that a name can join, e.g. `{(events, orders, customers)}` for `(order, customer)`.

        With `is_joined_by_role`, the first one can be joined again, e.g. `customers` in `buyer__account__customer__tier`.
        """
        model_names_with_role = frozenset((model_name,) if is_joined_by_role else ())
        paths: Sequence[JoinedModels] = (JoinedModels((model_name,), model_names_with_role),)
        for entity_name in entity_names:
            paths = tuple(
                next_path
                for path in paths
                for entity in self._models[path.model_names[-1]].entities
                if entity.reference.element_name == entity_name
                for next_path in self._join(path, entity)
            )
        return frozenset(path.model_names for path in paths)

    def _find_steps(self, place: JoinPlace) -> Mapping[str, FrozenSet[str]]:
        """Return the entities at the place that lead to each other entity, with at most `MAX_JOIN_HOPS` joins in total.

        e.g. `{"customer": {"order", "subscription"}}`. This also has the entities that are at the place, such as `order`
        itself, when another one leads to it as well.
        """
        target_to_steps: Dict[str, Set[str]] = defaultdict(set)

        def _visit(joined_models: JoinedModels, joined_entity_name: Optional[str], path: Tuple[str, ...]) -> None:
            model = self._models[joined_models.model_names[-1]]
            for entity in model.entities:
                entity_name = entity.reference.element_name
                used_names = place.entity_names.union(path)
                if entity_name == joined_entity_name or entity_name in used_names:
                    continue
                same_entity = self._leads_to_same_entity(model, entity)
                targets = {entity_name} if same_entity else {entity_name, entity.name}
                for target in targets - used_names:
                    # At the place itself, an entity only leads to something else if it's a role of it.
                    if path or target != entity_name:
                        target_to_steps[target].add(path[0] if path else entity_name)
                if not same_entity:
                    for next_joined_models in self._join(joined_models, entity):
                        _visit(next_joined_models, joined_entity_name=entity.name, path=path + (entity_name,))

        for first_models in place.joined_models:
            _visit(first_models, place.joined_entity_name, ())
        return {target: frozenset(steps) for target, steps in target_to_steps.items()}

    def is_role(self, place: JoinPlace, step: str, target: str) -> bool:
        """Return whether the entity at the place is a role of the target, e.g. `buyer` for `customer`."""
        return any(
            entity.reference.element_name == step and entity.name == target and step != target
            for _, entity in self.get_entities(place)
        )

    def needs_default(self, place: JoinPlace, target: str) -> bool:
        """Return whether the semantic models have to declare how to get from the place to the target.

        That isn't the case if there are only roles, such as the `buyer` and the `seller` for a `customer`. Those have a name.
        """
        steps = self.find_steps(place).get(target, frozenset())
        return (
            len(steps) > 1
            and not self.has_entity(place, target)
            and not all(self.is_role(place, step, target) for step in steps)
        )

    def get_declared_steps(self, place: JoinPlace, target: str) -> FrozenSet[str]:
        """Return the entities at the place that have the target in `default_path_to`."""
        return frozenset(
            entity.reference.element_name for _, entity in self.get_entities(place) if target in entity.default_path_to
        )

    def _choose_step(self, place: JoinPlace, target: str) -> Optional[str]:
        declared_steps = self.get_declared_steps(place, target)
        if any(target in model.no_default_path_to for model in self.get_models(place)):
            return None
        if declared_steps:
            # Two semantic models at the same place can have a different default, and then there is none.
            return min(declared_steps) if len(declared_steps) == 1 else None
        steps = self.find_steps(place).get(target, frozenset())
        if len(steps) != 1:
            return None
        (step,) = steps
        return None if self.is_role(place, step, target) else step

    def walk(self, place: JoinPlace, target: str, default_paths: Mapping[str, str] = {}) -> JoinPathWalk:  # noqa: B006
        """Follow the default path from the place to the target, until something isn't clear or it needs too many joins.

        `default_paths` are the ones of a metric, so those only apply to the first place.
        """
        path: List[str] = []
        places = [place]
        while True:
            place = places[-1]
            if self.has_entity(place, target):
                return JoinPathWalk(tuple(path) + (target,), tuple(places), is_complete=True)
            step = default_paths.get(target) or self._choose_step(place, target)
            if step is None:
                return JoinPathWalk(tuple(path), tuple(places), is_complete=False)
            path.append(step)
            if self.is_role(place, step, target):
                return JoinPathWalk(tuple(path), tuple(places), is_complete=True)
            next_place = self.get_next_place(place, step)
            if next_place is None:
                return JoinPathWalk(tuple(path), tuple(places), is_complete=False)
            places.append(next_place)
            default_paths = {}

    def find_path(
        self, place: JoinPlace, target: str, default_paths: Mapping[str, str] = {}  # noqa: B006
    ) -> Optional[EntityPath]:
        """Return the path from the place to the target, or None if it isn't clear or needs too many joins. See `walk`."""
        walk = self.walk(place, target, default_paths)
        return EntityPath(entity_names=walk.entity_names, place=walk.places[-1]) if walk.is_complete else None

    def is_join_path(self, model_name: str, full_name: Sequence[str]) -> bool:
        """Return whether each entity in the name is joined to get to the last element.

        That isn't the case for another name of the same key. e.g. in `orders`, `order__customer` is the same as `customer`, and
        `buyer__customer` is the same as `buyer`.
        """
        place = JoinPlace.for_model(model_name)
        for entity_name in full_name[:-1]:
            next_place = self.get_next_place(place, entity_name)
            if next_place is None:
                return False
            place = next_place
        return self.has_entity(place, full_name[-1]) or self._has_dimension(place, full_name[-1])

    def find_column_name(self, model_name: str, full_name: Tuple[str, ...]) -> Tuple[str, ...]:
        """Return the same name for each name of a column that the semantic model itself has.

        e.g. in `orders`, `(customer,)` for `(order, customer)`, as that's the order of the same row.
        """
        model = self._models[model_name]
        own_key_names = {
            model.primary_entity,
            *(entity.reference.element_name for entity in model.entities if entity.type is not EntityType.FOREIGN),
        }
        while len(full_name) > 1 and full_name[0] in own_key_names and not self.is_join_path(model_name, full_name):
            full_name = full_name[1:]
        return full_name

    def _has_dimension(self, place: JoinPlace, element_name: str) -> bool:
        names = (place.joined_entity_name, element_name)
        return (names in self._aggregated_dimension_names or names in self._top_level_dimension_names) or any(
            dimension.name == element_name and dimension.measure is None
            for model in self.get_models(place)
            for dimension in model.dimensions
        )

    def find_full_name(
        self, model_name: str, entity_names: Sequence[str], element_name: str, default_paths: Mapping[str, str]
    ) -> Optional[Tuple[str, ...]]:
        """Return the full name for a name in a query, or None if there is none.

        e.g. `(order, customer, country)` for the entity `customer` and the element `country`. The element can be an entity as
        well. Only the start of a name can be left out, so `order__region` isn't short for `order__customer__region`.
        """
        place: Optional[JoinPlace] = JoinPlace.for_model(model_name)
        full_name: Tuple[str, ...] = ()
        for entity_name in entity_names:
            path = self.find_path(place, entity_name, default_paths) if place is not None else None
            if path is None or (full_name and len(path.entity_names) > 1):
                return None
            full_name += path.entity_names
            place = self.get_next_place(path.place, path.entity_names[-1])
            default_paths = {}

        # A dimension can only be used with an entity.
        if place is None or (full_name and self._has_dimension(place, element_name)):
            return full_name + (element_name,)
        path = self.find_path(place, element_name, default_paths)
        if path is None or (full_name and len(path.entity_names) > 1):
            return None
        return full_name + path.entity_names
