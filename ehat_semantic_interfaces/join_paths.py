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
class JoinPlace:
    """Where the next entity of a join path is looked up.

    That's the semantic model of a metric, or all semantic models that can be joined by the same entity. Those have the same
    path, so a query can't tell them apart.
    """

    model_names: Tuple[str, ...]
    # The `name` of the entity that the semantic models were joined by. It's the same row, so it doesn't lead anywhere else.
    joined_entity_name: Optional[str] = None


@dataclass(frozen=True)
class EntityPath:
    """The full path for the name of an entity. e.g. `(order, customer)` for `customer` in `events`."""

    entity_names: Tuple[str, ...]
    # Where the last entity is.
    place: JoinPlace


@dataclass(frozen=True)
class JoinPathSplit:
    """Where a path needs a default, e.g. at the orders for refunds by `customer`, if an order has a buyer and a seller."""

    # The entities that lead to the place, e.g. `(order,)`. It's empty at the semantic model of the metric.
    entity_names: Tuple[str, ...]
    place: JoinPlace
    # The entities that can be the default there, e.g. `(buyer, seller)`. There's a path from each of them without another split.
    possible_steps: Tuple[str, ...]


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

    def get_models(self, place: JoinPlace) -> Sequence[SemanticModel]:  # noqa: D102
        return tuple(self._models[model_name] for model_name in place.model_names)

    def get_entities(self, place: JoinPlace) -> Sequence[Tuple[SemanticModel, Entity]]:
        """Return the entities at the place, without the one that was used to get there."""
        return tuple(
            (model, entity)
            for model in self.get_models(place)
            for entity in model.entities
            if entity.reference.element_name != place.joined_entity_name
        )

    def has_entity(self, place: JoinPlace, entity_name: str) -> bool:  # noqa: D102
        return any(entity.reference.element_name == entity_name for _, entity in self.get_entities(place))

    def get_next_place(self, place: JoinPlace, entity_name: str) -> Optional[JoinPlace]:
        """Return the place after joining by the entity, or None if there is nothing to join."""
        joined_entity_names: Set[str] = set()
        model_names: Set[str] = set()
        for model, entity in self.get_entities(place):
            if entity.reference.element_name == entity_name:
                joined_entity_names.add(entity.name)
                model_names.update(self._joined_model_names[(model.name, entity_name)])
        if not model_names and self._entities_without_need_for_model.isdisjoint(joined_entity_names):
            return None
        # A name is only a role of one entity, which is checked by another validation rule.
        return JoinPlace(model_names=tuple(sorted(model_names)), joined_entity_name=min(joined_entity_names))

    @staticmethod
    def _leads_to_same_entity(model: SemanticModel, entity: Entity) -> bool:
        """True for the `manager` of an employee. Without that role in a name, it's always about the employee itself."""
        return entity.role is not None and any(
            other_entity.name == entity.name and other_entity.type is not EntityType.FOREIGN
            for other_entity in model.entities
        )

    def _find_steps(self, place: JoinPlace) -> Mapping[str, FrozenSet[str]]:
        """Return the entities at the place that lead to each other entity, with at most `MAX_JOIN_HOPS` joins.

        e.g. `{"customer": {"order", "subscription"}}`. This also has the entities that are at the place, such as `order`
        itself, when another one leads to it as well.
        """
        target_to_steps: Dict[str, Set[str]] = defaultdict(set)

        def _visit(
            model: SemanticModel, joined_entity_name: Optional[str], model_names: Set[str], path: Tuple[str, ...]
        ) -> None:
            for entity in model.entities:
                entity_name = entity.reference.element_name
                if entity_name == joined_entity_name or entity_name in path:
                    continue
                same_entity = self._leads_to_same_entity(model, entity)
                targets = {entity_name} if same_entity else {entity_name, entity.name}
                for target in targets - set(path):
                    # At the place itself, an entity only leads to something else if it's a role of it.
                    if path or target != entity_name:
                        target_to_steps[target].add(path[0] if path else entity_name)
                if same_entity or len(path) == MAX_JOIN_HOPS:
                    continue
                for joined_model_name in self._joined_model_names[(model.name, entity_name)]:
                    if joined_model_name not in model_names or entity.role is not None:
                        _visit(
                            model=self._models[joined_model_name],
                            joined_entity_name=entity.name,
                            model_names=model_names | {joined_model_name},
                            path=path + (entity_name,),
                        )

        for model in self.get_models(place):
            _visit(model, place.joined_entity_name, {model.name}, ())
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

    def find_path(
        self, place: JoinPlace, target: str, default_paths: Mapping[str, str] = {}  # noqa: B006
    ) -> Optional[EntityPath]:
        """Return the path from the place to the target, or None if it isn't clear or needs too many joins.

        `default_paths` are the ones of a metric, so those only apply to the first place.
        """
        path: List[str] = []
        while True:
            if self.has_entity(place, target):
                return EntityPath(entity_names=tuple(path) + (target,), place=place)
            step = default_paths.get(target) or self._choose_step(place, target)
            if step is None:
                return None
            path.append(step)
            if self.is_role(place, step, target):
                return EntityPath(entity_names=tuple(path), place=place)
            next_place = self.get_next_place(place, step)
            # The last entity doesn't need a join, as its key is in the previous semantic model.
            if next_place is None or len(path) > MAX_JOIN_HOPS:
                return None
            place = next_place
            default_paths = {}

    def find_split(
        self, place: JoinPlace, target: str, default_paths: Mapping[str, str] = {}  # noqa: B006
    ) -> Optional[JoinPathSplit]:
        """Return where `find_path` needs another default to get to the target, or None if no default can help."""
        return self._find_split((), place, target, default_paths)

    def _find_split(
        self, previous_names: Tuple[str, ...], place: JoinPlace, target: str, default_paths: Mapping[str, str]
    ) -> Optional[JoinPathSplit]:
        path = previous_names
        # Go to the last place that has a clear path, as `find_path` does.
        while not self.has_entity(place, target):
            step = default_paths.get(target) or self._choose_step(place, target)
            if step is None:
                break
            path += (step,)
            next_place = self.get_next_place(place, step)
            if next_place is None or len(path) > MAX_JOIN_HOPS or self.is_role(place, step, target):
                return None
            place = next_place
            default_paths = {}
        else:
            return None

        steps = tuple(sorted(self.find_steps(place).get(target, ())))
        possible_steps = []
        for step in steps:
            path_from_step = self.find_path(place, target, {target: step})
            if path_from_step is not None and len(path) + len(path_from_step.entity_names) <= MAX_JOIN_HOPS + 1:
                possible_steps.append(step)
        if possible_steps:
            return JoinPathSplit(path, place, tuple(possible_steps))
        # Each of them needs a decision further on first.
        splits = (self._find_split(path, place, target, {target: step}) for step in steps)
        return next((split for split in splits if split is not None), None)

    def is_join_path(self, model_name: str, full_name: Sequence[str]) -> bool:
        """Return whether each entity in the name is joined to get to the last element.

        That isn't the case for another name of the same key. e.g. in `orders`, `order__customer` is the same as `customer`, and
        `buyer__customer` is the same as `buyer`.
        """
        place = JoinPlace((model_name,))
        for entity_name in full_name[:-1]:
            next_place = self.get_next_place(place, entity_name)
            if next_place is None:
                return False
            place = next_place
        return self.has_entity(place, full_name[-1]) or self._has_dimension(place, full_name[-1])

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
        place: Optional[JoinPlace] = JoinPlace((model_name,))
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
