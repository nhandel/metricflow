"""Checks the metrics of top-level dimensions, which need one value for each entity without a date."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from ehat_semantic_interfaces.entity_joins import MAX_JOIN_HOPS
from ehat_semantic_interfaces.join_paths import JoinPathLookup, JoinPathWalk, JoinPlace
from ehat_semantic_interfaces.naming.keywords import DUNDER
from ehat_semantic_interfaces.protocols import Metric, MetricInput, SemanticManifest, TopLevelDimension
from ehat_semantic_interfaces.protocols.where_filter import WhereFilterIntersection
from ehat_semantic_interfaces.type_enums import MetricType

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Definition:
    """A metric or a top-level dimension in the links from one definition to the ones that it uses."""

    name: str
    # Only a dimension has one, e.g. `customer`.
    entity_name: Optional[str] = None

    @property
    def text(self) -> str:
        return f"`{self.name}`" if self.entity_name is None else f"`{self.entity_name}{DUNDER}{self.name}`"


class MetricInputChecker:
    """Finds the problems with the metrics of top-level dimensions.

    A metric can use others, as inputs and in the filters of its definition. A filter can also have a top-level dimension, which
    can use metrics again. The checks follow all of these links.
    """

    def __init__(self, semantic_manifest: SemanticManifest) -> None:  # noqa: D107
        self._name_to_metric: Mapping[str, Metric] = {metric.name: metric for metric in semantic_manifest.metrics}
        self._names_to_dimension: Mapping[Tuple[str, str], TopLevelDimension] = {
            (dimension.entity, dimension.name): dimension for dimension in semantic_manifest.dimensions
        }
        # The name of an entity in a filter can be a role.
        self._query_name_to_entity_name: Mapping[str, str] = {
            entity.reference.element_name: entity.name
            for semantic_model in semantic_manifest.semantic_models
            for entity in semantic_model.entities
        }
        self._model_names = frozenset(semantic_model.name for semantic_model in semantic_manifest.semantic_models)
        self._join_path_lookup = JoinPathLookup(semantic_manifest.semantic_models, semantic_manifest.dimensions)
        self._custom_granularity_names = tuple(
            granularity.name
            for time_spine in semantic_manifest.project_configuration.time_spines
            for granularity in time_spine.custom_granularities
        )
        self._definition_to_used: Dict[_Definition, Sequence[_Definition]] = {}

    def has_metric(self, name: str) -> bool:  # noqa: D102
        return name in self._name_to_metric

    def find_problems(self, dimension: TopLevelDimension) -> Iterable[str]:
        """Return what's wrong with the known metrics in the list. An unknown one is another problem."""
        start = _Definition(dimension.name, entity_name=dimension.entity)
        cycle = self._find_cycle(start)
        if cycle is not None:
            yield (f"Its value depends on itself: {self._describe_links(cycle)}. Remove one of these links.")
            return
        for name in dict.fromkeys(dimension.metrics):
            if self.has_metric(name):
                yield from self._find_metrics_with_date(start, _Definition(name))
                yield from self._find_missing_paths(dimension.entity, name)

    @staticmethod
    def _describe_links(path: Sequence[_Definition]) -> str:
        """e.g. "`a` uses `b`, which uses `c`"."""
        return f"{path[0].text} uses {', which uses '.join(definition.text for definition in path[1:])}"

    def _find_cycle(self, start: _Definition) -> Optional[Sequence[_Definition]]:
        """Return definitions that use each other, with the first one again at the end. `None` if there are none."""
        finished: Set[_Definition] = set()

        def _visit(path: Tuple[_Definition, ...]) -> Optional[Sequence[_Definition]]:
            definition = path[-1]
            if definition in path[:-1]:
                return path[path.index(definition) :]
            if definition in finished:
                return None
            for used_definition in self._get_used(definition):
                cycle = _visit((*path, used_definition))
                if cycle is not None:
                    return cycle
            finished.add(definition)
            return None

        return _visit((start,))

    def _find_metrics_with_date(self, start: _Definition, metric: _Definition) -> Iterable[str]:
        """Find cumulative and conversion metrics, and offsets. This needs links without a cycle."""
        visited: Set[_Definition] = set()
        paths: List[Tuple[_Definition, ...]] = [(metric,)]
        while paths:
            path = paths.pop()
            definition = path[-1]
            if definition in visited:
                continue
            visited.add(definition)
            paths.extend((*path, used_definition) for used_definition in self._get_used(definition))
            reason = self._find_reason_for_date(definition)
            if reason is not None:
                yield (
                    f"{metric.text} can't be an input, as {'it' if definition == metric else definition.text} {reason}, which "
                    f"needs a date. "
                    + (f"{self._describe_links(path)}. " if len(path) > 1 else "")
                    + f"{start.text} has one value for each `{start.entity_name}`, so use metrics without a date."
                )

    def _find_reason_for_date(self, definition: _Definition) -> Optional[str]:
        metric = self._name_to_metric.get(definition.name) if definition.entity_name is None else None
        if metric is None:
            return None
        if metric.type is MetricType.CUMULATIVE or metric.type is MetricType.CONVERSION:
            return f"is a {metric.type.value} metric"
        for metric_input in self._get_metric_inputs(metric):
            if metric_input.offset_window is not None or metric_input.offset_to_grain is not None:
                offset_name = "offset_window" if metric_input.offset_window is not None else "offset_to_grain"
                return f"uses `{metric_input.name}` with an `{offset_name}`"
        return None

    def _find_missing_paths(self, entity_name: str, metric_name: str) -> Iterable[str]:
        """Each simple metric needs a path to the entity, as in a query of the metric by `customer`."""
        visited_names: Set[str] = set()
        names = [metric_name]
        while names:
            name = names.pop()
            metric = self._name_to_metric.get(name)
            if name in visited_names or metric is None:
                continue
            visited_names.add(name)
            names.extend(metric_input.name for metric_input in self._get_metric_inputs(metric))
            aggregation_params = metric.type_params.metric_aggregation_params
            # Before the manifest is transformed, a metric can have a measure instead.
            if aggregation_params is None or aggregation_params.semantic_model not in self._model_names:
                continue
            place = JoinPlace.for_model(aggregation_params.semantic_model)
            walk = self._join_path_lookup.walk(place, entity_name, metric.default_paths)
            if walk.is_complete:
                continue
            used_by = f", which `{metric_name}` uses," if name != metric_name else ""
            if len(self._join_path_lookup.find_steps(place).get(entity_name, ())) == 0:
                yield (
                    f"There is no path from `{name}`{used_by} to `{entity_name}` in {MAX_JOIN_HOPS} joins. Its semantic model "
                    f"is `{aggregation_params.semantic_model}`."
                )
            else:
                yield (
                    f"`{name}`{used_by} has no default path to `{entity_name}`. These entities lead to it. "
                    f"{' '.join(self._describe_places(entity_name, walk, metric.default_paths))} It needs one default path with "
                    f"at most {MAX_JOIN_HOPS} joins. Set it with `default_path_to` in a semantic model, or with `default_paths` "
                    f"in the metric."
                )

    def _describe_places(self, entity_name: str, walk: JoinPathWalk, default_paths: Mapping[str, str]) -> Iterable[str]:
        """For each place with a choice, and the last one, e.g. return "After `sale`: `bill`, `cart` (default)."."""
        for index, place in enumerate(walk.places):
            defaults = self._join_path_lookup.get_declared_steps(place, entity_name)
            if index == 0 and entity_name in default_paths:
                defaults = frozenset((default_paths[entity_name],))
            steps_in_limit = self._join_path_lookup.find_steps(place).get(entity_name, frozenset())
            # If there are too few joins left for a default, it's still used instead of the others.
            steps = sorted(steps_in_limit | defaults)
            if len(steps_in_limit) == 0 or (len(steps) == 1 and index < len(walk.places) - 1):
                continue
            step_to_note = {
                step: " (default)" if step in steps_in_limit else " (default, but needs too many joins)"
                for step in defaults
            }
            models = self._join_path_lookup.get_models(place)
            names_without_default = [f"`{model.name}`" for model in models if entity_name in model.no_default_path_to]
            yield (
                (f"After {', '.join(f'`{name}`' for name in walk.entity_names[:index])}" if index > 0 else "")
                + (f"In semantic model `{models[0].name}`" if index == 0 else "")
                + f": {', '.join(f'`{step}`' + step_to_note.get(step, '') for step in steps)}"
                + (
                    f", with `no_default_path_to` in {', '.join(names_without_default)}"
                    if names_without_default
                    else ""
                )
                + "."
            )

    def _get_used(self, definition: _Definition) -> Sequence[_Definition]:
        """Return the metrics and top-level dimensions that the definition uses itself."""
        if definition not in self._definition_to_used:
            self._definition_to_used[definition] = tuple(dict.fromkeys(self._find_used(definition)))
        return self._definition_to_used[definition]

    def _find_used(self, definition: _Definition) -> Iterable[_Definition]:
        if definition.entity_name is not None:
            dimension = self._names_to_dimension[(definition.entity_name, definition.name)]
            yield from (_Definition(name) for name in dimension.metrics)
            return
        metric = self._name_to_metric.get(definition.name)
        if metric is None:
            return
        yield from (_Definition(metric_input.name) for metric_input in self._get_metric_inputs(metric))
        for where_filter in self._get_filters(metric):
            yield from self._find_in_filter(where_filter)

    def _find_in_filter(self, filter_intersection: WhereFilterIntersection) -> Iterable[_Definition]:
        for where_filter in filter_intersection.where_filters:
            try:
                calls = where_filter.call_parameter_sets(custom_granularity_names=self._custom_granularity_names)
            except Exception:
                # `WhereFiltersAreParseable` has an error for this.
                logger.debug("Skipping a filter that can't be parsed", exc_info=True)
                continue
            yield from (
                _Definition(call.metric_reference.element_name.lower()) for call in calls.metric_call_parameter_sets
            )
            for call in calls.dimension_call_parameter_sets:
                if len(call.entity_path) == 0:
                    continue
                # e.g. `order__buyer__customer_group` is the `customer_group` of a customer.
                query_name = call.entity_path[-1].element_name.lower()
                names = (
                    self._query_name_to_entity_name.get(query_name, query_name),
                    call.dimension_reference.element_name.lower(),
                )
                if names in self._names_to_dimension:
                    yield _Definition(names[1], entity_name=names[0])

    @staticmethod
    def _get_metric_inputs(metric: Metric) -> Sequence[MetricInput]:
        type_params = metric.type_params
        cumulative_params = type_params.cumulative_type_params
        conversion_params = type_params.conversion_type_params
        metric_inputs = (
            *(type_params.metrics or ()),
            type_params.numerator,
            type_params.denominator,
            cumulative_params.metric if cumulative_params is not None else None,
            conversion_params.base_metric if conversion_params is not None else None,
            conversion_params.conversion_metric if conversion_params is not None else None,
        )
        return tuple(metric_input for metric_input in metric_inputs if metric_input is not None)

    @classmethod
    def _get_filters(cls, metric: Metric) -> Sequence[WhereFilterIntersection]:
        """Return the filters in the definition. Those of measures are in metrics after the manifest is transformed."""
        filters = (metric.filter, *(metric_input.filter for metric_input in cls._get_metric_inputs(metric)))
        return tuple(metric_filter for metric_filter in filters if metric_filter is not None)
