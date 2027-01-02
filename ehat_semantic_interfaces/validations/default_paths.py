from __future__ import annotations

import itertools
import logging
from collections import defaultdict
from dataclasses import replace
from typing import Dict, Generic, Iterable, List, Mapping, Sequence, Set, Tuple

from ehat_semantic_interfaces.entity_joins import MAX_JOIN_HOPS
from ehat_semantic_interfaces.join_paths import JoinPathLookup, JoinPlace
from ehat_semantic_interfaces.protocols import Metric, SemanticManifest, SemanticManifestT, SemanticModel
from ehat_semantic_interfaces.references import MetricModelReference
from ehat_semantic_interfaces.type_enums import EntityType, MetricType
from ehat_semantic_interfaces.validations.validator_helpers import (
    FileContext,
    MetricContext,
    SemanticManifestValidationRule,
    SemanticModelContext,
    ValidationError,
    ValidationIssue,
    ValidationWarning,
    validate_safely,
)

logger = logging.getLogger(__name__)


class DefaultPathRule(SemanticManifestValidationRule[SemanticManifestT], Generic[SemanticManifestT]):
    """Checks that there is a decision for each entity that a metric can get to in multiple ways.

    e.g. an event has an order and a subscription, and both have a customer. Then `events` needs to have `customer` in
    `default_path_to` of one of the two entities, or in `no_default_path_to`.
    """

    @staticmethod
    @validate_safely(whats_being_done="checking the default paths of semantic models and metrics")
    def validate_manifest(semantic_manifest: SemanticManifestT) -> Sequence[ValidationIssue]:  # noqa: D102
        return _DefaultPathChecker(semantic_manifest).find_issues()


class _DefaultPathChecker:
    def __init__(self, semantic_manifest: SemanticManifest) -> None:
        semantic_models = semantic_manifest.semantic_models
        metrics = semantic_manifest.metrics
        self._models: Mapping[str, SemanticModel] = {model.name: model for model in semantic_models}
        self._metrics = metrics
        self._lookup = JoinPathLookup(semantic_models, semantic_manifest.dimensions)
        self._metric_model_names = tuple(
            sorted(
                {
                    metric.type_params.metric_aggregation_params.semantic_model
                    for metric in metrics
                    if metric.type_params.metric_aggregation_params is not None
                }
                # An unknown name is reported by another rule.
                & set(self._models)
            )
        )

    def find_issues(self) -> Sequence[ValidationIssue]:
        metric_places = self._find_places(self._metric_model_names)
        issues = (
            *self._find_missing_decisions(metric_places),
            *self._find_invalid_lists(),
            *self._find_same_names(self._add_next_places(metric_places)),
            *self._find_invalid_metric_paths(),
        )
        # If a decision is missing or wrong, the paths that need it don't work either.
        return (
            issues
            or tuple(self._find_defaults_without_path(metric_places))
            or tuple(self._find_inputs_with_different_paths())
        )

    def _find_places(self, model_names: Iterable[str]) -> Sequence[JoinPlace]:
        """Return the places where a path can still split. After the last join, there is nothing left to decide."""
        places: Sequence[JoinPlace] = tuple(JoinPlace.for_model(model_name) for model_name in model_names)
        for _ in range(MAX_JOIN_HOPS - 1):
            places = self._add_next_places(places)
        return places

    def _add_next_places(self, places: Sequence[JoinPlace]) -> Sequence[JoinPlace]:
        next_places = (
            self._lookup.get_next_place(place, entity.reference.element_name)
            for place in places
            for _, entity in self._lookup.get_entities(place)
        )
        return tuple(dict.fromkeys((*places, *(place for place in next_places if place is not None))))

    def _find_missing_decisions(self, places: Sequence[JoinPlace]) -> Iterable[ValidationIssue]:
        steps_to_targets: Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], Set[str]] = defaultdict(set)
        for place in places:
            for target, steps in self._lookup.find_steps(place).items():
                if (
                    self._lookup.needs_default(place, target)
                    and not self._lookup.get_declared_steps(place, target)
                    and not any(target in model.no_default_path_to for model in self._lookup.get_models(place))
                ):
                    model_names = tuple(
                        sorted(
                            {
                                model.name
                                for model, entity in self._lookup.get_entities(place)
                                if entity.reference.element_name in steps
                            }
                        )
                    )
                    steps_to_targets[(model_names, tuple(sorted(steps)))].add(target)

        for (model_names, sorted_steps), targets in sorted(steps_to_targets.items()):
            target_list = f"[{', '.join(sorted(targets))}]"
            yield self._create_model_issue(
                self._models[model_names[0]],
                f"has multiple paths to {self._format(targets)}: through {self._format(sorted_steps)}. Choose one with "
                f"`default_path_to: {target_list}` for that entity. If none of them is the default, use "
                f"`no_default_path_to: {target_list}` for the semantic model, and then queries need the full name."
                + (
                    f" These semantic models have the entities: {self._format(model_names)}." if model_names[1:] else ""
                ),
            )

    def _find_invalid_lists(self) -> Iterable[ValidationIssue]:
        places_by_model_name: Dict[str, List[JoinPlace]] = defaultdict(list)
        # Without metrics, a semantic model can have the lists as well.
        for place in self._find_places(self._models):
            for model_name in place.model_names:
                places_by_model_name[model_name].append(place)

        for model in self._models.values():
            places = places_by_model_name[model.name]
            target_to_lists: Dict[str, List[str]] = defaultdict(list)
            for entity in model.entities:
                entity_name = entity.reference.element_name
                for target in dict.fromkeys(entity.default_path_to):
                    target_to_lists[target].append(f"`default_path_to` of `{entity_name}`")
                    if not any(
                        self._lookup.needs_default(place, target)
                        or (
                            self._lookup.is_role(place, entity_name, target)
                            and not self._lookup.has_entity(place, target)
                        )
                        for place in places
                        if entity_name in self._lookup.find_steps(place).get(target, ())
                    ):
                        yield self._create_unnecessary_name_issue(model, target, entity_name, places)
            for target in dict.fromkeys(model.no_default_path_to):
                target_to_lists[target].append("`no_default_path_to`")
                if not any(
                    len(self._lookup.find_steps(place).get(target, ())) > 1
                    and not self._lookup.has_entity(place, target)
                    for place in places
                ):
                    yield self._create_model_issue(
                        model,
                        f"has `{target}` in `no_default_path_to`, but there aren't multiple paths to it. Remove it.",
                    )
            for target, lists in target_to_lists.items():
                if len(lists) > 1:
                    yield self._create_model_issue(
                        model, f"has `{target}` in {' and '.join(lists)}. It can only be in one of them."
                    )

    def _create_unnecessary_name_issue(
        self, model: SemanticModel, target: str, entity_name: str, places: Sequence[JoinPlace]
    ) -> ValidationIssue:
        if not any(entity_name in self._lookup.find_steps(place).get(target, ()) for place in places):
            reason = f"it doesn't lead to an entity with that name in {MAX_JOIN_HOPS} joins"
        elif any(entity.reference.element_name == target for entity in model.entities):
            reason = f"`{target}` is an entity of the semantic model, and that one is always used"
        else:
            reason = "it's the only path to it, so it's always used"
        return self._create_model_issue(
            model, f"has `{target}` in `default_path_to` of `{entity_name}`, but {reason}. Remove it."
        )

    def _find_same_names(self, places: Sequence[JoinPlace]) -> Iterable[ValidationIssue]:
        """Find entities with the same path in multiple semantic models, as there's no name to choose one of them."""
        names_by_models: Dict[Tuple[str, ...], Set[str]] = defaultdict(set)
        for place in places:
            name_to_models: Dict[str, Set[str]] = defaultdict(set)
            name_to_models_without_role: Dict[str, Set[str]] = defaultdict(set)
            for model, entity in self._lookup.get_entities(place):
                name_to_models[entity.reference.element_name].add(model.name)
                # Only a foreign entity can have a role.
                if entity.type is not EntityType.FOREIGN:
                    name_to_models_without_role[entity.reference.element_name].add(model.name)
            for entity_name, model_names in name_to_models.items():
                # Two keys of the joined row can't get another name. Queries have an error for that name.
                if len(model_names) > 1 and len(name_to_models_without_role[entity_name]) < 2:
                    names_by_models[tuple(sorted(model_names))].add(entity_name)
        for sorted_model_names, entity_names in sorted(names_by_models.items()):
            yield self._create_model_issue(
                self._models[sorted_model_names[0]],
                f"has the same name for {self._format(entity_names)} as {self._format(sorted_model_names[1:])}, and these "
                f"semantic models can be joined by the same entity. Queries can't choose one of them, so add a `role` to "
                f"all of these entities except for one.",
            )

    def _find_invalid_metric_paths(self) -> Iterable[ValidationIssue]:
        for metric in self._metrics:
            if not metric.default_paths:
                continue
            aggregation_params = metric.type_params.metric_aggregation_params
            if metric.type is not MetricType.SIMPLE:
                yield self._create_metric_issue(
                    metric, "has `default_paths`, but that's only possible for simple metrics. Use it for its inputs."
                )
                continue
            # Before the manifest is transformed, a metric can have a measure instead.
            if aggregation_params is None or aggregation_params.semantic_model not in self._models:
                continue
            place = JoinPlace.for_model(aggregation_params.semantic_model)
            for target, step in metric.default_paths.items():
                steps = self._lookup.find_steps(place).get(target, frozenset())
                if (
                    self._lookup.has_entity(place, target)
                    or not steps
                    or (steps == {step} and not self._lookup.is_role(place, step, target))
                ):
                    problem = f"there is nothing to choose for `{target}` in semantic model `{place.model_names[0]}`"
                elif step not in steps:
                    problem = f"`{step}` doesn't lead to `{target}`. Use one of {self._format(steps)}"
                elif self._lookup.find_path(place, target, metric.default_paths) is None:
                    problem = f"there is no default path to `{target}` in the semantic model that `{step}` leads to"
                else:
                    continue
                yield self._create_metric_issue(
                    metric, f"has an invalid path for `{target}` in `default_paths`: {problem}."
                )

    def _find_defaults_without_path(self, places: Sequence[JoinPlace]) -> Iterable[ValidationIssue]:
        default_has_path: Dict[Tuple[str, str, str], bool] = {}
        for place in places:
            for model, entity in self._lookup.get_entities(place):
                entity_name = entity.reference.element_name
                for target in entity.default_path_to:
                    # Further along, there can be too few joins left for a default, and it's only wrong if it never works.
                    if target in self._lookup.find_steps(place):
                        key = (model.name, entity_name, target)
                        # Another semantic model at the place can have the target itself or its own default, so start with
                        # only this one.
                        model_place = replace(
                            place,
                            joined_models=tuple(
                                joined_models
                                for joined_models in place.joined_models
                                if joined_models.model_names[-1] == model.name
                            ),
                        )
                        path = self._lookup.find_path(model_place, target, {target: entity_name})
                        default_has_path[key] = default_has_path.get(key, False) or path is not None
        for (model_name, entity_name, target), has_path in default_has_path.items():
            if not has_path:
                yield self._create_model_issue(
                    self._models[model_name],
                    f"has `{target}` in `default_path_to` of `{entity_name}`, but there is no default path to it in the "
                    f"semantic model that this leads to, or it takes more than {MAX_JOIN_HOPS} joins from each metric. "
                    f"Choose one there with `default_path_to`, or use `no_default_path_to` here.",
                )

    def _find_inputs_with_different_paths(self) -> Iterable[ValidationIssue]:
        """Warn if a metric combines two metrics that both have the same paths to an entity, but not the same default.

        e.g. a difference between events by the customer of the order, and refunds by the customer of the subscription.
        """
        name_to_metric = {metric.name: metric for metric in self._metrics}
        for metric in self._metrics:
            path_to_targets: Dict[Tuple[str, str, str, str], Set[str]] = defaultdict(set)
            for (name, metric_input), (other_name, other_input) in itertools.combinations(
                self._find_simple_inputs(metric, name_to_metric).items(), 2
            ):
                place, other_place = self._get_place(metric_input), self._get_place(other_input)
                steps, other_steps = self._lookup.find_steps(place), self._lookup.find_steps(other_place)
                for target in steps.keys() & other_steps.keys():
                    path = self._lookup.find_path(place, target, metric_input.default_paths)
                    other_path = self._lookup.find_path(other_place, target, other_input.default_paths)
                    if path is None or other_path is None:
                        continue
                    step, other_step = path.entity_names[0], other_path.entity_names[0]
                    if step != other_step and {step, other_step} <= steps[target] & other_steps[target]:
                        path_to_targets[(name, step, other_name, other_step)].add(target)
            for (name, step, other_name, other_step), targets in sorted(path_to_targets.items()):
                yield ValidationWarning(
                    context=self._create_metric_context(metric),
                    message=f"Metric `{metric.name}` combines metrics with different default paths to "
                    f"{self._format(targets)}: `{name}` goes through `{step}`, and `{other_name}` through `{other_step}`. If "
                    f"that isn't intended, use the same one, e.g. with `default_paths` of a metric.",
                )

    def _find_simple_inputs(self, metric: Metric, name_to_metric: Mapping[str, Metric]) -> Mapping[str, Metric]:
        """Return the simple metrics that the metric is built from, by name. An invalid input is reported by other rules."""
        simple_inputs: Dict[str, Metric] = {}
        visited_names: Set[str] = set()
        metrics_to_visit = [metric]
        while metrics_to_visit:
            current_metric = metrics_to_visit.pop()
            if current_metric.name in visited_names:
                continue
            visited_names.add(current_metric.name)
            aggregation_params = current_metric.type_params.metric_aggregation_params
            if aggregation_params is not None and aggregation_params.semantic_model in self._models:
                simple_inputs[current_metric.name] = current_metric
            cumulative_params = current_metric.type_params.cumulative_type_params
            conversion_params = current_metric.type_params.conversion_type_params
            metric_inputs = (
                *current_metric.input_metrics,
                cumulative_params.metric if cumulative_params is not None else None,
                # Group-by items come from the base metric.
                conversion_params.base_metric if conversion_params is not None else None,
            )
            metrics_to_visit.extend(
                name_to_metric[metric_input.name]
                for metric_input in metric_inputs
                if metric_input is not None and metric_input.name in name_to_metric
            )
        return dict(sorted(simple_inputs.items()))

    @staticmethod
    def _get_place(simple_metric: Metric) -> JoinPlace:
        aggregation_params = simple_metric.type_params.metric_aggregation_params
        assert aggregation_params is not None
        return JoinPlace.for_model(aggregation_params.semantic_model)

    @staticmethod
    def _format(names: Iterable[str]) -> str:
        return ", ".join(f"`{name}`" for name in sorted(names))

    @staticmethod
    def _create_model_issue(model: SemanticModel, problem: str) -> ValidationIssue:
        return ValidationError(
            context=SemanticModelContext(
                file_context=FileContext.from_metadata(metadata=model.metadata), semantic_model=model.reference
            ),
            message=f"Semantic model `{model.name}` {problem}",
        )

    @classmethod
    def _create_metric_issue(cls, metric: Metric, problem: str) -> ValidationIssue:
        return ValidationError(context=cls._create_metric_context(metric), message=f"Metric `{metric.name}` {problem}")

    @staticmethod
    def _create_metric_context(metric: Metric) -> MetricContext:
        return MetricContext(
            file_context=FileContext.from_metadata(metadata=metric.metadata),
            metric=MetricModelReference(metric_name=metric.name),
        )
