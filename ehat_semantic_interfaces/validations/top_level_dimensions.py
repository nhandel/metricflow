from __future__ import annotations

import logging
from collections import defaultdict
from typing import Dict, Generic, Iterable, List, Mapping, Sequence, Tuple

from ehat_semantic_interfaces.aggregated_dimensions import find_aggregated_dimensions, find_dimensions_of_entities
from ehat_semantic_interfaces.naming.keywords import DUNDER
from ehat_semantic_interfaces.protocols import (
    Dimension,
    SemanticManifest,
    SemanticManifestT,
    TopLevelDimension,
)
from ehat_semantic_interfaces.type_enums import DimensionType, EntityType, SemanticManifestNodeType
from ehat_semantic_interfaces.validations.top_level_dimension_expr import (
    find_expr_problem,
    find_unused_names,
    is_name_of_column,
)
from ehat_semantic_interfaces.validations.top_level_dimension_metrics import MetricInputChecker
from ehat_semantic_interfaces.validations.unique_valid_name import UniqueAndValidNameRule
from ehat_semantic_interfaces.validations.validator_helpers import (
    FileContext,
    SemanticManifestValidationRule,
    ValidationError,
    ValidationIssue,
    ValidationIssueContext,
    ValidationWarning,
    validate_safely,
)

logger = logging.getLogger(__name__)


class TopLevelDimensionRule(SemanticManifestValidationRule[SemanticManifestT], Generic[SemanticManifestT]):
    """Checks the dimensions that are calculated from other dimensions of an entity and from metrics."""

    @staticmethod
    @validate_safely(whats_being_done="checking the dimensions that are calculated from other dimensions")
    def validate_manifest(semantic_manifest: SemanticManifestT) -> Sequence[ValidationIssue]:  # noqa: D102
        if len(semantic_manifest.dimensions) == 0:
            return ()
        checker = _TopLevelDimensionChecker(semantic_manifest)
        issues: List[ValidationIssue] = []
        for dimension in semantic_manifest.dimensions:
            context = ValidationIssueContext(
                file_context=FileContext.from_metadata(metadata=dimension.metadata),
                object_type=SemanticManifestNodeType.DIMENSION.value,
                object_name=dimension.name,
            )
            issues.extend(UniqueAndValidNameRule.check_valid_name(name=dimension.name, context=context))
            problems = tuple(checker.find_problems(dimension))
            issues.extend(
                ValidationError(context=context, message=f"The dimension `{dimension.name}` isn't valid. {problem}")
                for problem in problems
            )
            if len(problems) == 0:
                # It's the same for an input of a derived metric.
                issues.extend(
                    ValidationWarning(
                        context=context,
                        message=f"The `expr` of dimension `{dimension.name}` doesn't use `{name}`. Remove it from `{list_name}`.",
                    )
                    for list_name, names in (("dimensions", dimension.dimensions), ("metrics", dimension.metrics))
                    for name in find_unused_names(dimension.expr, names)
                )
        return issues


class _TopLevelDimensionChecker:
    def __init__(self, semantic_manifest: SemanticManifest) -> None:  # noqa: D107
        semantic_models = semantic_manifest.semantic_models
        self._metric_checker = MetricInputChecker(semantic_manifest)
        self._role_to_entity: Mapping[str, str] = {
            entity.role: entity.name
            for semantic_model in semantic_models
            for entity in semantic_model.entities
            if entity.role is not None
        }
        self._entity_names = frozenset(
            entity.name for semantic_model in semantic_models for entity in semantic_model.entities
        )
        # The names of the entity and the dimension, e.g. `(order, status)`, and where it's defined.
        definitions: Dict[Tuple[str, str], List[Tuple[str, Dimension]]] = defaultdict(list)
        for names, dimensions in find_dimensions_of_entities(semantic_models).items():
            definitions[names].extend((semantic_model.name, dimension) for semantic_model, dimension in dimensions)
        for aggregated_dimension in find_aggregated_dimensions(semantic_models):
            definitions[(aggregated_dimension.entity.name, aggregated_dimension.dimension.name)].append(
                (aggregated_dimension.semantic_model.name, aggregated_dimension.dimension)
            )
        self._definitions: Mapping[Tuple[str, str], Sequence[Tuple[str, Dimension]]] = definitions
        self._top_level_names = [(dimension.entity, dimension.name) for dimension in semantic_manifest.dimensions]
        # The key of the entity says whether a row has one. Without a column for it, there's nothing to check.
        self._names_without_key = frozenset(
            (semantic_model.primary_entity, semantic_model.name)
            for semantic_model in semantic_models
            if semantic_model.primary_entity is not None
            and all(
                entity.name != semantic_model.primary_entity or entity.type is EntityType.FOREIGN
                for entity in semantic_model.entities
            )
        )

    def find_problems(self, dimension: TopLevelDimension) -> Iterable[str]:
        """Return what's wrong with the definition and what to write instead."""
        entity_name = dimension.entity
        if entity_name not in self._entity_names:
            if entity_name in self._role_to_entity:
                yield f"`{entity_name}` is a role. Use the entity `{self._role_to_entity[entity_name]}`, as that includes its roles."
            else:
                known_names = ", ".join(f"`{name}`" for name in sorted(self._entity_names))
                yield f"There is no entity `{entity_name}`. Use one of these: {known_names}."
            return

        names = (entity_name, dimension.name)
        full_name = DUNDER.join(names)
        model_names = [f"semantic model `{model_name}`" for model_name, _ in self._definitions.get(names, ())]
        if model_names:
            yield (
                f"The name `{full_name}` has more than one definition, as it's also in {' and '.join(model_names)}. Use a "
                f"different name for one of them."
            )
        if dimension.name in self._entity_names or dimension.name in self._role_to_entity:
            yield f"The name `{full_name}` can already be the key of `{dimension.name}`. Use a different name for the dimension."
        if self._top_level_names.count(names) > 1:
            yield f"The name `{full_name}` has more than one top-level definition. Use a different name for one of them."
        if dimension.type is not DimensionType.CATEGORICAL:
            yield f"It can't have `type: {dimension.type.value}` yet. Use `type: categorical`."

        input_names = (*dimension.dimensions, *dimension.metrics)
        if len(input_names) == 0:
            yield "List the dimensions that its `expr` uses in `dimensions`, and the metrics in `metrics`."
            return
        for list_name, names_in_list in (("dimensions", dimension.dimensions), ("metrics", dimension.metrics)):
            for input_name in dict.fromkeys(names_in_list):
                if names_in_list.count(input_name) > 1:
                    yield f"`{input_name}` is more than once in `{list_name}`."
        for input_name in dict.fromkeys(dimension.dimensions):
            if input_name in dimension.metrics:
                yield (
                    f"`{input_name}` is in `dimensions` and in `metrics`, so the `expr` can't say which one it means. Remove "
                    f"one of them, or use a different name for the dimension or the metric."
                )
        for input_name in dict.fromkeys(dimension.dimensions):
            yield from self._find_problems_with_dimension(entity_name, input_name)
        for input_name in dict.fromkeys(dimension.metrics):
            if not self._metric_checker.has_metric(input_name):
                hint = (
                    " It's a dimension, so list it in `dimensions`."
                    if (entity_name, input_name) in self._definitions
                    else ""
                )
                yield f"There is no metric `{input_name}`.{hint}"
            elif input_name == entity_name:
                # Its value is from a query of the metric by the entity, which would have two columns with that name.
                yield f"The metric `{input_name}` has the name of the entity. Use a different name for the metric."
        for input_name in dict.fromkeys(input_names):
            if not is_name_of_column(input_name):
                yield (
                    f"`{input_name}` can't be an input, as not all warehouses read it as a column. Use a different name for it."
                )
        yield from self._metric_checker.find_problems(dimension)
        problem = find_expr_problem(dimension.expr, input_names)
        if problem is not None:
            yield f"{problem} The `expr` is: {dimension.expr}"

    def _find_problems_with_dimension(self, entity_name: str, input_name: str) -> Iterable[str]:
        names = (entity_name, input_name)
        definitions = self._definitions.get(names, ())
        if names in self._top_level_names:
            yield f"`{input_name}` is also a top-level dimension, which can't be an input yet. Use the inputs of that one."
        elif len(definitions) == 0 and self._metric_checker.has_metric(input_name):
            yield f"`{input_name}` is a metric and not a dimension of `{entity_name}`. List it in `metrics`."
        elif len(definitions) == 0:
            available_names = ", ".join(
                f"`{name}`"
                for (other_entity_name, name), other_definitions in sorted(self._definitions.items())
                if other_entity_name == entity_name
                and len(other_definitions) == 1
                and other_definitions[0][1].type is DimensionType.CATEGORICAL
            )
            yield (
                f"`{input_name}` isn't a dimension of `{entity_name}`. Write a name without an entity, and only of a dimension "
                f"that belongs to `{entity_name}` itself: {available_names or 'there is none'}."
            )
        elif len(definitions) > 1:
            model_names = " and ".join(f"`{model_name}`" for model_name, _ in definitions)
            yield (
                f"`{input_name}` isn't clear, as it's defined in the semantic models {model_names}. Use a different name for "
                f"one of them."
            )
        else:
            ((model_name, input_dimension),) = definitions
            if input_dimension.type is not DimensionType.CATEGORICAL:
                yield f"`{input_name}` is a time, which can't be an input yet. Use a categorical dimension."
            if (entity_name, model_name) in self._names_without_key and input_dimension.measure is None:
                yield (
                    f"`{input_name}` is in semantic model `{model_name}`, which has `primary_entity: {entity_name}` without a "
                    f"column for it. Add it to its `entities`, with the column in `expr`."
                )
