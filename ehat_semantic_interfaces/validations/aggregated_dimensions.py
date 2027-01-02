from __future__ import annotations

import logging
from collections import defaultdict
from typing import Dict, Generic, Iterable, List, Sequence, Set, Tuple

from ehat_semantic_interfaces.aggregated_dimensions import (
    find_aggregated_dimensions,
    find_foreign_entity,
    find_measure,
    find_reason_for_many_versions,
    find_row_key,
)
from ehat_semantic_interfaces.protocols import Dimension, Measure, SemanticManifestT, SemanticModel
from ehat_semantic_interfaces.references import MetricModelReference, SemanticModelElementReference
from ehat_semantic_interfaces.type_enums import AggregationType, DimensionType, EntityType
from ehat_semantic_interfaces.validations.validator_helpers import (
    FileContext,
    MetricContext,
    SemanticManifestValidationRule,
    SemanticModelElementContext,
    SemanticModelElementType,
    ValidationError,
    ValidationIssue,
    validate_safely,
)

logger = logging.getLogger(__name__)


class AggregatedDimensionRule(SemanticManifestValidationRule[SemanticManifestT], Generic[SemanticManifestT]):
    """Checks the dimensions with a `measure`, which are calculated from many rows.

    `MeasureAggregationRule` checks the settings of the measure itself.
    """

    @staticmethod
    @validate_safely(whats_being_done="checking the dimensions that are calculated from many rows")
    def validate_manifest(semantic_manifest: SemanticManifestT) -> Sequence[ValidationIssue]:  # noqa: D102
        issues: List[ValidationIssue] = []
        name_to_model = {semantic_model.name: semantic_model for semantic_model in semantic_manifest.semantic_models}
        for semantic_model in semantic_manifest.semantic_models:
            for dimension in semantic_model.dimensions:
                if dimension.measure is None and dimension.entity is None:
                    continue
                problems = (
                    *AggregatedDimensionRule._find_problems_with_settings(dimension),
                    *AggregatedDimensionRule._find_problems_with_measure(dimension, semantic_model, semantic_manifest),
                    *AggregatedDimensionRule._find_problems_with_rows(dimension, semantic_model),
                )
                issues.extend(
                    ValidationError(
                        context=AggregatedDimensionRule._create_context(dimension, semantic_model.name),
                        message=f"Dimension `{dimension.name}` in semantic model `{semantic_model.name}` isn't valid. {problem}",
                    )
                    for problem in problems
                )

        issues.extend(AggregatedDimensionRule._find_repeated_names(semantic_manifest))

        # `SemanticModelDefaultsRule` and `AggregationTimeDimensionRule` check the defaults and the measures.
        for metric in semantic_manifest.metrics:
            params = metric.type_params.metric_aggregation_params
            metric_model = name_to_model.get(params.semantic_model) if params is not None else None
            if params is None or metric_model is None:
                continue
            if any(
                dimension.name == params.agg_time_dimension and dimension.measure is not None
                for dimension in metric_model.dimensions
            ):
                issues.append(
                    ValidationError(
                        context=MetricContext(
                            file_context=FileContext.from_metadata(metadata=metric.metadata),
                            metric=MetricModelReference(metric_name=metric.name),
                        ),
                        message=f"Metric `{metric.name}` has the `agg_time_dimension` `{params.agg_time_dimension}`, which "
                        f"is calculated from many rows. Use a date of the rows in semantic model `{metric_model.name}`.",
                    )
                )
        return issues

    @staticmethod
    def _find_repeated_names(semantic_manifest: SemanticManifestT) -> Iterable[ValidationIssue]:
        """Check that e.g. `order__is_gift` has one definition, as it's used for every table that has the key of an order."""
        name_to_models: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
        for semantic_model in semantic_manifest.semantic_models:
            # A foreign entity isn't in the names of the semantic model's own dimensions, and only those can have a role.
            entity_names = {entity.name for entity in semantic_model.entities if entity.type is not EntityType.FOREIGN}
            if semantic_model.primary_entity is not None:
                entity_names.add(semantic_model.primary_entity)
            for dimension in semantic_model.dimensions:
                if dimension.measure is None:
                    for entity_name in entity_names:
                        name_to_models[(entity_name, dimension.name)].add(semantic_model.name)

        for aggregated_dimension in find_aggregated_dimensions(semantic_manifest.semantic_models):
            entity_name = aggregated_dimension.entity.name
            dimension = aggregated_dimension.dimension
            model_name = aggregated_dimension.semantic_model.name
            other_model_names = name_to_models[(entity_name, dimension.name)]
            if other_model_names:
                others = " and ".join(f"`{other_model_name}`" for other_model_name in sorted(other_model_names))
                yield ValidationError(
                    context=AggregatedDimensionRule._create_context(dimension, model_name),
                    message=f"The name `{entity_name}__{dimension.name}` has more than one definition: in semantic model "
                    f"`{model_name}` with a `measure`, and in {others}. Use a different name for one of them.",
                )
            # Also compare the next ones to this one.
            other_model_names.add(model_name)

    @staticmethod
    def _create_context(dimension: Dimension, model_name: str) -> SemanticModelElementContext:
        return SemanticModelElementContext(
            file_context=FileContext.from_metadata(metadata=dimension.metadata),
            semantic_model_element=SemanticModelElementReference(
                semantic_model_name=model_name, element_name=dimension.name
            ),
            element_type=SemanticModelElementType.DIMENSION,
        )

    @staticmethod
    def _find_problems_with_settings(dimension: Dimension) -> Iterable[str]:
        if dimension.entity is None:
            yield "With a `measure`, it also needs an `entity` that the value is for, such as `entity: order`."
        if dimension.measure is None:
            yield "With an `entity`, it also needs a `measure`. Without both, it describes the primary entity."
        elif dimension.expr is not None:
            yield "It can't have an `expr` next to `measure`. Put the SQL in the measure."
        if dimension.is_partition or dimension.validity_params is not None:
            yield "With a `measure`, it can't be a partition or a part of a validity window."

    @staticmethod
    def _find_problems_with_measure(
        dimension: Dimension, semantic_model: SemanticModel, semantic_manifest: SemanticManifestT
    ) -> Iterable[str]:
        if dimension.measure is None:
            return
        # `ElementConsistencyRule` has an error for this too, but it doesn't say what to change.
        for other_model in semantic_manifest.semantic_models:
            if find_measure(other_model, dimension.name) is not None:
                yield f"Semantic model `{other_model.name}` has a measure with the same name. Rename one of them."
        measure = find_measure(semantic_model, dimension.measure)
        if measure is None:
            yield f"Semantic model `{semantic_model.name}` has no measure `{dimension.measure}`." + "".join(
                f" It's in `{other_model.name}`, but a dimension can only use a measure of the same semantic model."
                for other_model in semantic_manifest.semantic_models
                if find_measure(other_model, dimension.measure) is not None
            )
            return

        agg = measure.agg
        for setting in AggregatedDimensionRule._find_settings_for_metrics(measure):
            yield f"Measure `{measure.name}` has `{setting}`, which only works for metrics. Use another measure."
        if agg is AggregationType.SUM_BOOLEAN:
            yield f"Measure `{measure.name}` has `agg: sum_boolean`. Use a measure with `agg: count` and a `where` instead."
        elif dimension.type is DimensionType.TIME and not (
            agg.uses_one_row or agg in (AggregationType.MIN, AggregationType.MAX)
        ):
            yield (
                f"Measure `{measure.name}` has `agg: {agg.value}`, which isn't a time. Use `type: categorical`, or a measure "
                "with `min`, `max`, `min_by` or `max_by`."
            )
        if agg.uses_one_row and find_row_key(semantic_model) is None:
            yield (
                f"`{agg.value}` needs a primary or unique entity with a column in semantic model `{semantic_model.name}`, so "
                "that it's always the same row if several have the same `order_by`."
            )

    @staticmethod
    def _find_settings_for_metrics(measure: Measure) -> Iterable[str]:
        """Return the settings that would change the value, e.g. for a percentile that isn't exact."""
        if measure.non_additive_dimension is not None:
            yield "non_additive_dimension"
        if measure.agg_params is not None and measure.agg_params.use_discrete_percentile:
            yield "use_discrete_percentile"
        if measure.agg_params is not None and measure.agg_params.use_approximate_percentile:
            yield "use_approximate_percentile"

    @staticmethod
    def _find_problems_with_rows(dimension: Dimension, semantic_model: SemanticModel) -> Iterable[str]:
        reason = find_reason_for_many_versions(semantic_model)
        if reason is not None:
            yield f"Semantic model `{semantic_model.name}` {reason}, so an entity has too many rows in it."
        if dimension.entity is not None and find_foreign_entity(semantic_model, dimension.entity) is None:
            names = ", ".join(
                f"`{entity.reference.element_name}`"
                for entity in semantic_model.entities
                if entity.type is EntityType.FOREIGN
            )
            yield (
                f"`entity: {dimension.entity}` has to be a foreign entity of semantic model `{semantic_model.name}`, or its "
                f"role. It has {names or 'none'}."
            )
