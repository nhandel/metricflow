from __future__ import annotations

from typing import Generic, List, Sequence

from ehat_semantic_interfaces.protocols import SemanticManifestT, SemanticModel
from ehat_semantic_interfaces.references import SemanticModelElementReference
from ehat_semantic_interfaces.validations.shared_measure_and_metric_helpers import (
    SharedMeasureAndMetricHelpers,
)
from ehat_semantic_interfaces.validations.validator_helpers import (
    FileContext,
    SemanticManifestValidationRule,
    SemanticModelElementContext,
    SemanticModelElementType,
    SemanticModelValidationHelpers,
    ValidationError,
    ValidationIssue,
    validate_safely,
)


class AggregationTimeDimensionRule(SemanticManifestValidationRule[SemanticManifestT], Generic[SemanticManifestT]):
    """Checks that the agg time dimension for a measure points to a valid time dimension in the semantic model."""

    @staticmethod
    @validate_safely(whats_being_done="checking aggregation time dimension for semantic models in the model")
    def validate_manifest(semantic_manifest: SemanticManifestT) -> Sequence[ValidationIssue]:  # noqa: D102
        issues: List[ValidationIssue] = []
        for semantic_model in semantic_manifest.semantic_models:
            issues.extend(AggregationTimeDimensionRule._validate_semantic_model(semantic_manifest, semantic_model))

        return issues

    @staticmethod
    @validate_safely(whats_being_done="checking aggregation time dimension for a semantic model")
    def _validate_semantic_model(
        semantic_manifest: SemanticManifestT, semantic_model: SemanticModel
    ) -> Sequence[ValidationIssue]:
        issues: List[ValidationIssue] = []

        for measure in semantic_model.measures:
            measure_context = SemanticModelElementContext(
                file_context=FileContext.from_metadata(metadata=semantic_model.metadata),
                semantic_model_element=SemanticModelElementReference(
                    semantic_model_name=semantic_model.name, element_name=measure.name
                ),
                element_type=SemanticModelElementType.MEASURE,
            )
            time_dimension_name = SharedMeasureAndMetricHelpers.find_agg_time_dimension_name(semantic_model, measure)
            if time_dimension_name is None:
                metric_names = tuple(
                    metric.name
                    for metric in semantic_manifest.metrics
                    if measure.reference in SharedMeasureAndMetricHelpers.get_direct_measure_references(metric)
                )
                # A dimension can use the measure without a date.
                if len(metric_names) > 0:
                    issues.append(
                        ValidationError(
                            context=measure_context,
                            message=f"In semantic model '{semantic_model.name}', measure '{measure.name}' needs an aggregation "
                            f"time dimension, as it's used by metric '{metric_names[0]}'. Set `agg_time_dimension` in the "
                            f"measure, or in the `defaults` of the semantic model.",
                        )
                    )
                continue
            if not SemanticModelValidationHelpers.time_dimension_in_model(
                time_dimension_name=time_dimension_name, semantic_model=semantic_model
            ):
                issues.append(
                    ValidationError(
                        context=measure_context,
                        message=f"In semantic model '{semantic_model.name}', measure '{measure.name}' has the "
                        f"aggregation time dimension set to '{time_dimension_name}', "
                        f"which is not a valid time dimension in the semantic model",
                    )
                )

        return issues
