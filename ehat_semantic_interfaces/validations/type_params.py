from __future__ import annotations

import logging
from typing import Generic, Iterable, List, Mapping, Optional, Sequence, Set

from ehat_semantic_interfaces.parsing.parse_errors import suggest_name
from ehat_semantic_interfaces.protocols import Metric, MetricInput, SemanticManifest, SemanticManifestT
from ehat_semantic_interfaces.references import MetricModelReference, SemanticModelElementReference
from ehat_semantic_interfaces.type_enums import DimensionType, MetricType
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

# The fields in `type_params` that change what a metric of the type returns.
METRIC_TYPE_TO_FIELDS: Mapping[MetricType, Set[str]] = {
    MetricType.SIMPLE: {"measure", "metric_aggregation_params", "expr", "join_to_timespine"},
    MetricType.RATIO: {"numerator", "denominator"},
    MetricType.DERIVED: {"expr", "metrics"},
    MetricType.CUMULATIVE: {"measure", "cumulative_type_params", "window", "grain_to_date"},
    MetricType.CONVERSION: {"conversion_type_params"},
}
# All types have these. A filter on a metric uses `fill_nulls_with`, e.g. for an order without the rows of a ratio. Loading a
# manifest writes `input_measures`, and the YAML schema doesn't have it.
FIELDS_OF_ALL_TYPES: Set[str] = {"fill_nulls_with", "is_private", "input_measures"}


def get_type_params(metric: Metric) -> Mapping[str, object]:
    """Return the fields that depend on the type of the metric, by the name that they have in a manifest."""
    type_params = metric.type_params
    return {
        "measure": type_params.measure,
        "numerator": type_params.numerator,
        "denominator": type_params.denominator,
        "expr": type_params.expr,
        "window": type_params.window,
        "grain_to_date": type_params.grain_to_date,
        "metrics": type_params.metrics,
        "conversion_type_params": type_params.conversion_type_params,
        "cumulative_type_params": type_params.cumulative_type_params,
        "metric_aggregation_params": type_params.metric_aggregation_params,
        "join_to_timespine": type_params.join_to_timespine,
    }


class UnusedFieldRule(SemanticManifestValidationRule[SemanticManifestT], Generic[SemanticManifestT]):
    """Checks that the type of a metric or dimension uses all fields that are set, and that simple metrics have a source."""

    @staticmethod
    @validate_safely(whats_being_done="checking that all fields of metrics and dimensions are used")
    def validate_manifest(semantic_manifest: SemanticManifestT) -> Sequence[ValidationIssue]:  # noqa: D102
        issues: List[ValidationIssue] = []
        semantic_model_names = {semantic_model.name for semantic_model in semantic_manifest.semantic_models}
        for metric in semantic_manifest.metrics:
            context = MetricContext(
                file_context=FileContext.from_metadata(metadata=metric.metadata),
                metric=MetricModelReference(metric_name=metric.name),
            )
            issues.extend(
                ValidationError(context=context, message=f"Metric `{metric.name}` {problem}")
                for problem in (
                    *UnusedFieldRule._find_unused_type_params(metric),
                    *UnusedFieldRule._find_unused_input_fields(metric),
                    *UnusedFieldRule._find_problems_with_source(metric, semantic_model_names),
                )
            )
        issues.extend(UnusedFieldRule._check_dimensions(semantic_manifest))
        return issues

    @staticmethod
    def _find_unused_type_params(metric: Metric) -> Iterable[str]:
        for field_name, value in get_type_params(metric).items():
            # A manifest in JSON can have empty fields.
            is_empty = value is None or value is False or value == [] or value == ""
            if is_empty or field_name in METRIC_TYPE_TO_FIELDS[metric.type]:
                continue
            types = [metric_type.value for metric_type, names in METRIC_TYPE_TO_FIELDS.items() if field_name in names]
            yield (
                f"is a {metric.type.value} metric, which doesn't use `{field_name}`. Remove it. Only "
                f"{' and '.join(types)} metrics use it."
            )

    @staticmethod
    def _find_unused_input_fields(metric: Metric) -> Iterable[str]:
        """Inputs of ratio and derived metrics use all fields."""
        type_params = metric.type_params
        cumulative_params = type_params.cumulative_type_params
        conversion_params = type_params.conversion_type_params
        # Each input with the alias of the measure that it replaces. Loading a manifest copies that one.
        inputs: List[tuple[Optional[MetricInput], Optional[str]]] = []
        if cumulative_params is not None:
            measure = type_params.measure
            inputs.append((cumulative_params.metric, measure.alias if measure is not None else None))
        if conversion_params is not None:
            for metric_input, measure in (
                (conversion_params.base_metric, conversion_params.base_measure),
                (conversion_params.conversion_metric, conversion_params.conversion_measure),
            ):
                inputs.append((metric_input, measure.alias if measure is not None else None))
        for metric_input, measure_alias in inputs:
            if metric_input is None:
                continue
            for field_name, is_unused in (
                ("offset_window", metric_input.offset_window is not None),
                ("offset_to_grain", metric_input.offset_to_grain is not None),
                ("alias", metric_input.alias is not None and metric_input.alias != measure_alias),
            ):
                if is_unused:
                    yield (
                        f"is a {metric.type.value} metric, which doesn't use the `{field_name}` of its input "
                        f"`{metric_input.name}`. Remove it. Only ratio and derived metrics use it."
                    )

    @staticmethod
    def _find_problems_with_source(metric: Metric, semantic_model_names: Set[str]) -> Iterable[str]:
        if metric.type is not MetricType.SIMPLE:
            return
        aggregation_params = metric.type_params.metric_aggregation_params
        if aggregation_params is None:
            if metric.type_params.measure is None:
                yield (
                    "is a simple metric, and it doesn't say what to calculate. Add `metric_aggregation_params` with a "
                    "`semantic_model` and an `agg`, or a `measure`."
                )
        elif aggregation_params.semantic_model not in semantic_model_names:
            yield (
                f"uses the semantic model `{aggregation_params.semantic_model}`, which doesn't exist. "
                f"{suggest_name(aggregation_params.semantic_model, semantic_model_names)}"
            )

    @staticmethod
    def _check_dimensions(semantic_manifest: SemanticManifest) -> Iterable[ValidationIssue]:
        for semantic_model in semantic_manifest.semantic_models:
            for dimension in semantic_model.dimensions:
                if dimension.type is DimensionType.CATEGORICAL and dimension.type_params is not None:
                    yield ValidationError(
                        context=SemanticModelElementContext(
                            file_context=FileContext.from_metadata(metadata=semantic_model.metadata),
                            semantic_model_element=SemanticModelElementReference(
                                semantic_model_name=semantic_model.name, element_name=dimension.name
                            ),
                            element_type=SemanticModelElementType.DIMENSION,
                        ),
                        message=f"Dimension `{dimension.name}` in semantic model `{semantic_model.name}` is categorical, "
                        "which doesn't use `type_params`. Remove them, or use `type: time`.",
                    )
