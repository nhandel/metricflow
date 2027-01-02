from __future__ import annotations

import itertools
from typing import Generic, List, Literal, Optional, Sequence, Set, Tuple, Union

from ehat_semantic_interfaces.implementations.metric import PydanticMetric
from ehat_semantic_interfaces.parsing.parse_errors import suggest_name
from ehat_semantic_interfaces.protocols import (
    ConversionTypeParams,
    Metric,
    MetricInputMeasure,
    MetricTimeWindow,
    SemanticManifest,
    SemanticManifestT,
    SemanticModel,
)
from ehat_semantic_interfaces.protocols.metadata import Metadata
from ehat_semantic_interfaces.protocols.metric import MetricInput
from ehat_semantic_interfaces.references import (
    MeasureReference,
    MetricModelReference,
    TimeDimensionReference,
)
from ehat_semantic_interfaces.transformations.convert_count import ConvertCountMetricToSumRule
from ehat_semantic_interfaces.type_enums import (
    AggregationType,
    MetricType,
    TimeGranularity,
)
from ehat_semantic_interfaces.validations.shared_measure_and_metric_helpers import (
    SharedMeasureAndMetricHelpers,
)
from ehat_semantic_interfaces.validations.unique_valid_name import UniqueAndValidNameRule
from ehat_semantic_interfaces.validations.validator_helpers import (
    FileContext,
    MetricContext,
    SemanticManifestValidationRule,
    ValidationError,
    ValidationIssue,
    ValidationWarning,
    validate_safely,
)

# Avoids breaking change from moving this class out of this file.
from ehat_semantic_interfaces.validations.where_filters import (
    WhereFiltersAreParseable,  # noQa
)

TEMP_CUSTOM_GRAIN_MSG = "Custom granularities are not supported for this field yet."


class MetricValidationRuleHelpers:
    """Helpers for metric validation rules."""

    @staticmethod
    def get_metric_from_manifest(metric_name: str, semantic_manifest: SemanticManifest) -> Optional[Metric]:
        """Get a metric from the manifest by name."""
        return next((metric for metric in semantic_manifest.metrics if metric.name == metric_name), None)

    # TODO add a function for default context.


class CumulativeMetricRule(SemanticManifestValidationRule[SemanticManifestT], Generic[SemanticManifestT]):
    """Checks that cumulative metrics are configured properly."""

    @classmethod
    def _validate_input(cls, metric: Metric, semantic_manifest: SemanticManifest) -> Sequence[ValidationIssue]:
        """Check that there is one input to accumulate, and that it is a simple metric."""
        issues: List[ValidationIssue] = []
        input_metric = (
            metric.type_params.cumulative_type_params.metric if metric.type_params.cumulative_type_params else None
        )
        # If there are two, `OneSourceRule` checks that they're the same.
        if metric.type_params.measure is None and input_metric is None:
            issues.append(
                ValidationError(
                    context=MetricContext(
                        file_context=FileContext.from_metadata(metadata=metric.metadata),
                        metric=MetricModelReference(metric_name=metric.name),
                    ),
                    message=f"Cumulative metric '{metric.name}' must have either a measure or a metric as inputs. "
                    "Please add one of them.",
                )
            )

        if input_metric is not None:
            referenced_metric = MetricValidationRuleHelpers.get_metric_from_manifest(
                input_metric.name, semantic_manifest
            )
            if referenced_metric is None or referenced_metric.type != MetricType.SIMPLE:
                problem = "does not exist" if referenced_metric is None else "is not a simple metric"
                issues.append(
                    ValidationError(
                        context=MetricContext(
                            file_context=FileContext.from_metadata(metadata=metric.metadata),
                            metric=MetricModelReference(metric_name=metric.name),
                        ),
                        message=f"Metric '{input_metric.name}' {problem}, so it cannot be used as an input for "
                        f"cumulative metric '{metric.name}'.",
                    )
                )
        return issues

    @classmethod
    @validate_safely(whats_being_done="running model validation ensuring cumulative metrics are valid")
    def validate_manifest(cls, semantic_manifest: SemanticManifestT) -> Sequence[ValidationIssue]:  # noqa: D102
        issues: List[ValidationIssue] = []

        custom_granularity_names = {
            granularity.name
            for time_spine in semantic_manifest.project_configuration.time_spines
            for granularity in time_spine.custom_granularities
        }
        standard_granularities = {item.value.lower() for item in TimeGranularity}

        for metric in semantic_manifest.metrics or []:
            if metric.type != MetricType.CUMULATIVE:
                continue

            issues.extend(cls._validate_input(metric=metric, semantic_manifest=semantic_manifest))

            metric_context = MetricContext(
                file_context=FileContext.from_metadata(metadata=metric.metadata),
                metric=MetricModelReference(metric_name=metric.name),
            )

            type_params = metric.type_params
            cumulative_params = type_params.cumulative_type_params
            if cumulative_params is not None:
                grain_to_date_or_none = type_params.grain_to_date.value if type_params.grain_to_date else None
                for field_name, old_value, value in (
                    ("window", type_params.window, cumulative_params.window),
                    ("grain_to_date", grain_to_date_or_none, cumulative_params.grain_to_date),
                ):
                    if old_value and value and old_value != value:
                        issues.append(
                            ValidationError(
                                context=metric_context,
                                message=(
                                    f"Got differing values for `{field_name}` on cumulative metric '{metric.name}'. In "
                                    f"`type_params.{field_name}`, got '{old_value}'. In "
                                    f"`type_params.cumulative_type_params.{field_name}`, got '{value}'. Please remove the "
                                    f"value from `type_params.{field_name}`."
                                ),
                            )
                        )

            window = metric.type_params.window
            if metric.type_params.cumulative_type_params and metric.type_params.cumulative_type_params.window:
                window = metric.type_params.cumulative_type_params.window
            grain_to_date = metric.type_params.grain_to_date.value if metric.type_params.grain_to_date else None
            if metric.type_params.cumulative_type_params and metric.type_params.cumulative_type_params.grain_to_date:
                grain_to_date = metric.type_params.cumulative_type_params.grain_to_date

            if grain_to_date and grain_to_date not in standard_granularities:
                issues.append(
                    ValidationError(
                        context=metric_context,
                        message=(
                            f"Invalid time granularity found in `grain_to_date`: '{grain_to_date}'. "
                            f"{TEMP_CUSTOM_GRAIN_MSG}"
                        ),
                    )
                )

            if window and grain_to_date:
                issues.append(
                    ValidationError(
                        context=metric_context,
                        message="Both window and grain_to_date set for cumulative metric. Please set one or the other.",
                    )
                )

            if window:
                issues.extend(
                    cls.validate_metric_time_window(
                        metric_context=metric_context, window=window, custom_granularities=custom_granularity_names
                    )
                )

        return issues

    @classmethod
    def validate_metric_time_window(
        cls,
        metric_context: MetricContext,
        window: MetricTimeWindow,
        custom_granularities: Set[str],
        allow_custom: bool = False,
        is_offset: bool = False,
    ) -> Sequence[ValidationIssue]:
        """Check the granularity and the length of the window. An offset can be 0 periods, but other windows can't."""
        issues: List[ValidationIssue] = []

        standard_granularities = {item.value.lower() for item in TimeGranularity}
        valid_granularities = custom_granularities | standard_granularities
        window_granularity = window.granularity
        if window_granularity.endswith("s") and window_granularity[:-1] in valid_granularities:
            # months -> month
            window_granularity = window_granularity[:-1]

        msg = f"Invalid time granularity '{window_granularity}' in window: '{window.window_string}'"
        if window_granularity not in valid_granularities:
            issues.append(
                ValidationError(
                    context=metric_context,
                    message=msg,
                )
            )
        elif not allow_custom and (window_granularity not in standard_granularities):
            issues.append(
                ValidationError(
                    context=metric_context,
                    message=msg + " " + TEMP_CUSTOM_GRAIN_MSG,
                )
            )

        if not is_offset and window.count < 1:
            issues.append(
                ValidationError(
                    context=metric_context,
                    message=f"A window must cover at least one period, but got '{window.window_string}'.",
                )
            )

        return issues


def _differ_but_share_a_name(left: MetricInput, right: MetricInput) -> bool:
    """Return whether two inputs hold different values but have the same column name after aggregation."""
    # An alias such as TOTAL can collide with the unaliased metric total.
    left_name = left.post_aggregation_reference.element_name
    right_name = right.post_aggregation_reference.element_name
    if left_name.casefold() != right_name.casefold():
        return False

    def filter_templates(item: MetricInput) -> tuple[str, ...]:
        return tuple(f.where_sql_template for f in item.filter.where_filters) if item.filter else ()

    def offset(item: MetricInput) -> Optional[tuple[int, str]]:
        window = item.offset_window
        return (window.count, window.granularity) if window else None

    # The planner projects separate columns even for an explicit alias matching the other input's name.
    return not (
        left.name == right.name
        and left.alias == right.alias
        and filter_templates(left) == filter_templates(right)
        and offset(left) == offset(right)
        and left.offset_to_grain == right.offset_to_grain
    )


class RatioMetricRule(SemanticManifestValidationRule[SemanticManifestT], Generic[SemanticManifestT]):
    """Require unambiguous column names for ratio inputs."""

    @staticmethod
    def input_alias_error(metric: Metric) -> Optional[ValidationError]:
        """Check the names used to reference the two inputs after aggregation."""
        if metric.type is not MetricType.RATIO:
            return None
        numerator = metric.type_params.numerator
        denominator = metric.type_params.denominator
        if numerator is None or denominator is None:
            return None

        def error(message: str) -> ValidationError:
            return ValidationError(
                context=MetricContext(
                    file_context=FileContext.from_metadata(metric.metadata),
                    metric=MetricModelReference(metric_name=metric.name),
                ),
                message=f"Ratio metric '{metric.name}' {message}",
            )

        for role, alias in (("numerator", numerator.alias), ("denominator", denominator.alias)):
            # Check the whole Unicode identifier, allowing $ only after the first character (e.g. total$usd).
            if alias is not None and (alias.startswith("$") or not alias.replace("$", "_").isidentifier()):
                return error(f"has invalid {role} alias {alias!r}. Use an unquoted SQL identifier.")

        if not _differ_but_share_a_name(numerator, denominator):
            return None

        return error(
            f"has a numerator '{numerator.post_aggregation_reference.element_name}' and denominator "
            f"'{denominator.post_aggregation_reference.element_name}' that resolve to the same column. "
            "Give one input a distinct alias."
        )

    @classmethod
    @validate_safely(whats_being_done="checking ratio input aliases")
    def validate_manifest(cls, semantic_manifest: SemanticManifestT) -> Sequence[ValidationIssue]:  # noqa: D102
        errors = (cls.input_alias_error(metric) for metric in semantic_manifest.metrics)
        return [error for error in errors if error is not None]


class DerivedMetricRule(SemanticManifestValidationRule[SemanticManifestT], Generic[SemanticManifestT]):
    """Checks that derived metrics are configured properly."""

    @staticmethod
    @validate_safely(whats_being_done="checking that the alias set are not unique and distinct")
    def _validate_alias_collision(metric: Metric) -> Sequence[ValidationIssue]:
        issues: List[ValidationIssue] = []

        if metric.type == MetricType.DERIVED:
            metric_context = MetricContext(
                file_context=FileContext.from_metadata(metadata=metric.metadata),
                metric=MetricModelReference(metric_name=metric.name),
            )
            input_metrics = metric.type_params.metrics or []
            used_names = {input_metric.name for input_metric in input_metrics}
            for input_metric in input_metrics:
                if input_metric.alias:
                    issues += UniqueAndValidNameRule.check_valid_name(input_metric.alias, metric_context)
                    if input_metric.alias in used_names:
                        issues.append(
                            ValidationError(
                                context=metric_context,
                                message=f"Alias '{input_metric.alias}' for input metric: '{input_metric.name}' is "
                                "already being used. Please choose another alias.",
                            )
                        )
            if not issues:
                issues += [
                    ValidationError(
                        context=metric_context,
                        message=f"Derived metric '{metric.name}' has different inputs that are both named "
                        f"'{left.post_aggregation_reference.element_name}'. Give one input a distinct alias.",
                    )
                    for left, right in itertools.combinations(input_metrics, 2)
                    if _differ_but_share_a_name(left, right)
                ]
        return issues

    @staticmethod
    @validate_safely(whats_being_done="checking that the input metrics exist")
    def _validate_input_metrics_exist(semantic_manifest: SemanticManifest) -> Sequence[ValidationIssue]:
        issues: List[ValidationIssue] = []

        all_metrics = {m.name for m in semantic_manifest.metrics}
        for metric in semantic_manifest.metrics:
            metric_context = MetricContext(
                file_context=FileContext.from_metadata(metadata=metric.metadata),
                metric=MetricModelReference(metric_name=metric.name),
            )
            if metric.type == MetricType.DERIVED:
                if not metric.type_params.metrics:
                    issues.append(
                        ValidationError(
                            context=metric_context,
                            message=f"No input metrics found for derived metric '{metric.name}'. "
                            "Please add metrics to type_params.metrics.",
                        )
                    )
                for input_metric in metric.type_params.metrics or []:
                    if input_metric.name not in all_metrics:
                        issues.append(
                            ValidationError(
                                context=metric_context,
                                message=f"For metric: {metric.name}, input metric: '{input_metric.name}' does not "
                                "exist as a configured metric in the model.",
                            )
                        )
        return issues

    @staticmethod
    @validate_safely(whats_being_done="checking that input metric time offset params are valid")
    def _validate_time_offset_params(metric: Metric, custom_granularities: Set[str]) -> Sequence[ValidationIssue]:
        issues: List[ValidationIssue] = []

        standard_granularities = {item.value.lower() for item in TimeGranularity}

        metric_context = MetricContext(
            file_context=FileContext.from_metadata(metadata=metric.metadata),
            metric=MetricModelReference(metric_name=metric.name),
        )
        for input_metric in SharedMeasureAndMetricHelpers.get_metric_inputs(metric):
            if input_metric.offset_window:
                issues += CumulativeMetricRule.validate_metric_time_window(
                    metric_context=metric_context,
                    window=input_metric.offset_window,
                    custom_granularities=custom_granularities,
                    allow_custom=True,
                    is_offset=True,
                )
            if input_metric.offset_to_grain and input_metric.offset_to_grain.lower() not in standard_granularities:
                issues.append(
                    ValidationError(
                        context=metric_context,
                        message=(
                            f"Invalid time granularity found in `offset_to_grain`: '{input_metric.offset_to_grain}'. "
                            f"{TEMP_CUSTOM_GRAIN_MSG}"
                        ),
                    )
                )
            if input_metric.offset_window and input_metric.offset_to_grain:
                issues.append(
                    ValidationError(
                        context=metric_context,
                        message=f"Both offset_window and offset_to_grain set for metric '{metric.name}' on "
                        f"input metric '{input_metric.name}'. Please set one or the other.",
                    )
                )

        return issues

    @staticmethod
    @validate_safely(whats_being_done="checking that the expr field uses the input metrics")
    def _validate_expr(metric: Metric) -> Sequence[ValidationIssue]:
        issues: List[ValidationIssue] = []

        if metric.type == MetricType.DERIVED:
            if not metric.type_params.expr:
                issues.append(
                    ValidationWarning(
                        context=MetricContext(
                            file_context=FileContext.from_metadata(metadata=metric.metadata),
                            metric=MetricModelReference(metric_name=metric.name),
                        ),
                        message=f"No `expr` set for derived metric {metric.name}. "
                        "Please add an `expr` that references all input metrics.",
                    )
                )
            else:
                for input_metric in metric.type_params.metrics or []:
                    name = input_metric.alias or input_metric.name
                    if name not in metric.type_params.expr:
                        issues.append(
                            ValidationWarning(
                                context=MetricContext(
                                    file_context=FileContext.from_metadata(metadata=metric.metadata),
                                    metric=MetricModelReference(metric_name=metric.name),
                                ),
                                message=f"Input metric '{name}' is not used in `expr`: '{metric.type_params.expr}' for "
                                f"derived metric '{metric.name}'. Please update the `expr` or remove the input metric.",
                            )
                        )

        return issues

    @staticmethod
    @validate_safely(
        whats_being_done="running model validation ensuring derived metrics properties are configured properly"
    )
    def validate_manifest(semantic_manifest: SemanticManifestT) -> Sequence[ValidationIssue]:  # noqa: D102
        issues: List[ValidationIssue] = []

        custom_granularity_names = {
            granularity.name
            for time_spine in semantic_manifest.project_configuration.time_spines
            for granularity in time_spine.custom_granularities
        }

        issues += DerivedMetricRule._validate_input_metrics_exist(semantic_manifest=semantic_manifest)
        for metric in semantic_manifest.metrics or []:
            issues += DerivedMetricRule._validate_alias_collision(metric=metric)
            issues += DerivedMetricRule._validate_time_offset_params(
                metric=metric, custom_granularities=custom_granularity_names
            )
            issues += DerivedMetricRule._validate_expr(metric=metric)
        return issues


class ConversionMetricRule(SemanticManifestValidationRule[SemanticManifestT], Generic[SemanticManifestT]):
    """Checks that conversion metrics are configured properly."""

    @staticmethod
    def _validate_measure_xor_metric_for_each_input(metric: Metric) -> Sequence[ValidationIssue]:
        issues: List[ValidationIssue] = []

        if metric.type_params.conversion_type_params is None:
            return issues

        conversion_type_params = PydanticMetric.get_checked_conversion_type_params(metric=metric)
        base_measure = conversion_type_params.base_measure
        base_metric = conversion_type_params.base_metric
        # If there are two, `OneSourceRule` checks that they're the same.
        if base_measure is None and base_metric is None:
            issues.append(
                ValidationError(
                    context=MetricContext(
                        file_context=FileContext.from_metadata(metadata=metric.metadata),
                        metric=MetricModelReference(metric_name=metric.name),
                    ),
                    message=f"Conversion metric '{metric.name}' must have either a base measure or a base metric "
                    "as inputs. Please add one of them.",
                )
            )

        conversion_measure = metric.type_params.conversion_type_params.conversion_measure
        conversion_metric = metric.type_params.conversion_type_params.conversion_metric
        if conversion_measure is None and conversion_metric is None:
            issues.append(
                ValidationError(
                    context=MetricContext(
                        file_context=FileContext.from_metadata(metadata=metric.metadata),
                        metric=MetricModelReference(metric_name=metric.name),
                    ),
                    message=f"Conversion metric '{metric.name}' must have either a conversion measure or "
                    "a conversion metric as inputs. Please add one of them.",
                )
            )

        # Matching requires separate numerator and denominator columns. Reusing the same input
        # with different filters still produces a single column, even with different reference aliases.
        if (base_metric and conversion_metric and base_metric.name == conversion_metric.name) or (
            not base_metric
            and not conversion_metric
            and base_measure
            and conversion_measure
            # These are the features that distinguish generated simple metrics for a measure.
            and base_measure.name == conversion_measure.name
            and base_measure.fill_nulls_with == conversion_measure.fill_nulls_with
            and base_measure.join_to_timespine == conversion_measure.join_to_timespine
        ):
            issues.append(
                ValidationError(
                    context=MetricContext(
                        file_context=FileContext.from_metadata(metadata=metric.metadata),
                        metric=MetricModelReference(metric_name=metric.name),
                    ),
                    message=f"Conversion metric '{metric.name}' requires distinct base and conversion inputs.",
                )
            )

        return issues

    @staticmethod
    @validate_safely(whats_being_done="checking that the params of metric are valid if it is a conversion metric")
    def _validate_type_params(
        metric: Metric, conversion_type_params: ConversionTypeParams, custom_granularity_names: Set[str]
    ) -> Sequence[ValidationIssue]:
        issues: List[ValidationIssue] = []

        window = conversion_type_params.window
        if window:
            issues += CumulativeMetricRule.validate_metric_time_window(
                metric_context=MetricContext(
                    file_context=FileContext.from_metadata(metadata=metric.metadata),
                    metric=MetricModelReference(metric_name=metric.name),
                ),
                window=window,
                custom_granularities=custom_granularity_names,
            )

        return issues

    @staticmethod
    @validate_safely(whats_being_done="checks that the entity exists in the base/conversion semantic model")
    def _validate_entity_exists(
        metric: Metric, entity: str, base_semantic_model: SemanticModel, conversion_semantic_model: SemanticModel
    ) -> Sequence[ValidationIssue]:
        issues: List[ValidationIssue] = []

        if entity not in {entity.reference.element_name for entity in base_semantic_model.entities}:
            issues.append(
                ValidationError(
                    context=MetricContext(
                        file_context=FileContext.from_metadata(metadata=metric.metadata),
                        metric=MetricModelReference(metric_name=metric.name),
                    ),
                    message=f"Entity: {entity} not found in base semantic model: {base_semantic_model.name}.",
                )
            )
        if entity not in {entity.reference.element_name for entity in conversion_semantic_model.entities}:
            issues.append(
                ValidationError(
                    context=MetricContext(
                        file_context=FileContext.from_metadata(metadata=metric.metadata),
                        metric=MetricModelReference(metric_name=metric.name),
                    ),
                    message=f"Entity: {entity} not found in "
                    f"conversion semantic model: {conversion_semantic_model.name}.",
                )
            )
        return issues

    @staticmethod
    def _validate_agg_and_expr(
        agg_type: AggregationType,
        expr: Optional[str],
        input_name: str,
        input_object_type: Literal["Measure", "Metric"],
        main_metric: Metric,
    ) -> Sequence[ValidationIssue]:
        issues: List[ValidationIssue] = []
        if (
            agg_type != AggregationType.COUNT
            and agg_type != AggregationType.COUNT_DISTINCT
            and not (agg_type == AggregationType.SUM and ConvertCountMetricToSumRule.is_count_expression(expr))
        ):
            issues.append(
                ValidationError(
                    context=MetricContext(
                        file_context=FileContext.from_metadata(metadata=main_metric.metadata),
                        metric=MetricModelReference(metric_name=main_metric.name),
                    ),
                    message=f"For conversion metrics, the input {input_object_type.lower()} must be "
                    f"COUNT/SUM(1)/COUNT_DISTINCT. {input_object_type} '{input_name}' is agg type: {agg_type}, "
                    "and a conversion metric needs a number of events.",
                )
            )
        return issues

    @staticmethod
    @validate_safely(whats_being_done="checks that the provided measures are valid for conversion metrics")
    def _validate_measures(
        metric: Metric, base_semantic_model: SemanticModel, conversion_semantic_model: SemanticModel
    ) -> Sequence[ValidationIssue]:
        issues: List[ValidationIssue] = []

        def _validate_measure(
            input_measure: MetricInputMeasure,
            semantic_model: SemanticModel,
        ) -> None:
            measure = None
            for model_measure in semantic_model.measures:
                if model_measure.reference == input_measure.measure_reference:
                    measure = model_measure
                    break

            assert measure, f"Measure '{model_measure.name}' wasn't found in semantic model '{semantic_model.name}'"

            issues.extend(
                ConversionMetricRule._validate_agg_and_expr(
                    agg_type=measure.agg,
                    expr=measure.expr,
                    input_name=measure.name,
                    input_object_type="Measure",
                    main_metric=metric,
                )
            )

        conversion_type_params = PydanticMetric.get_checked_conversion_type_params(metric=metric)
        if conversion_type_params.base_measure is not None and conversion_type_params.base_metric is None:
            # TODO SL-4116, SL-4188: mimic this validation for base_metric
            _validate_measure(
                input_measure=conversion_type_params.base_measure,
                semantic_model=base_semantic_model,
            )
        if conversion_type_params.conversion_measure is not None and conversion_type_params.conversion_metric is None:
            # TODO SL-4116, SL-4188: mimic this validation for conversion_metric
            _validate_measure(
                input_measure=conversion_type_params.conversion_measure,
                semantic_model=conversion_semantic_model,
            )
        return issues

    @staticmethod
    def _validate_metrics(
        metric: Metric,
        semantic_manifest: SemanticManifest,
    ) -> Sequence[ValidationIssue]:
        issues: List[ValidationIssue] = []

        def _validate_metric(
            input_metric: MetricInput,
            semantic_manifest: SemanticManifest,
        ) -> None:
            metric = MetricValidationRuleHelpers.get_metric_from_manifest(input_metric.name, semantic_manifest)

            assert metric, f"Metric '{input_metric.name}' was not found.'"
            agg_params = metric.type_params.metric_aggregation_params
            assert agg_params, f"Metric '{input_metric.name}' is missing aggregation parameters "
            "such as the type of aggregation."

            issues.extend(
                ConversionMetricRule._validate_agg_and_expr(
                    agg_type=agg_params.agg,
                    expr=metric.type_params.expr,
                    input_name=metric.name,
                    input_object_type="Metric",
                    main_metric=metric,
                )
            )

        conversion_type_params = PydanticMetric.get_checked_conversion_type_params(metric=metric)
        if conversion_type_params.base_metric is not None:
            _validate_metric(
                input_metric=conversion_type_params.base_metric,
                semantic_manifest=semantic_manifest,
            )
        if conversion_type_params.conversion_metric is not None:
            _validate_metric(
                input_metric=conversion_type_params.conversion_metric,
                semantic_manifest=semantic_manifest,
            )
        return issues

    @staticmethod
    @validate_safely(whats_being_done="checks that the provided constant properties are valid")
    def _validate_constant_properties(
        metric: Metric, base_semantic_model: SemanticModel, conversion_semantic_model: SemanticModel
    ) -> Sequence[ValidationIssue]:
        issues: List[ValidationIssue] = []

        def _elements_in_model(references: List[str], semantic_model: SemanticModel) -> None:
            linkable_elements = [entity.reference.element_name for entity in semantic_model.entities] + [
                dimension.name for dimension in semantic_model.dimensions if dimension.measure is None
            ]
            for reference in references:
                if reference not in linkable_elements:
                    issues.append(
                        ValidationError(
                            context=MetricContext(
                                file_context=FileContext.from_metadata(metadata=metric.metadata),
                                metric=MetricModelReference(metric_name=metric.name),
                            ),
                            message=f"The provided constant property: {reference}, "
                            f"cannot be found in semantic model {semantic_model.name}",
                        )
                    )

        conversion_type_params = PydanticMetric.get_checked_conversion_type_params(metric=metric)
        constant_properties = conversion_type_params.constant_properties or []
        base_properties = []
        conversion_properties = []
        for constant_property in constant_properties:
            base_properties.append(constant_property.base_property)
            conversion_properties.append(constant_property.conversion_property)

        _elements_in_model(references=base_properties, semantic_model=base_semantic_model)
        _elements_in_model(references=conversion_properties, semantic_model=conversion_semantic_model)
        return issues

    @staticmethod
    def _get_semantic_model_from_measure(
        measure_reference: MeasureReference, semantic_manifest: SemanticManifest
    ) -> Optional[SemanticModel]:
        """Retrieve the semantic model from a given measure reference."""
        semantic_model = None
        for model in semantic_manifest.semantic_models:
            if measure_reference in {measure.reference for measure in model.measures}:
                semantic_model = model
                break
        return semantic_model

    @staticmethod
    def _get_semantic_model_pointed_to_by_metric(
        metric_name: str, semantic_manifest: SemanticManifest
    ) -> Optional[SemanticModel]:
        """Retrieve the semantic model from a given metric reference.

        This is used to handle several steps of indirection - we get a MetricInput,
        which provides a metric name through which we can access the Metric, which
        then may point at a specific SemanticModel if it was defined as part of that
        model in its YAML specification.

        This returns None if any part of this look up chain fails.
        """
        semantic_model = None
        for model in semantic_manifest.semantic_models:
            metric = MetricValidationRuleHelpers.get_metric_from_manifest(metric_name, semantic_manifest)
            if (
                metric is not None
                and metric.type_params.metric_aggregation_params is not None
                and metric.type_params.metric_aggregation_params.semantic_model == model.name
            ):
                semantic_model = model
                break
        return semantic_model

    @staticmethod
    def _get_validated_model_for_input(
        input_measure: Optional[MetricInputMeasure],
        input_metric: Optional[MetricInput],
        metric_name: str,
        metric_metadata: Union[Metadata, None],
        input_type: Literal["base", "conversion"],
        semantic_manifest: SemanticManifest,
    ) -> Tuple[Optional[SemanticModel], List[ValidationIssue]]:
        issues: List[ValidationIssue] = []

        if input_metric is not None:
            real_input_metric = MetricValidationRuleHelpers.get_metric_from_manifest(
                input_metric.name,
                semantic_manifest,
            )
            if real_input_metric is not None and real_input_metric.type != MetricType.SIMPLE:
                issues.append(
                    ValidationError(
                        context=MetricContext(
                            file_context=FileContext.from_metadata(metadata=real_input_metric.metadata),
                            metric=MetricModelReference(metric_name=real_input_metric.name),
                        ),
                        message=f"Metric '{real_input_metric.name}' is not a Simple metric, so it cannot "
                        f"be used as an input for Conversion metric '{metric_name}'.",
                    )
                )

        model: Optional[SemanticModel] = None
        # If there are two, `OneSourceRule` checks that they're the same.
        if input_measure is None and input_metric is None:
            issues.append(
                ValidationError(
                    context=MetricContext(
                        file_context=FileContext.from_metadata(metadata=metric_metadata),
                        metric=MetricModelReference(metric_name=metric_name),
                    ),
                    message=f"Conversion metric '{metric_name}' must have either a {input_type} measure "
                    f"or a {input_type} metric as an input. Please add one of them.",
                )
            )

        if input_measure is not None and input_metric is None:
            model = ConversionMetricRule._get_semantic_model_from_measure(
                measure_reference=input_measure.measure_reference,
                semantic_manifest=semantic_manifest,
            )
            if model is None:
                input_measure_name = input_measure.measure_reference.element_name
                issues.append(
                    ValidationError(
                        context=MetricContext(
                            file_context=FileContext.from_metadata(metadata=metric_metadata),
                            metric=MetricModelReference(metric_name=metric_name),
                        ),
                        message=f"Input measure '{input_measure_name}' for conversion metric "
                        f"'{metric_name}' does not exist in your manifest.",
                    )
                )

        elif input_metric is not None:
            # TODO - am i validating that the metric exists?
            input_metric_name = input_metric.name
            model = ConversionMetricRule._get_semantic_model_pointed_to_by_metric(
                metric_name=input_metric_name,
                semantic_manifest=semantic_manifest,
            )
            if model is None:
                issues.append(
                    ValidationError(
                        context=MetricContext(
                            file_context=FileContext.from_metadata(metadata=metric_metadata),
                            metric=MetricModelReference(metric_name=metric_name),
                        ),
                        message=f"Input metric '{input_metric_name}' for conversion metric "
                        f"'{metric_name}' is linked to a semantic model that does "
                        "not exist in your manifest.",
                    )
                )
        return model, issues

    @staticmethod
    @validate_safely(whats_being_done="running manifest validation ensuring conversion metrics are valid")
    def validate_manifest(semantic_manifest: SemanticManifestT) -> Sequence[ValidationIssue]:  # noqa: D102
        issues: List[ValidationIssue] = []

        custom_granularity_names = {
            granularity.name
            for time_spine in semantic_manifest.project_configuration.time_spines
            for granularity in time_spine.custom_granularities
        }

        for metric in semantic_manifest.metrics or []:
            if metric.type == MetricType.CONVERSION:
                issues.extend(ConversionMetricRule._validate_measure_xor_metric_for_each_input(metric=metric))
                # Validates that the measure exists and corresponds to a semantic model
                conversion_type_params = PydanticMetric.get_checked_conversion_type_params(metric=metric)
                base_semantic_model, added_issues_from_base_model = ConversionMetricRule._get_validated_model_for_input(
                    input_measure=conversion_type_params.base_measure,
                    input_metric=conversion_type_params.base_metric,
                    metric_name=metric.name,
                    metric_metadata=metric.metadata,
                    input_type="base",
                    semantic_manifest=semantic_manifest,
                )
                issues.extend(added_issues_from_base_model)
                (
                    conversion_semantic_model,
                    added_issues_from_conversion_model,
                ) = ConversionMetricRule._get_validated_model_for_input(
                    input_measure=conversion_type_params.conversion_measure,
                    input_metric=conversion_type_params.conversion_metric,
                    metric_name=metric.name,
                    metric_metadata=metric.metadata,
                    input_type="conversion",
                    semantic_manifest=semantic_manifest,
                )
                issues.extend(added_issues_from_conversion_model)

                if base_semantic_model is None or conversion_semantic_model is None:
                    # If measure's don't exist, stop this metric's validation as it will fail later validations
                    continue

                issues += ConversionMetricRule._validate_entity_exists(
                    metric=metric,
                    entity=conversion_type_params.entity,
                    base_semantic_model=base_semantic_model,
                    conversion_semantic_model=conversion_semantic_model,
                )
                issues += ConversionMetricRule._validate_measures(
                    metric=metric,
                    base_semantic_model=base_semantic_model,
                    conversion_semantic_model=conversion_semantic_model,
                )
                issues += ConversionMetricRule._validate_metrics(
                    metric=metric,
                    semantic_manifest=semantic_manifest,
                )
                issues += ConversionMetricRule._validate_type_params(
                    metric=metric,
                    conversion_type_params=conversion_type_params,
                    custom_granularity_names=custom_granularity_names,
                )
                issues += ConversionMetricRule._validate_constant_properties(
                    metric=metric,
                    base_semantic_model=base_semantic_model,
                    conversion_semantic_model=conversion_semantic_model,
                )
        return issues


class MetricsNonAdditiveDimensionsRule(SemanticManifestValidationRule[SemanticManifestT], Generic[SemanticManifestT]):
    """Checks that the non_additive_dimension for a metric is valid."""

    @staticmethod
    @validate_safely(whats_being_done="ensuring that a metric's non_additive_dimension is valid")
    def validate_manifest(semantic_manifest: SemanticManifestT) -> Sequence[ValidationIssue]:  # noqa: D102
        issues: List[ValidationIssue] = []
        semantic_models = semantic_manifest.semantic_models or []
        for metric in semantic_manifest.metrics or []:
            if (
                metric.type == MetricType.SIMPLE
                and metric.type_params is not None
                and metric.type_params.metric_aggregation_params is not None
                and metric.type_params.metric_aggregation_params.non_additive_dimension is not None
            ):
                model_iter = iter(
                    [
                        model
                        for model in semantic_models
                        if model.name == metric.type_params.metric_aggregation_params.semantic_model
                    ]
                )
                semantic_model = next(
                    model_iter,
                    None,
                )
                if not semantic_model:
                    # `UnusedFieldRule` has the error.
                    continue
                context = MetricContext(
                    file_context=FileContext.from_metadata(metadata=metric.metadata),
                    metric=MetricModelReference(metric_name=metric.name),
                )
                agg_time_dimension_name = metric.type_params.metric_aggregation_params.agg_time_dimension or (
                    semantic_model.defaults.agg_time_dimension if semantic_model.defaults is not None else None
                )
                if agg_time_dimension_name is None:
                    issues.append(
                        ValidationError(
                            context=context,
                            message=f"Metric `{metric.name}` has a `non_additive_dimension`, which needs a date. Add "
                            "`agg_time_dimension` to its `metric_aggregation_params`, or to the `defaults` of semantic model "
                            f"`{semantic_model.name}`.",
                        )
                    )
                    continue
                issues.extend(
                    SharedMeasureAndMetricHelpers.validate_non_additive_dimension(
                        context=context,
                        object=metric,
                        semantic_model=semantic_model,
                        non_additive_dimension=metric.type_params.metric_aggregation_params.non_additive_dimension,
                        agg_time_dimension_reference=TimeDimensionReference(agg_time_dimension_name),
                        object_type_for_errors="Metric",
                    )
                )
        return issues


class MetricsCountAggregationExprRule(SemanticManifestValidationRule[SemanticManifestT], Generic[SemanticManifestT]):
    """Checks that COUNT metrics have an expr provided."""

    @staticmethod
    @validate_safely(whats_being_done="validating the expr for metrics with COUNT aggregation")
    def validate_manifest(semantic_manifest: SemanticManifestT) -> Sequence[ValidationIssue]:  # noqa: D102
        issues: List[ValidationIssue] = []

        for metric in semantic_manifest.metrics or []:
            if (
                metric.type == MetricType.SIMPLE
                # Otherwise, the `expr` is from the measure, which has its own rule.
                and metric.type_params.measure is None
                and metric.type_params is not None
                and metric.type_params.metric_aggregation_params is not None
                and metric.type_params.metric_aggregation_params.agg == AggregationType.COUNT
            ):
                context = MetricContext(
                    file_context=FileContext.from_metadata(metadata=metric.metadata),
                    metric=MetricModelReference(metric_name=metric.name),
                )
                issues.extend(
                    SharedMeasureAndMetricHelpers.validate_expr_for_count_aggregation(
                        context=context,
                        object_name=metric.name,
                        object_type="Metric",
                        agg_type=metric.type_params.metric_aggregation_params.agg,
                        expr=metric.type_params.expr,
                    )
                )
        return issues


class MetricsPercentileAggregationRule(SemanticManifestValidationRule[SemanticManifestT], Generic[SemanticManifestT]):
    """Checks that only PERCENTILE metrics have agg_params and a valid percentile value is provided."""

    @staticmethod
    @validate_safely(
        whats_being_done="running model validation ensuring the agg_params.percentile value exist for metrics with "
        "percentile aggregation"
    )
    def validate_manifest(semantic_manifest: SemanticManifestT) -> Sequence[ValidationIssue]:  # noqa: D102
        issues: List[ValidationIssue] = []

        for metric in semantic_manifest.metrics or []:
            if (
                metric.type == MetricType.SIMPLE
                and metric.type_params is not None
                and metric.type_params.metric_aggregation_params is not None
            ):
                context = MetricContext(
                    file_context=FileContext.from_metadata(metadata=metric.metadata),
                    metric=MetricModelReference(metric_name=metric.name),
                )
                issues.extend(
                    SharedMeasureAndMetricHelpers.validate_percentile_arguments(
                        context=context,
                        object_name=metric.name,
                        object_type="Metric",
                        agg_type=metric.type_params.metric_aggregation_params.agg,
                        agg_params=metric.type_params.metric_aggregation_params.agg_params,
                    )
                )

        return issues


class MetricTimeGranularityRule(SemanticManifestValidationRule[SemanticManifestT], Generic[SemanticManifestT]):
    """Checks that a metric's `time_granularity` exists, and that the dates of the metric aren't coarser."""

    @staticmethod
    @validate_safely(whats_being_done="checking the `time_granularity` of metrics")
    def validate_manifest(semantic_manifest: SemanticManifestT) -> Sequence[ValidationIssue]:  # noqa: D102
        issues: List[ValidationIssue] = []
        for metric in semantic_manifest.metrics:
            if metric.time_granularity is None:
                continue
            context = MetricContext(
                file_context=FileContext.from_metadata(metadata=metric.metadata),
                metric=MetricModelReference(metric_name=metric.name),
            )
            valid_names = [granularity.value for granularity in TimeGranularity]
            description = f"Metric `{metric.name}` has `time_granularity: {metric.time_granularity}`"
            if metric.time_granularity.lower() not in valid_names:
                issues.append(
                    ValidationError(
                        context=context,
                        message=f"{description}, which isn't a standard time granularity. "
                        f"{suggest_name(metric.time_granularity.lower(), valid_names)}",
                    )
                )
                continue
            coarsest_granularity = max(
                MetricTimeGranularityRule._find_granularities(metric, semantic_manifest),
                key=TimeGranularity.to_int,
                default=None,
            )
            if (
                coarsest_granularity is not None
                and TimeGranularity(metric.time_granularity.lower()).to_int() < coarsest_granularity.to_int()
            ):
                issues.append(
                    ValidationError(
                        context=context,
                        message=f"{description}, but it only has one date for each {coarsest_granularity.value}. Use "
                        f"`{coarsest_granularity.value}` or a longer one.",
                    )
                )
        return issues

    @staticmethod
    def _find_granularities(metric: Metric, semantic_manifest: SemanticManifest) -> Set[TimeGranularity]:
        """Return the granularities of the dates that the metric and all of its inputs are aggregated by."""
        name_to_metric = {item.name: item for item in semantic_manifest.metrics}
        # The semantic model and the name of each date.
        dates: Set[Tuple[str, Optional[str]]] = set()
        visited_names = {metric.name}
        remaining_metrics = [metric]
        while remaining_metrics:
            current_metric = remaining_metrics.pop()
            measure_names = {
                reference.element_name
                for reference in SharedMeasureAndMetricHelpers.get_direct_measure_references(current_metric)
            }
            aggregation_params = current_metric.type_params.metric_aggregation_params
            for semantic_model in semantic_manifest.semantic_models:
                for measure in semantic_model.measures:
                    if measure.name in measure_names:
                        dates.add(
                            (
                                semantic_model.name,
                                SharedMeasureAndMetricHelpers.find_agg_time_dimension_name(semantic_model, measure),
                            )
                        )
                if aggregation_params is not None and aggregation_params.semantic_model == semantic_model.name:
                    dates.add(
                        (
                            semantic_model.name,
                            aggregation_params.agg_time_dimension
                            or (semantic_model.defaults.agg_time_dimension if semantic_model.defaults else None),
                        )
                    )
            for metric_input in SharedMeasureAndMetricHelpers.get_metric_inputs(current_metric):
                if metric_input.name in name_to_metric and metric_input.name not in visited_names:
                    visited_names.add(metric_input.name)
                    remaining_metrics.append(name_to_metric[metric_input.name])
        return {
            dimension.type_params.time_granularity
            for semantic_model in semantic_manifest.semantic_models
            for dimension in semantic_model.dimensions
            if (semantic_model.name, dimension.name) in dates and dimension.type_params is not None
        }
