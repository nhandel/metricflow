from __future__ import annotations

import logging
from typing import Any, Dict, FrozenSet, Generic, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import yaml

from ehat_semantic_interfaces.protocols import (
    Measure,
    Metric,
    MetricInput,
    MetricInputMeasure,
    SemanticManifestT,
    SemanticModel,
    WhereFilterIntersection,
)
from ehat_semantic_interfaces.protocols.measure import MeasureAggregationParameters, NonAdditiveDimensionParameters
from ehat_semantic_interfaces.references import MetricModelReference
from ehat_semantic_interfaces.transformations.convert_count import ONE, ConvertCountMetricToSumRule
from ehat_semantic_interfaces.transformations.convert_median import ConvertMedianMetricToPercentile
from ehat_semantic_interfaces.type_enums import AggregationType, MetricType
from ehat_semantic_interfaces.validations.shared_measure_and_metric_helpers import SharedMeasureAndMetricHelpers
from ehat_semantic_interfaces.validations.top_level_dimension_metrics import MetricInputChecker
from ehat_semantic_interfaces.validations.validator_helpers import (
    FileContext,
    MetricContext,
    SemanticManifestValidationRule,
    ValidationError,
    ValidationIssue,
    validate_safely,
)

logger = logging.getLogger(__name__)

# Settings of an aggregation by name, where two definitions of the same value have the same settings.
_Settings = Mapping[str, object]


class MetricCycleRule(SemanticManifestValidationRule[SemanticManifestT], Generic[SemanticManifestT]):
    """Checks that no metric is calculated from itself, also not through other metrics or their filters."""

    @staticmethod
    @validate_safely(whats_being_done="checking that no metric is calculated from itself")
    def validate_manifest(semantic_manifest: SemanticManifestT) -> Sequence[ValidationIssue]:  # noqa: D102
        issues: List[ValidationIssue] = []
        checker = MetricInputChecker(semantic_manifest)
        circles: Set[FrozenSet[str]] = set()
        for metric in semantic_manifest.metrics:
            names = checker.find_circle_of_metrics(metric.name)
            # The same circle is found from each of its metrics, and from the ones that use these.
            if metric.name not in names or frozenset(names) in circles:
                continue
            circles.add(frozenset(names))
            issues.append(
                ValidationError(
                    context=_get_context(metric),
                    message=f"Metric `{metric.name}` is calculated from itself: `{names[0]}` uses "
                    f"{', which uses '.join(f'`{name}`' for name in names[1:])}. Remove one of these links.",
                )
            )
        return issues


class OneSourceRule(SemanticManifestValidationRule[SemanticManifestT], Generic[SemanticManifestT]):
    """Checks that a metric with a measure doesn't also say something else.

    Loading a manifest copies the measure to the metric, and dbt does the same. So both are there in a manifest that was
    loaded and written again, and it's only an error if they differ.
    """

    @staticmethod
    @validate_safely(whats_being_done="checking that each metric has one definition")
    def validate_manifest(semantic_manifest: SemanticManifestT) -> Sequence[ValidationIssue]:  # noqa: D102
        issues: List[ValidationIssue] = []
        name_to_metric = {metric.name: metric for metric in semantic_manifest.metrics}
        name_to_measure = {
            measure.name: (semantic_model, measure)
            for semantic_model in semantic_manifest.semantic_models
            for measure in semantic_model.measures
        }
        for metric in semantic_manifest.metrics:
            issues.extend(
                ValidationError(context=_get_context(metric), message=f"Metric `{metric.name}` {problem}")
                for problem in (
                    *OneSourceRule._find_problems_with_simple_metric(metric, name_to_measure),
                    *OneSourceRule._find_problems_with_inputs(metric, name_to_metric, name_to_measure),
                )
            )
        for semantic_model, measure in name_to_measure.values():
            metric_or_none = name_to_metric.get(measure.name)
            if not measure.create_metric or metric_or_none is None or metric_or_none.type is not MetricType.SIMPLE:
                continue
            if any(
                SharedMeasureAndMetricHelpers.find_problems_for_metrics(
                    measure.agg, measure.non_additive_dimension, semantic_model
                )
            ):
                # `MeasureAggregationRule` has the error.
                continue
            if not _returns_same_as_measure(metric_or_none, semantic_model, measure, None, False):
                issues.append(
                    ValidationError(
                        context=_get_context(metric_or_none),
                        message=f"Metric `{measure.name}` has two definitions, as the measure `{measure.name}` in semantic "
                        f"model `{semantic_model.name}` has `create_metric: true`. Remove that, or rename the metric.",
                    )
                )
        return issues

    @staticmethod
    def _find_problems_with_simple_metric(
        metric: Metric, name_to_measure: Mapping[str, Tuple[SemanticModel, Measure]]
    ) -> Iterable[str]:
        input_measure = metric.type_params.measure
        if metric.type is not MetricType.SIMPLE or input_measure is None:
            return
        if input_measure.name not in name_to_measure:
            # `MetricMeasuresRule` has the error.
            return
        semantic_model, measure = name_to_measure[input_measure.name]
        differences = _find_differences(metric, semantic_model, measure)
        if differences:
            yield (
                f"has two definitions, which differ in {' and '.join(f'`{name}`' for name in differences)}. "
                f"Keep the measure `{measure.name}`:\n\n"
                f"{_to_yaml(_get_fields_with_measure(metric, input_measure))}\n"
                + OneSourceRule._suggest_own_definition(metric, input_measure, semantic_model, measure)
            )
        type_params = metric.type_params
        if type_params.metric_aggregation_params is not None:
            # Then loading the manifest doesn't copy the settings of the input to the metric.
            for field_name, is_ignored in (
                (
                    "filter",
                    not set(_get_filter_templates(input_measure.filter)) <= set(_get_filter_templates(metric.filter)),
                ),
                ("fill_nulls_with", input_measure.fill_nulls_with not in (None, type_params.fill_nulls_with)),
                ("join_to_timespine", input_measure.join_to_timespine and not type_params.join_to_timespine),
            ):
                if is_ignored:
                    yield (
                        f"has its own `metric_aggregation_params`, so it doesn't use the `{field_name}` of its measure "
                        f"`{measure.name}`. Remove that, or move it to the metric."
                    )
        elif None not in (input_measure.fill_nulls_with, type_params.fill_nulls_with) and (
            input_measure.fill_nulls_with != type_params.fill_nulls_with
        ):
            yield (
                f"has `fill_nulls_with: {type_params.fill_nulls_with}`, and its measure `{measure.name}` has "
                f"`fill_nulls_with: {input_measure.fill_nulls_with}`. Keep one of them."
            )

    @staticmethod
    def _suggest_own_definition(
        metric: Metric, input_measure: MetricInputMeasure, semantic_model: SemanticModel, measure: Measure
    ) -> str:
        """Say how to get the value of the metric without the measure."""
        if (metric.type_params.metric_aggregation_params or measure).where is not None:
            # Only measures have a `where`, and a `filter` can't use all of the SQL in it.
            return (
                f"Or add another measure to semantic model `{semantic_model.name}` and use that one, as only a measure can "
                f"have a `where`."
            )
        return (
            "Or keep what the metric has itself:\n\n"
            f"{_to_yaml(_get_fields_without_measure(metric, input_measure, semantic_model, measure))}"
        )

    @staticmethod
    def _find_problems_with_inputs(
        metric: Metric,
        name_to_metric: Mapping[str, Metric],
        name_to_measure: Mapping[str, Tuple[SemanticModel, Measure]],
    ) -> Iterable[str]:
        """For cumulative and conversion metrics, the input is either a measure or a metric."""
        type_params = metric.type_params
        inputs: List[Tuple[str, Optional[MetricInputMeasure], str, Optional[MetricInput]]] = []
        if metric.type is MetricType.CUMULATIVE and type_params.cumulative_type_params is not None:
            inputs.append(
                (
                    "measure",
                    type_params.measure,
                    "cumulative_type_params.metric",
                    type_params.cumulative_type_params.metric,
                )
            )
        conversion_params = type_params.conversion_type_params
        if metric.type is MetricType.CONVERSION and conversion_params is not None:
            inputs.append(
                ("base_measure", conversion_params.base_measure, "base_metric", conversion_params.base_metric)
            )
            inputs.append(
                (
                    "conversion_measure",
                    conversion_params.conversion_measure,
                    "conversion_metric",
                    conversion_params.conversion_metric,
                )
            )
        for measure_field, input_measure, metric_field, metric_input in inputs:
            if input_measure is None or metric_input is None:
                continue
            input_metric = name_to_metric.get(metric_input.name)
            if (
                input_metric is None
                or input_metric.type is not MetricType.SIMPLE
                or input_measure.name not in name_to_measure
            ):
                # Other rules have the error for these.
                continue
            is_same = (
                _returns_same_as_measure(
                    input_metric,
                    *name_to_measure[input_measure.name],
                    fill_nulls_with=input_measure.fill_nulls_with,
                    join_to_timespine=input_measure.join_to_timespine,
                )
                and _get_filter_templates(input_measure.filter) == _get_filter_templates(metric_input.filter)
                and input_measure.alias == metric_input.alias
            )
            if not is_same:
                yield (
                    f"has two different inputs: `{measure_field}`, which is `{input_measure.name}`, and `{metric_field}`, "
                    f"which is `{metric_input.name}`. Remove one of them."
                )


def _get_context(metric: Metric) -> MetricContext:
    return MetricContext(
        file_context=FileContext.from_metadata(metadata=metric.metadata),
        metric=MetricModelReference(metric_name=metric.name),
    )


def _get_filter_templates(where_filter: Optional[WhereFilterIntersection]) -> Sequence[str]:
    return tuple(item.where_sql_template for item in where_filter.where_filters) if where_filter is not None else ()


def _returns_same_as_measure(
    metric: Metric,
    semantic_model: SemanticModel,
    measure: Measure,
    fill_nulls_with: Optional[int],
    join_to_timespine: bool,
) -> bool:
    """Return whether the simple metric is the measure with these settings, and has no filter."""
    input_measure = metric.type_params.measure
    own_fill_nulls_with = metric.type_params.fill_nulls_with
    own_join_to_timespine = metric.type_params.join_to_timespine
    if input_measure is not None:
        if input_measure.name != measure.name or input_measure.filter is not None:
            return False
        if own_fill_nulls_with is None:
            own_fill_nulls_with = input_measure.fill_nulls_with
        own_join_to_timespine = own_join_to_timespine or input_measure.join_to_timespine
    return (
        metric.filter is None
        and (own_fill_nulls_with, own_join_to_timespine) == (fill_nulls_with, join_to_timespine)
        and not _find_differences(metric, semantic_model, measure)
    )


def _get_own_expr(metric: Metric, measure: Measure) -> Optional[str]:
    """If the `expr` is the name of its measure, as dbt writes it, that means the `expr` of the measure."""
    own_expr = metric.type_params.expr
    if metric.type_params.measure is None:
        return own_expr or metric.name
    return measure.expr if own_expr in (None, measure.name) else own_expr


def _find_differences(metric: Metric, semantic_model: SemanticModel, measure: Measure) -> Sequence[str]:
    """Return the settings where what the metric has itself isn't what the measure has."""
    type_params = metric.type_params
    own = type_params.metric_aggregation_params
    own_expr = _get_own_expr(metric, measure)
    if (
        # Some versions of dbt's library convert a count to a sum without the `expr` of the metric, which is still e.g. `id`.
        # These also write the measure to `input_measures`, which YAML files can't have.
        [input_measure.name for input_measure in type_params.input_measures] == [measure.name]
        and measure.agg is AggregationType.SUM
        and (own is None or own.agg is AggregationType.SUM)
        and measure.expr
        in (f"CASE WHEN {own_expr} IS NOT NULL THEN 1 ELSE 0 END", f"CASE WHEN {own_expr} THEN 1 ELSE 0 END")
    ):
        own_expr = measure.expr
    default_time_dimension = semantic_model.defaults.agg_time_dimension if semantic_model.defaults is not None else None
    settings_of_measure: Dict[str, object] = {
        "semantic_model": semantic_model.name,
        **_normalize(measure.agg, measure.expr, measure.agg_params, measure.name),
        "agg_time_dimension": SharedMeasureAndMetricHelpers.find_agg_time_dimension_name(semantic_model, measure),
        "non_additive_dimension": measure.non_additive_dimension,
        "where": measure.where,
    }
    if own is None:
        own_settings = {**settings_of_measure, **_normalize(measure.agg, own_expr, measure.agg_params, measure.name)}
    else:
        own_settings = {
            "semantic_model": own.semantic_model,
            **_normalize(own.agg, own_expr, own.agg_params, measure.name),
            "agg_time_dimension": own.agg_time_dimension or default_time_dimension,
            "non_additive_dimension": own.non_additive_dimension,
            "where": own.where,
        }
    return tuple(name for name, value in settings_of_measure.items() if own_settings[name] != value)


def _normalize(
    agg: AggregationType, expr: Optional[str], agg_params: Optional[MeasureAggregationParameters], name: str
) -> _Settings:
    """Loading a manifest changes some aggregations, so use the changed ones, e.g. a sum of 1 for a `count`."""
    percentile = agg_params.percentile if agg_params is not None else None
    if agg is AggregationType.COUNT:
        expr = ConvertCountMetricToSumRule.transform_expression(expr or ONE)
        agg = ConvertCountMetricToSumRule.TRANSFORMED_AGG_TYPE
    elif agg is AggregationType.MEDIAN:
        percentile = ConvertMedianMetricToPercentile.MEDIAN_PERCENTILE if percentile is None else percentile
        agg = ConvertMedianMetricToPercentile.TRANSFORMED_AGG_TYPE
    return {
        "agg": agg,
        "expr": expr or name,
        "percentile": percentile,
        "use_discrete_percentile": agg_params is not None and agg_params.use_discrete_percentile,
        "use_approximate_percentile": agg_params is not None and agg_params.use_approximate_percentile,
        "order_by": agg_params.order_by if agg_params is not None else None,
    }


def _get_fields_with_measure(metric: Metric, input_measure: MetricInputMeasure) -> _Settings:
    """Return what to write for the metric with the measure."""
    measure_fields = _without_empty_values(
        {
            "filter": list(_get_filter_templates(input_measure.filter)),
            "alias": input_measure.alias,
            "join_to_timespine": input_measure.join_to_timespine,
            "fill_nulls_with": input_measure.fill_nulls_with,
        }
    )
    return {
        "type_params": {
            "measure": {"name": input_measure.name, **measure_fields} if measure_fields else input_measure.name,
            **_without_empty_values(
                {
                    "fill_nulls_with": metric.type_params.fill_nulls_with,
                    "join_to_timespine": metric.type_params.join_to_timespine,
                }
            ),
        }
    }


def _get_fields_without_measure(
    metric: Metric, input_measure: MetricInputMeasure, semantic_model: SemanticModel, measure: Measure
) -> _Settings:
    """Return what to write for the metric without the measure. What the metric doesn't have itself is from the measure."""
    type_params = metric.type_params
    own = type_params.metric_aggregation_params
    source = own or measure
    fill_nulls_with = type_params.fill_nulls_with
    join_to_timespine = type_params.join_to_timespine
    filters = list(_get_filter_templates(metric.filter))
    if own is None:
        fill_nulls_with = input_measure.fill_nulls_with if fill_nulls_with is None else fill_nulls_with
        join_to_timespine = join_to_timespine or input_measure.join_to_timespine
        filters.extend(item for item in _get_filter_templates(input_measure.filter) if item not in filters)
    default_expr = ONE if source.agg is AggregationType.COUNT else measure.name
    return _without_empty_values(
        {
            "type_params": _without_empty_values(
                {
                    "metric_aggregation_params": _without_empty_values(
                        {
                            "semantic_model": own.semantic_model if own is not None else semantic_model.name,
                            "agg": source.agg.value,
                            "agg_params": _get_agg_params(source.agg_params),
                            "agg_time_dimension": source.agg_time_dimension,
                            "non_additive_dimension": _get_non_additive_dimension(source.non_additive_dimension),
                        }
                    ),
                    "expr": _get_own_expr(metric, measure) or default_expr,
                    "fill_nulls_with": fill_nulls_with,
                    "join_to_timespine": join_to_timespine,
                }
            ),
            "filter": filters,
        }
    )


def _get_agg_params(agg_params: Optional[MeasureAggregationParameters]) -> _Settings:
    if agg_params is None:
        return {}
    return _without_empty_values(
        {
            "percentile": agg_params.percentile,
            "use_discrete_percentile": agg_params.use_discrete_percentile,
            "use_approximate_percentile": agg_params.use_approximate_percentile,
            "order_by": agg_params.order_by,
        }
    )


def _get_non_additive_dimension(non_additive_dimension: Optional[NonAdditiveDimensionParameters]) -> _Settings:
    if non_additive_dimension is None:
        return {}
    return _without_empty_values(
        {
            "name": non_additive_dimension.name,
            "window_choice": non_additive_dimension.window_choice.value,
            "window_groupings": list(non_additive_dimension.window_groupings),
        }
    )


def _without_empty_values(settings: Mapping[str, Any]) -> _Settings:  # type: ignore[misc]
    # 0 is a value, e.g. for `fill_nulls_with`.
    return {name: value for name, value in settings.items() if value or (value == 0 and value is not False)}


def _to_yaml(settings: _Settings) -> str:
    return yaml.safe_dump(settings, sort_keys=False, width=1000)
