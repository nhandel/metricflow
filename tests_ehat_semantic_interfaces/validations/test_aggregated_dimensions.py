"""Tests the definition of dimensions that are calculated from many rows, from loading the YAML to the validation."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Optional

import pytest

from ehat_semantic_interfaces.implementations.elements.measure import PydanticMeasureAggregationParameters
from ehat_semantic_interfaces.implementations.metric import PydanticMetricAggregationParams
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.parsing.dir_to_model import (
    SemanticManifestBuildResult,
    parse_yaml_files_to_validation_ready_semantic_manifest,
)
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from ehat_semantic_interfaces.transformations.semantic_manifest_transformer import PydanticSemanticManifestTransformer
from ehat_semantic_interfaces.type_enums import AggregationType
from ehat_semantic_interfaces.validations.aggregated_dimensions import AggregatedDimensionRule
from ehat_semantic_interfaces.validations.measures import MeasureAggregationRule
from ehat_semantic_interfaces.validations.semantic_manifest_validator import SemanticManifestValidator
from ehat_semantic_interfaces.validations.validator_helpers import SemanticManifestValidationException
from tests_ehat_semantic_interfaces.example_project_configuration import (
    EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE,
)

logger = logging.getLogger(__name__)

_GIFT_TAGS = "{name: some_measure, agg: any, expr: tag_name = 'gift'}"
_IS_GIFT = "{name: is_gift, type: categorical, measure: some_measure, entity: order}"
_TIME = "type: time, type_params: {time_granularity: day}"
_YAML = """
semantic_model:
  name: tags
  node_relation: {schema_name: shop, alias: tags}
  defaults: {agg_time_dimension: tagged_at}
  entities:
    - {name: tag, type: primary, expr: tag_id}
    - {name: order, type: foreign, expr: order_id}
    - {name: customer, role: buyer, type: foreign, expr: buyer_id}
  measures:
    - $measure
  dimensions:
    - {name: tagged_at, type: time, type_params: {time_granularity: day}}
    - $dimension
---
semantic_model:
  name: orders
  node_relation: {schema_name: shop, alias: orders}
  entities: [{name: order, type: primary, expr: order_id}]
---
semantic_model:
  name: customers
  node_relation: {schema_name: shop, alias: customers}
  entities: [{name: customer, type: primary, expr: customer_id}]
---
metric:
  name: tag_count
  type: simple
  type_params:
    expr: tag_id
    metric_aggregation_params: {semantic_model: tags, agg: count, agg_time_dimension: tagged_at}
"""


def _build(
    measure: str, dimension: str, old: str = "", new: str = "", is_transformed: bool = False, metric_yaml: str = ""
) -> SemanticManifestBuildResult:
    yaml = _YAML.replace("$measure", measure).replace("$dimension", dimension) + metric_yaml
    if old not in yaml:
        pytest.fail(f"{old} isn't in the YAML")
    return parse_yaml_files_to_validation_ready_semantic_manifest(
        [
            EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE,
            YamlConfigFile(filepath="shop.yaml", contents=yaml.replace(old, new) if old else yaml),
        ],
        apply_transformations=is_transformed,
    )


def _find_problems(manifest: PydanticSemanticManifest) -> Sequence[str]:
    """Return the messages of the rule, which also have to be errors in the full validation."""
    messages = [
        issue.message
        for issue in (
            *AggregatedDimensionRule.validate_manifest(manifest),
            *MeasureAggregationRule.validate_manifest(manifest),
        )
    ]
    result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(manifest)
    assert set(messages) <= {error.message for error in result.errors}
    return messages


@pytest.mark.parametrize(
    "measure, dimension",
    (
        ("agg: any, expr: tag_name = 'gift'", "type: categorical, entity: order"),
        ("agg: count", "type: categorical, entity: order"),
        ("agg: count, where: tag_name = 'gift'", "type: categorical, entity: order"),
        ("agg: count, expr: tag_name", "type: categorical, entity: order"),
        ("agg: count_distinct, expr: tag_name", "type: categorical, entity: order"),
        # The `expr` is the name by default.
        ("agg: sum", "type: categorical, entity: order"),
        ("agg: average, expr: weight", "type: categorical, entity: order"),
        ("agg: median, expr: weight", "type: categorical, entity: order"),
        ("agg: stddev, expr: weight", "type: categorical, entity: order"),
        ("agg: percentile, expr: weight, agg_params: {percentile: 0.9}", "type: categorical, entity: order"),
        ("agg: min, expr: tagged_at", f"{_TIME}, entity: order"),
        ("agg: MAX, expr: tagged_at", f"{_TIME}, entity: order"),
        ("agg: min_by, expr: tag_name, agg_params: {order_by: tagged_at}", "type: categorical, entity: order"),
        ("agg: max_by, expr: seen_at, agg_params: {order_by: tagged_at}", f"{_TIME}, entity: order"),
        # A role, and another case.
        ("agg: any, expr: true", "type: categorical, entity: Buyer"),
        # The date isn't used.
        ("agg: count, agg_time_dimension: tagged_at", "type: categorical, entity: order"),
    ),
)
@pytest.mark.parametrize("is_transformed", (False, True))
@pytest.mark.parametrize("has_date", (False, True))
def test_valid_dimensions(measure: str, dimension: str, is_transformed: bool, has_date: bool) -> None:
    """There are no issues, also after a round trip through JSON, and no metric is added."""
    old, new = ("", "") if has_date else ("  defaults: {agg_time_dimension: tagged_at}\n", "")
    manifest = _build(
        f"{{name: some_measure, {measure}}}",
        f"{{name: some_value, {dimension}, measure: Some_measure}}",
        old,
        new,
        is_transformed,
    ).semantic_manifest
    loaded_manifest = PydanticSemanticManifest.parse_raw(manifest.json())
    assert loaded_manifest == manifest
    assert [metric.name for metric in loaded_manifest.metrics] == ["tag_count"]
    result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(loaded_manifest)
    assert result.all_issues == ()


@pytest.mark.parametrize("is_transformed", (False, True))
def test_loaded_fields(is_transformed: bool) -> None:
    """The rules for loading don't change the measure of a dimension, e.g. to a `sum` or a `percentile`."""
    for measure, agg, expr, where, agg_params in (
        ("agg: count", AggregationType.COUNT, None, None, None),
        ("agg: count, expr: tag_name", AggregationType.COUNT, "tag_name", None, None),
        ("agg: median, expr: weight", AggregationType.MEDIAN, "weight", None, None),
        ("agg: stddev, expr: weight", AggregationType.STDDEV, "weight", None, None),
        (
            "agg: max_by, expr: tag_name, where: weight > 1, agg_params: {order_by: tagged_at}",
            AggregationType.MAX_BY,
            "tag_name",
            "weight > 1",
            PydanticMeasureAggregationParameters(order_by="tagged_at"),
        ),
        (
            "agg: percentile, expr: weight, agg_params: {percentile: 0.9}",
            AggregationType.PERCENTILE,
            "weight",
            None,
            PydanticMeasureAggregationParameters(percentile=0.9),
        ),
    ):
        (tags, *_) = _build(
            f"{{name: some_measure, {measure}}}",
            "{name: is_gift, type: categorical, measure: Some_Measure, entity: Order}",
            is_transformed=is_transformed,
        ).semantic_manifest.semantic_models
        (loaded_measure,) = tags.measures
        assert (loaded_measure.agg, loaded_measure.expr, loaded_measure.where, loaded_measure.agg_params) == (
            agg,
            expr,
            where,
            agg_params,
        )
        (_, loaded_dimension) = tags.dimensions
        assert (loaded_dimension.measure, loaded_dimension.entity) == (
            ("some_measure", "order") if is_transformed else ("Some_Measure", "Order")
        )


_TAG_METRIC = """
---
metric:
  name: some_metric
  type: simple
  type_params: {measure: some_measure}
"""
_TO_DATE_METRIC = """
---
metric:
  name: some_metric
  type: cumulative
  type_params: {measure: some_measure}
"""
_CONVERSION_METRIC = """
---
metric:
  name: some_metric
  type: conversion
  type_params:
    conversion_type_params: {base_measure: some_measure, conversion_measure: some_measure, entity: order}
"""
_LAST_LINE = "agg: count, agg_time_dimension: tagged_at}\n"


@pytest.mark.parametrize(
    "measure, expected_agg, expected_expr",
    (
        ("agg: count", AggregationType.SUM, "1"),
        ("agg: count, expr: 1", AggregationType.SUM, "1"),
        ("agg: count, expr: tag_name", AggregationType.SUM, "CASE WHEN tag_name IS NOT NULL THEN 1 ELSE 0 END"),
        ("agg: median, expr: weight", AggregationType.PERCENTILE, "weight"),
        ("agg: stddev, expr: weight", AggregationType.STDDEV, "weight"),
        ("agg: sum", AggregationType.SUM, "some_measure"),
    ),
)
@pytest.mark.parametrize("metric_yaml", (_TAG_METRIC, _TO_DATE_METRIC, None))
def test_metric_with_same_measure(
    measure: str, expected_agg: AggregationType, expected_expr: str, metric_yaml: Optional[str]
) -> None:
    """A metric doesn't depend on whether a dimension uses the measure, also if the manifest is loaded again."""
    suffix = ", create_metric: true" if metric_yaml is None else ""
    metrics = []
    for dimension in (_IS_GIFT, "{name: tag_name, type: categorical}"):
        manifest = _build(
            f"{{name: some_measure, {measure}{suffix}}}",
            dimension,
            _LAST_LINE,
            f"{_LAST_LINE}{metric_yaml or ''}",
            is_transformed=True,
        ).semantic_manifest
        loaded_manifest = PydanticSemanticManifest.parse_raw(manifest.json())
        loaded_twice = PydanticSemanticManifestTransformer.transform(loaded_manifest.copy(deep=True))
        assert loaded_twice == loaded_manifest
        result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(loaded_twice)
        # A cumulative metric always has a warning, as loading adds an input metric next to the measure.
        assert [issue for issue in result.all_issues if "both a measure and a metric" not in issue.message] == []
        metrics.append([metric.copy(update={"metadata": None}) for metric in loaded_twice.metrics])
    assert metrics[0] == metrics[1]
    (params, expr) = next(
        (metric.type_params.metric_aggregation_params, metric.type_params.expr)
        for metric in metrics[0]
        if metric.name != "tag_count" and metric.type_params.metric_aggregation_params is not None
    )
    assert params is not None
    assert (params.agg, expr) == (expected_agg, expected_expr)


_NO_CALCULATION = "{name: tag_name, type: categorical}"
_COUNT_OF_NAMES = "CASE WHEN tag_name IS NOT NULL THEN 1 ELSE 0 END"
# It starts and ends like the expression of a count, but it isn't one.
_POINTS = "CASE WHEN tag_name = 'gift' THEN 3 WHEN tag_name IS NOT NULL THEN 1 ELSE 0 END"


@pytest.mark.parametrize(
    "measure, dimension, own_agg, expected_expr, expected_expr_after_loading_again",
    (
        ("agg: count", _IS_GIFT, "sum", "1", "1"),
        ("agg: count", _IS_GIFT, "count", "1", "1"),
        ("agg: count, expr: tag_name", _IS_GIFT, "sum", _COUNT_OF_NAMES, _COUNT_OF_NAMES),
        ("agg: count, expr: tag_name", _IS_GIFT, "count", _COUNT_OF_NAMES, _COUNT_OF_NAMES),
        # Without a dimension, these are the expressions from before there were dimensions with a measure. An own `count` is
        # for all rows at first, which is a known problem.
        ("agg: count, expr: 1", _NO_CALCULATION, "count", "1", "1"),
        ("agg: count, expr: tag_name", _NO_CALCULATION, "sum", _COUNT_OF_NAMES, _COUNT_OF_NAMES),
        (
            "agg: count, expr: tag_name",
            _NO_CALCULATION,
            "count",
            f"CASE WHEN ({_COUNT_OF_NAMES}) IS NOT NULL THEN 1 ELSE 0 END",
            _COUNT_OF_NAMES,
        ),
        # A dimension makes no difference for a measure that isn't a count.
        *(
            (
                f'agg: average, expr: "{_POINTS}"',
                dimension,
                "count",
                f"CASE WHEN ({_POINTS}) IS NOT NULL THEN 1 ELSE 0 END",
                _POINTS,
            )
            for dimension in (_IS_GIFT, _NO_CALCULATION)
        ),
    ),
)
def test_measure_and_own_aggregation(
    measure: str, dimension: str, own_agg: str, expected_expr: str, expected_expr_after_loading_again: str
) -> None:
    """The expression is from the measure. A count that a dimension uses too is only converted once."""
    own_settings = f"expr: tag_id, metric_aggregation_params: {{semantic_model: tags, agg: {own_agg}}}"
    metric_yaml = _TAG_METRIC.replace("{measure: some_measure}", f"{{measure: some_measure, {own_settings}}}")
    manifest = _build(
        f"{{name: some_measure, {measure}}}", dimension, _LAST_LINE, f"{_LAST_LINE}{metric_yaml}", is_transformed=True
    ).semantic_manifest
    loaded_again = PydanticSemanticManifestTransformer.transform(PydanticSemanticManifest.parse_raw(manifest.json()))
    for loaded_manifest, expr in ((manifest, expected_expr), (loaded_again, expected_expr_after_loading_again)):
        (type_params,) = (metric.type_params for metric in loaded_manifest.metrics if metric.name == "some_metric")
        assert type_params.metric_aggregation_params is not None
        assert (type_params.metric_aggregation_params.agg, type_params.expr) == (AggregationType.SUM, expr)


def test_unsupported_measure_and_own_aggregation() -> None:
    """The metric has the aggregation of the measure, so that an engine that doesn't validate can't return a number."""
    params = _load_own_aggregation("agg: any, expr: weight > 1", "agg: sum")
    assert params.agg is AggregationType.ANY


def test_where_of_measure_and_own_aggregation() -> None:
    """The metric has its own aggregation of the rows of the measure, which doesn't change if the manifest is loaded again."""
    for measure, own_settings in (
        ("agg: count, where: weight > 1", "agg: max"),
        (
            "agg: max_by, where: weight > 1, agg_params: {order_by: tagged_at}",
            "agg: min_by, agg_params: {order_by: weight}",
        ),
    ):
        params = _load_own_aggregation(measure, own_settings)
        assert params.agg in (AggregationType.MAX, AggregationType.MIN_BY)
        assert params.where == "weight > 1"
        assert params.agg_params is None or params.agg_params.order_by == "weight"


def _load_own_aggregation(measure: str, own_settings: str) -> PydanticMetricAggregationParams:
    """Return the loaded settings of a metric that has both."""
    metric_yaml = _TAG_METRIC.replace(
        "{measure: some_measure}",
        f"{{measure: some_measure, metric_aggregation_params: {{semantic_model: tags, {own_settings}}}}}",
    )
    manifest = _build(
        f"{{name: some_measure, {measure}}}", _NO_CALCULATION, _LAST_LINE, f"{_LAST_LINE}{metric_yaml}", True
    ).semantic_manifest
    loaded_again = PydanticSemanticManifestTransformer.transform(PydanticSemanticManifest.parse_raw(manifest.json()))
    params, params_after_loading_again = (
        next(x.type_params.metric_aggregation_params for x in loaded_manifest.metrics if x.name == "some_metric")
        for loaded_manifest in (manifest, loaded_again)
    )
    assert params is not None and params == params_after_loading_again
    return params


@pytest.mark.parametrize("dimension", (_IS_GIFT, _NO_CALCULATION))
def test_loading_only_changes_counts(dimension: str) -> None:
    """Other measures don't get an `expr`."""
    manifest = _build("{name: some_measure, agg: max}", dimension, is_transformed=True).semantic_manifest
    (measure,) = manifest.semantic_models[0].measures
    assert "expr" not in measure.dict(exclude_unset=True)


def test_where_of_measure_is_in_metric() -> None:
    """A cumulative metric doesn't use an existing metric for all rows if its measure has a `where`."""
    other_metric = """
---
metric:
  name: number_of_tags
  type: simple
  type_params: {expr: '1', metric_aggregation_params: {semantic_model: tags, agg: sum}}
"""
    for where, expected_name in (("", "number_of_tags"), (", where: weight > 1", "some_measure")):
        manifest = _build(
            f"{{name: some_measure, agg: count{where}}}",
            _IS_GIFT,
            _LAST_LINE,
            f"{_LAST_LINE}{other_metric}{_TO_DATE_METRIC}",
            is_transformed=True,
        ).semantic_manifest
        name_to_metric = {metric.name: metric for metric in manifest.metrics}
        cumulative_type_params = name_to_metric["some_metric"].type_params.cumulative_type_params
        assert cumulative_type_params is not None and cumulative_type_params.metric is not None
        assert cumulative_type_params.metric.name == expected_name
        aggregation_params = name_to_metric[expected_name].type_params.metric_aggregation_params
        assert aggregation_params is not None
        assert aggregation_params.where == ("weight > 1" if where else None)


@pytest.mark.parametrize("is_transformed", (False, True))
def test_metric_needs_date(is_transformed: bool) -> None:
    """A measure needs a date if a metric uses it. `create_metric` adds one when the manifest is loaded."""
    for create_metric, metric_yaml in (
        ("false", _TAG_METRIC),
        ("false", _TO_DATE_METRIC),
        ("false", _CONVERSION_METRIC.replace("base_measure: some_measure", "base_measure: other_measure")),
        ("true", ""),
    ):
        if create_metric == "true" and not is_transformed:
            continue
        yaml_measures = (
            f"{{name: some_measure, agg: count, create_metric: {create_metric}}}\n"
            "    - {name: other_measure, agg: count}"
        )
        manifest = _build(
            yaml_measures, _IS_GIFT, _LAST_LINE, f"{_LAST_LINE}{metric_yaml}", is_transformed
        ).semantic_manifest
        manifest.semantic_models[0].defaults = None
        # In the conversion metric, only the other measure has a date.
        for measure in manifest.semantic_models[0].measures:
            measure.agg_time_dimension = "tagged_at" if measure.name == "other_measure" else None
        result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(manifest)
        assert any("measure 'some_measure' needs an aggregation time dimension" in x.message for x in result.errors)


_START = "Dimension `some_value` in semantic model `tags` isn't valid. "
_MEASURE_START = "Measure `some_measure` in semantic model `tags` isn't valid. "


@pytest.mark.parametrize(
    "measure, dimension, message",
    (
        (
            "agg: count",
            "type: categorical, measure: some_measure",
            "With a `measure`, it also needs an `entity` that the value is for, such as `entity: order`.",
        ),
        (
            "agg: count",
            "type: categorical, entity: order",
            "With an `entity`, it also needs a `measure`. Without both, it describes the primary entity.",
        ),
        (
            "agg: count",
            "type: categorical, expr: tag_name, measure: some_measure, entity: order",
            "It can't have an `expr` next to `measure`. Put the SQL in the measure.",
        ),
        (
            "agg: count",
            "type: categorical, measure: other, entity: order",
            "Semantic model `tags` has no measure `other`.",
        ),
        (
            "agg: count",
            "type: categorical, measure: order_count, entity: order",
            "Semantic model `tags` has no measure `order_count`. It's in `orders`, but a dimension can only use a measure of "
            "the same semantic model.",
        ),
        *(
            (
                f"{measure}, expr: weight",
                "type: categorical, measure: some_measure, entity: order",
                f"Measure `some_measure` has `{setting}`, which only works for metrics. Use another measure.",
            )
            for measure, setting in (
                ("agg: sum, non_additive_dimension: {name: tagged_at}", "non_additive_dimension"),
                (
                    "agg: percentile, agg_params: {percentile: 0.9, use_discrete_percentile: true}",
                    "use_discrete_percentile",
                ),
                (
                    "agg: percentile, agg_params: {percentile: 0.9, use_approximate_percentile: true}",
                    "use_approximate_percentile",
                ),
                ("agg: median, agg_params: {use_approximate_percentile: true}", "use_approximate_percentile"),
            )
        ),
        *(
            (
                f"agg: {agg}",
                f"{_TIME}, measure: some_measure, entity: order",
                f"Measure `some_measure` has `agg: {agg.split(',')[0]}`, which isn't a time. Use `type: categorical`, or a "
                "measure with `min`, `max`, `min_by` or `max_by`.",
            )
            for agg in (
                "any, expr: true",
                "count",
                "count_distinct",
                "sum",
                "average",
                "median",
                "stddev",
                "percentile, agg_params: {percentile: 0.5}",
            )
        ),
        (
            "agg: min, expr: tag_name",
            "type: categorical, measure: some_measure, entity: tag",
            "`entity: tag` has to be a foreign entity of semantic model `tags`, or its role. It has `order`, `buyer`.",
        ),
        # An entity with a role only has that name.
        (
            "agg: min, expr: tag_name",
            "type: categorical, measure: some_measure, entity: customer",
            "`entity: customer` has to be a foreign entity of semantic model `tags`, or its role. It has `order`, `buyer`.",
        ),
        (
            "agg: min, expr: tag_name",
            "type: categorical, is_partition: true, measure: some_measure, entity: order",
            "With a `measure`, it can't be a partition or a part of a validity window.",
        ),
        (
            "agg: min, expr: tagged_at",
            "type: time, type_params: {time_granularity: day, validity_params: {is_start: true}}, measure: some_measure, "
            "entity: order",
            "With a `measure`, it can't be a partition or a part of a validity window.",
        ),
    ),
)
@pytest.mark.parametrize("is_transformed", (False, True))
def test_invalid_dimensions(measure: str, dimension: str, message: str, is_transformed: bool) -> None:
    """The message says what to change, before and after the transformations."""
    manifest = _build(
        f"{{name: some_measure, {measure}}}",
        f"{{name: some_value, {dimension}}}",
        _ORDERS,
        f"{_ORDERS}\n  measures: [{{name: order_count, agg: count}}]",
        is_transformed,
    ).semantic_manifest
    assert f"{_START}{message}" in _find_problems(manifest)


@pytest.mark.parametrize("dimension", (_IS_GIFT, "{name: tag_name, type: categorical}"))
@pytest.mark.parametrize(
    "measure, message",
    (
        (
            "agg: max_by, expr: tag_name",
            "`max_by` needs an `order_by` in `agg_params`, such as the column with the time of the row.",
        ),
        (
            "agg: max, expr: tag_name, agg_params: {order_by: tagged_at}",
            "`max` can't have an `order_by`. That's only for `min_by` and `max_by`.",
        ),
        ("agg: any", "`any` needs an `expr` with a condition, such as `tag_name = 'gift'`."),
        *(
            (
                f"agg: min_by, expr: tag_name, agg_params: {{order_by: {empty}}}",
                "`min_by` needs an `order_by` in `agg_params`, such as the column with the time of the row.",
            )
            for empty in ("''", "' '")
        ),
        *(
            (
                f"agg: count, where: {empty}",
                "The `where` is empty. Add a condition, such as `tag_name = 'gift'`, or leave it out.",
            )
            for empty in ("''", "' '")
        ),
    ),
)
@pytest.mark.parametrize("metric_yaml", ("", _TAG_METRIC))
def test_invalid_measures(metric_yaml: str, dimension: str, measure: str, message: str) -> None:
    """These are errors whether or not a dimension or a metric uses the measure."""
    manifest = _build(
        f"{{name: some_measure, {measure}}}", dimension, _LAST_LINE, f"{_LAST_LINE}{metric_yaml}", is_transformed=True
    ).semantic_manifest
    assert [x for x in _find_problems(manifest) if not x.endswith(_ANY)] == [f"{_MEASURE_START}{message}"]


@pytest.mark.parametrize("percentile", ("0", "1", "-0.1", "90", ".nan"))
def test_invalid_percentile(percentile: str) -> None:
    """The rules for the percentile of a measure are the same for dimensions."""
    measure = f"{{name: some_measure, agg: percentile, expr: weight, agg_params: {{percentile: {percentile}}}}}"
    manifest = _build(measure, _IS_GIFT, is_transformed=True).semantic_manifest
    result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(manifest)
    (error,) = result.errors
    assert "must be between 0 and 1 (non-inclusive)" in error.message


def test_percentile_of_other_aggregation() -> None:
    """A percentile of 0 isn't ignored either."""
    manifest = _build("{name: some_measure, agg: sum, expr: weight, agg_params: {percentile: 0}}", _IS_GIFT)
    result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(
        manifest.semantic_manifest
    )
    (error,) = result.errors
    assert "with aggregation 'sum' uses agg_params (percentile)" in error.message


def test_same_name_as_measure() -> None:
    """A measure and a dimension can't have the same name, also in different semantic models."""
    dimension = _IS_GIFT.replace("is_gift", "some_measure")
    (problem,) = _find_problems(_build(_GIFT_TAGS, dimension).semantic_manifest)
    assert problem == (
        "Dimension `some_measure` in semantic model `tags` isn't valid. Semantic model `tags` has a measure with the same "
        "name. Rename one of them."
    )
    new = f"{_ORDERS}\n  measures: [{{name: is_gift, agg: count}}]"
    (problem,) = _find_problems(_build(_GIFT_TAGS, _IS_GIFT, _ORDERS, new).semantic_manifest)
    assert "Semantic model `orders` has a measure with the same name." in problem


_ANY = "`any` is true or false, and the value of a metric has to be a number."
_NO_FILL = "`fill_nulls_with` isn't available for `max_by`, as no row has that value."
_NO_FILL_FOR_STDDEV = (
    "`fill_nulls_with` isn't available for `stddev`, as there's no standard deviation for fewer than two values. 0 would say "
    "that all values are the same."
)
_NO_AVERAGE = "`period_agg: average` isn't available for `max_by`."
_NOT_A_BALANCE = "`max_by` can't have a `non_additive_dimension`, as it already chooses one row."


@pytest.mark.parametrize("is_transformed", (False, True))
@pytest.mark.parametrize("metric_yaml", (_TAG_METRIC, _TO_DATE_METRIC, _CONVERSION_METRIC))
@pytest.mark.parametrize(
    "measure, message",
    (
        ("agg: any, expr: true", _ANY),
        (
            "agg: max_by, expr: weight, agg_params: {order_by: tagged_at}, non_additive_dimension: {name: tagged_at}",
            _NOT_A_BALANCE,
        ),
    ),
)
def test_measure_without_metrics(measure: str, message: str, metric_yaml: str, is_transformed: bool) -> None:
    """Metrics can't have these settings."""
    manifest = _build(
        f"{{name: some_measure, {measure}}}", _IS_GIFT, _LAST_LINE, f"{_LAST_LINE}{metric_yaml}", is_transformed
    ).semantic_manifest
    assert f"Metric `some_metric` can't use measure `some_measure`. {message}" in _find_problems(manifest)


@pytest.mark.parametrize("is_transformed", (False, True))
@pytest.mark.parametrize("metric_name", ("some_measure", "some_metric"))
@pytest.mark.parametrize(
    "measure, message",
    (
        ("agg: any, expr: true", _ANY),
        (
            "agg: max_by, agg_params: {order_by: tagged_at}, non_additive_dimension: {name: tagged_at}",
            _NOT_A_BALANCE,
        ),
    ),
)
def test_measure_with_create_metric(measure: str, message: str, metric_name: str, is_transformed: bool) -> None:
    """It's one error, also if there's already another metric with the name, so that none is added."""
    manifest = _build(
        f"{{name: some_measure, {measure}, create_metric: true}}",
        _NO_CALCULATION,
        "name: tag_count",
        f"name: {metric_name}",
        is_transformed,
    ).semantic_manifest
    (problem,) = _find_problems(manifest)
    assert problem.startswith(f"{_MEASURE_START}It can't have `create_metric: true`. {message}")


@pytest.mark.parametrize("is_transformed", (False, True))
@pytest.mark.parametrize(
    "aggregation, message",
    (
        ("agg: any", _ANY),
        *(
            (
                f"agg: min_by{agg_params}",
                "`min_by` needs an `order_by` in `agg_params`, such as the column with the time of the row.",
            )
            for agg_params in ("", ", agg_params: {order_by: ''}", ", agg_params: {order_by: ' '}")
        ),
        (
            "agg: max_by, agg_params: {order_by: tagged_at}, non_additive_dimension: {name: tagged_at}",
            _NOT_A_BALANCE,
        ),
        ("agg: sum, agg_params: {order_by: tagged_at}", "`sum` can't have an `order_by`."),
    ),
)
def test_metric_with_own_aggregation(aggregation: str, message: str, is_transformed: bool) -> None:  # noqa: D103
    manifest = _build(
        _GIFT_TAGS, _IS_GIFT, _LAST_LINE, f"{aggregation}, agg_time_dimension: tagged_at}}\n", is_transformed
    ).semantic_manifest
    assert _find_problems(manifest) == [f"Metric `tag_count` isn't valid. {message}"]


@pytest.mark.parametrize("is_transformed", (False, True))
@pytest.mark.parametrize(
    "measure, aggregation, expected_problems",
    (
        ("agg: sum", "agg: any", [f"Metric `some_metric` isn't valid. {_ANY}"]),
        (
            "agg: sum",
            "agg: sum, agg_params: {order_by: a}",
            ["Metric `some_metric` isn't valid. `sum` can't have an `order_by`."],
        ),
        # The measure has the same problem.
        ("agg: any, expr: true", "agg: any", [f"Metric `some_metric` can't use measure `some_measure`. {_ANY}"]),
        # The metric doesn't use the `order_by` of the measure.
        (
            "agg: max_by, agg_params: {order_by: tagged_at}",
            "agg: max_by",
            [
                "Metric `some_metric` isn't valid. `max_by` needs an `order_by` in `agg_params`, such as the column with the "
                "time of the row."
            ],
        ),
        ("agg: count, where: weight > 1", "agg: max_by, agg_params: {order_by: tagged_at}", []),
    ),
)
def test_own_aggregation_next_to_measure(
    measure: str, aggregation: str, expected_problems: Sequence[str], is_transformed: bool
) -> None:
    """The metric calculates with its own aggregation, so that one is checked too."""
    metric_yaml = _TAG_METRIC.replace(
        "{measure: some_measure}",
        f"{{measure: some_measure, metric_aggregation_params: {{semantic_model: tags, {aggregation}}}}}",
    )
    manifest = _build(
        f"{{name: some_measure, {measure}}}", _IS_GIFT, _LAST_LINE, f"{_LAST_LINE}{metric_yaml}", is_transformed
    ).semantic_manifest
    assert _find_problems(manifest) == expected_problems


@pytest.mark.parametrize("is_transformed", (False, True))
# The second one doesn't exist.
@pytest.mark.parametrize("model_name", ("orders", "order"))
def test_own_aggregation_of_another_model(model_name: str, is_transformed: bool) -> None:
    """The `where` of the measure is for the rows of its own table, which can have columns with the same names."""
    own_aggregation = (
        f"metric_aggregation_params: {{semantic_model: {model_name}, agg: count, agg_time_dimension: ordered_at}}"
    )
    metric_yaml = _TAG_METRIC.replace("some_measure}", f"some_measure, expr: '1', {own_aggregation}}}")
    for where, expected_problems in (
        (
            ", where: weight > 1",
            [
                "Metric `some_metric` can't use measure `some_measure`. Its `where` is for the rows of semantic model `tags`, "
                f"and the metric has its own aggregation of `{model_name}`."
            ],
        ),
        # This isn't useful, but it was already possible.
        ("", []),
    ):
        manifest = _build(
            f"{{name: some_measure, agg: count{where}}}",
            _IS_GIFT,
            _ORDERS,
            f"{_ORDERS}\n  dimensions: [{{name: ordered_at, {_TIME}}}]",
            is_transformed,
            metric_yaml,
        ).semantic_manifest
        assert _find_problems(manifest) == expected_problems


def test_where_in_metric() -> None:
    """The YAML can't have it, but a manifest in JSON can."""
    with pytest.raises(SemanticManifestValidationException, match="'where' was unexpected"):
        _build(_GIFT_TAGS, _IS_GIFT, _LAST_LINE, "agg: count, where: weight > 1}\n")
    manifest = _build(_GIFT_TAGS, _IS_GIFT, is_transformed=True).semantic_manifest
    aggregation_params = manifest.metrics[0].type_params.metric_aggregation_params
    assert aggregation_params is not None
    aggregation_params.where = "weight > 1"
    assert _find_problems(PydanticSemanticManifest.parse_raw(manifest.json())) == [
        "Metric `tag_count` isn't valid. `where` is only for measures. Use a `filter` in the metric instead."
    ]


_LAST_WEIGHT = "agg: max_by, expr: weight, agg_params: {order_by: tagged_at}"
_BY_TIME = "agg: max_by, agg_params: {order_by: tagged_at}"
_OWN_LAST_WEIGHT_METRIC = """
---
metric:
  name: some_metric
  type: simple
  type_params:
    expr: weight
    metric_aggregation_params: {semantic_model: tags, agg: max_by, agg_params: {order_by: tagged_at}}
"""
_OWN_LAST_WEIGHT_TO_DATE_METRIC = (
    _OWN_LAST_WEIGHT_METRIC.replace("some_metric", "last_weight")
    + """
---
metric:
  name: some_metric
  type: cumulative
  type_params: {cumulative_type_params: {metric: {name: last_weight}}}
"""
)
_TIME_DIMENSION_LINE = "    - {name: tagged_at, type: time, type_params: {time_granularity: day}}\n"


@pytest.mark.parametrize("is_transformed", (False, True))
@pytest.mark.parametrize(
    "metric_yaml", (_TAG_METRIC, _TO_DATE_METRIC, _OWN_LAST_WEIGHT_METRIC, _OWN_LAST_WEIGHT_TO_DATE_METRIC)
)
@pytest.mark.parametrize(
    "measure",
    (
        _LAST_WEIGHT,
        f"{_LAST_WEIGHT}, where: weight > 1",
        "agg: count, where: weight > 1",
        "agg: stddev, expr: weight",
        "agg: stddev, expr: weight, where: weight > 1, non_additive_dimension: {name: tagged_at}",
    ),
)
def test_valid_metric(measure: str, metric_yaml: str, is_transformed: bool) -> None:  # noqa: D103
    manifest = _build(
        f"{{name: some_measure, {measure}, create_metric: true}}",
        _NO_CALCULATION,
        _LAST_LINE,
        f"{_LAST_LINE}{metric_yaml}",
        is_transformed,
    ).semantic_manifest
    assert _find_problems(manifest) == []
    result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(manifest)
    assert result.errors == ()


@pytest.mark.parametrize("is_transformed", (False, True))
@pytest.mark.parametrize(
    "metric_yaml, prefix",
    (
        (_TAG_METRIC, "can't use measure `some_measure`."),
        (_TO_DATE_METRIC, "can't use measure `some_measure`."),
        (_OWN_LAST_WEIGHT_METRIC, "isn't valid."),
    ),
)
@pytest.mark.parametrize(
    "old, new, message",
    (
        (
            _TIME_DIMENSION_LINE,
            f"{_TIME_DIMENSION_LINE}    - {{name: region, type: categorical, is_partition: true}}\n",
            "`max_by` can't choose a row, as semantic model `tags` has partitions.",
        ),
        (
            _TIME_DIMENSION_LINE,
            f"{_TIME_DIMENSION_LINE}"
            "    - {name: valid_from, type: time, type_params: {time_granularity: day, validity_params: {is_start: true}}}\n"
            "    - {name: valid_to, type: time, type_params: {time_granularity: day, validity_params: {is_end: true}}}\n",
            "`max_by` can't choose a row, as semantic model `tags` has rows that are only valid for a period.",
        ),
        (
            "  entities:\n    - {name: tag, type: primary, expr: tag_id}\n",
            "  primary_entity: tag\n  entities:\n",
            "`max_by` needs a primary or unique entity with a column in semantic model `tags`, so that it's always the same "
            "row if several have the same `order_by`.",
        ),
    ),
)
def test_metric_on_rows_that_cannot_be_used(
    old: str, new: str, message: str, metric_yaml: str, prefix: str, is_transformed: bool
) -> None:
    """Without these problems, `test_valid_metric` has the same metrics."""
    yaml = _YAML.replace(old, new)
    assert yaml != _YAML
    manifest = parse_yaml_files_to_validation_ready_semantic_manifest(
        [
            EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE,
            YamlConfigFile(
                filepath="shop.yaml",
                contents=yaml.replace("$measure", f"{{name: some_measure, {_LAST_WEIGHT}}}").replace(
                    "$dimension", _NO_CALCULATION
                )
                + metric_yaml,
            ),
        ],
        apply_transformations=is_transformed,
    ).semantic_manifest
    assert f"Metric `some_metric` {prefix} {message}" in _find_problems(manifest)


@pytest.mark.parametrize("is_transformed", (False, True))
@pytest.mark.parametrize(
    "metric_yaml, old, new, message",
    (
        *(
            (metric_yaml, "{measure: some_measure}", "{measure: {name: some_measure, fill_nulls_with: 0}}", _NO_FILL)
            for metric_yaml in (_TAG_METRIC, _TO_DATE_METRIC)
        ),
        (_OWN_LAST_WEIGHT_METRIC, "    expr: weight\n", "    expr: weight\n    fill_nulls_with: 0\n", _NO_FILL),
        # A cumulative metric can name a measure, a metric with its own aggregation, or a metric on a measure.
        (_TO_DATE_METRIC, "{measure: some_measure}", "{fill_nulls_with: 0, measure: some_measure}", _NO_FILL),
        (
            _OWN_LAST_WEIGHT_TO_DATE_METRIC,
            "{cumulative_type_params: {metric:",
            "{fill_nulls_with: 0, cumulative_type_params: {metric:",
            _NO_FILL,
        ),
        *(
            (
                _TAG_METRIC.replace("some_metric", "last_weight") + _TO_DATE_METRIC,
                "type: cumulative\n  type_params: {measure: some_measure}",
                f"type: cumulative\n  type_params: {{{settings}}}",
                message,
            )
            for settings, message in (
                ("fill_nulls_with: 0, cumulative_type_params: {metric: {name: last_weight}}", _NO_FILL),
                ("cumulative_type_params: {metric: {name: last_weight}, period_agg: average}", _NO_AVERAGE),
            )
        ),
        (
            _TO_DATE_METRIC,
            "{measure: some_measure}",
            "{measure: some_measure, cumulative_type_params: {period_agg: average}}",
            _NO_AVERAGE,
        ),
        (
            _OWN_LAST_WEIGHT_TO_DATE_METRIC,
            "{metric: {name: last_weight}}",
            "{metric: {name: last_weight}, period_agg: average}",
            _NO_AVERAGE,
        ),
    ),
)
def test_settings_that_do_not_work_with_one_row(
    metric_yaml: str, old: str, new: str, message: str, is_transformed: bool
) -> None:
    """The same settings are fine for a sum. A standard deviation can't have a fill value either."""
    changed_yaml = metric_yaml.replace(old, new)
    assert changed_yaml != metric_yaml
    for measure, metric, expected_problems in (
        (_LAST_WEIGHT, changed_yaml, [f"Metric `some_metric` isn't valid. {message}"]),
        ("agg: sum, expr: weight", changed_yaml.replace(_BY_TIME, "agg: sum"), []),
        (
            "agg: stddev, expr: weight",
            changed_yaml.replace(_BY_TIME, "agg: stddev"),
            [f"Metric `some_metric` isn't valid. {_NO_FILL_FOR_STDDEV}"] if message == _NO_FILL else [],
        ),
    ):
        manifest = _build(
            f"{{name: some_measure, {measure}}}", _NO_CALCULATION, _LAST_LINE, f"{_LAST_LINE}{metric}", is_transformed
        ).semantic_manifest
        problems = _find_problems(manifest)
        # Loading adds the metric that a cumulative metric reads, which has the problem too.
        assert [problem for problem in problems if "`some_metric`" in problem] == expected_problems


@pytest.mark.parametrize("is_transformed", (False, True))
@pytest.mark.parametrize(
    "agg, other_agg, settings, expected_problems",
    (
        ("max_by", "sum", "fill_nulls_with: 0", [f"Metric `some_metric` isn't valid. {_NO_FILL}"]),
        ("sum", "max_by", "fill_nulls_with: 0", []),
        ("max_by", "sum", "join_to_timespine: true", []),
    ),
)
def test_cumulative_settings_of_simple_metric(
    agg: str, other_agg: str, settings: str, expected_problems: Sequence[str], is_transformed: bool
) -> None:
    """A simple metric ignores these settings, so only its own aggregation counts."""
    last_weight = _OWN_LAST_WEIGHT_METRIC.replace("some_metric", "other_metric")
    metrics = {"max_by": _OWN_LAST_WEIGHT_METRIC, "sum": _OWN_LAST_WEIGHT_METRIC.replace(_BY_TIME, "agg: sum")}
    other_metrics = {"max_by": last_weight, "sum": last_weight.replace(_BY_TIME, "agg: sum")}
    unused_settings = "cumulative_type_params: {metric: {name: other_metric}, period_agg: average}"
    metric_yaml = metrics[agg].replace(
        "    expr: weight\n", f"    expr: weight\n    {settings}\n    {unused_settings}\n"
    )
    manifest = _build(
        "{name: some_measure, agg: sum, expr: weight}",
        _NO_CALCULATION,
        is_transformed=is_transformed,
        metric_yaml=f"{metric_yaml}{other_metrics[other_agg]}",
    ).semantic_manifest
    assert _find_problems(manifest) == expected_problems


@pytest.mark.parametrize("is_transformed", (False, True))
@pytest.mark.parametrize(
    "aggregation",
    (*(f"agg: {agg}, agg_params: {{order_by: tagged_at}}" for agg in ("min_by", "max_by")), "agg: stddev"),
)
def test_conversion_metric(aggregation: str, is_transformed: bool) -> None:
    """Conversion metrics count rows, which can have a `where`."""
    metric_yaml = _CONVERSION_METRIC.replace("base_measure: some_measure", "base_metric: {name: tag_count}")
    for measure, expected_errors in (
        (f"{aggregation}, expr: weight", 1),
        ("agg: count, where: weight > 1", 0),
    ):
        manifest = _build(
            f"{{name: some_measure, {measure}}}",
            _NO_CALCULATION,
            _LAST_LINE,
            f"{_LAST_LINE}{metric_yaml}",
            is_transformed,
        ).semantic_manifest
        result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(manifest)
        reason = "a conversion metric needs a number of events"
        messages = [error.message for error in result.errors if reason in error.message]
        assert len(messages) == len(result.errors) == expected_errors


_FIRST_TAG = "{name: some_measure, agg: min_by, expr: tag_name, agg_params: {order_by: tagged_at}}"
_SOME_VALUE = "{name: some_value, type: categorical, measure: some_measure, entity: order}"


@pytest.mark.parametrize(
    "old, new, message",
    (
        (
            _SOME_VALUE,
            f"{_SOME_VALUE}\n    - {{name: region, type: categorical, is_partition: true}}",
            "Semantic model `tags` has partitions, so an entity has too many rows in it.",
        ),
        (
            _SOME_VALUE,
            f"{_SOME_VALUE}\n"
            "    - {name: valid_from, type: time, type_params: {time_granularity: day, validity_params: {is_start: true}}}\n"
            "    - {name: valid_to, type: time, type_params: {time_granularity: day, validity_params: {is_end: true}}}",
            "Semantic model `tags` has rows that are only valid for a period, so an entity has too many rows in it.",
        ),
        (
            "  entities:\n    - {name: tag, type: primary, expr: tag_id}\n",
            "  primary_entity: tag\n  entities:\n",
            "`min_by` needs a primary or unique entity with a column in semantic model `tags`, so that it's always the same "
            "row if several have the same `order_by`.",
        ),
    ),
)
def test_rows_that_cannot_be_used(old: str, new: str, message: str) -> None:  # noqa: D103
    assert f"{_START}{message}" in _find_problems(_build(_FIRST_TAG, _SOME_VALUE, old, new).semantic_manifest)


def test_unique_entity_for_ties() -> None:  # noqa: D103
    yaml_change = ("    - {name: tag, type: primary, expr: tag_id}\n", "    - {name: tag_row, type: unique}\n")
    manifest = _build(
        _FIRST_TAG,
        _SOME_VALUE,
        "  entities:\n" + yaml_change[0],
        "  primary_entity: tag\n  entities:\n" + yaml_change[1],
    )
    assert _find_problems(manifest.semantic_manifest) == []


@pytest.mark.parametrize(
    "old, new",
    (
        ("agg: count, agg_time_dimension: tagged_at", "agg: count, agg_time_dimension: first_tagged_at"),
        ("defaults: {agg_time_dimension: tagged_at}", "defaults: {agg_time_dimension: first_tagged_at}"),
    ),
)
def test_date_of_metric(old: str, new: str) -> None:
    """A metric needs a date of each row."""
    dimension = f"{{name: first_tagged_at, {_TIME}, measure: some_measure, entity: order}}"
    manifest = _build("{name: some_measure, agg: min, expr: tagged_at}", dimension, old, new).semantic_manifest
    result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(manifest)
    assert any("first_tagged_at" in error.message for error in result.errors)


@pytest.mark.parametrize(
    "measure, dimension, message",
    (
        ("{name: some_measure}", _IS_GIFT, "'agg' is a required property"),
        ("{name: some_measure, agg: mode}", _IS_GIFT, "'mode' is not one of"),
        ("{name: some_measure, agg: max_by, order_by: a}", _IS_GIFT, "'order_by' was unexpected"),
        (
            "{name: some_measure, agg: percentile, agg_params: {percentile: half}}",
            _IS_GIFT,
            "'half' is not of type 'number'",
        ),
        (
            _GIFT_TAGS,
            "{name: some_value, type: categorical, aggregation: {per: order, agg: any}}",
            "'aggregation' was unexpected",
        ),
        (_GIFT_TAGS, _IS_GIFT.replace("some_measure", "[some_measure]"), "is not of type 'string'"),
        (_GIFT_TAGS, _IS_GIFT.replace("order", "[order]"), "is not of type 'string'"),
    ),
)
def test_schema(measure: str, dimension: str, message: str) -> None:  # noqa: D103
    with pytest.raises(SemanticManifestValidationException, match=message):
        _build(measure, dimension)


_ORDERS = "entities: [{name: order, type: primary, expr: order_id}]"
_DIMENSION = "dimensions: [{name: is_gift, type: categorical}]"


@pytest.mark.parametrize(
    "new",
    (
        f"{_ORDERS}\n  {_DIMENSION}",
        f"primary_entity: order\n  entities: [{{name: note, type: unique}}]\n  {_DIMENSION}",
        f"entities: [{{name: note, type: primary}}, {{name: order, type: unique}}]\n  {_DIMENSION}",
        "entities: [{name: note, type: primary}, {name: order, type: foreign}]\n"
        "  measures: [{name: other_measure, agg: max, expr: a}]\n"
        "  dimensions: [{name: is_gift, type: categorical, measure: other_measure, entity: order}]",
        # Another role is the same entity.
        "entities: [{name: note, type: primary}, {name: order, role: first_order, type: foreign}]\n"
        "  measures: [{name: other_measure, agg: max, expr: a}]\n"
        "  dimensions: [{name: is_gift, type: categorical, measure: other_measure, entity: first_order}]",
    ),
    ids=("primary", "primary_entity", "unique", "measure", "role"),
)
def test_second_definition(new: str) -> None:
    """The name of an order's dimension is for any table with the key of an order, so it can't have two meanings."""
    (problem,) = _find_problems(_build(_GIFT_TAGS, _IS_GIFT, _ORDERS, new).semantic_manifest)
    assert problem.startswith("The name `order__is_gift` has more than one definition: in semantic model ")
    assert "`tags`" in problem and "`orders`" in problem


@pytest.mark.parametrize(
    "new",
    (
        # The same name in a query would be `note__is_gift`.
        f"entities: [{{name: note, type: primary}}, {{name: order, type: foreign}}]\n  {_DIMENSION}",
        # No other table has a row for each order.
        "entities: [{name: note, type: primary}]",
    ),
)
def test_entity_without_other_definition(new: str) -> None:  # noqa: D103
    manifest = _build(_GIFT_TAGS, _IS_GIFT, _ORDERS, new).semantic_manifest
    assert SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(manifest).all_issues == ()
