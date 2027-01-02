"""Checks that a metric only has the fields that its type uses, and that what it refers to exists."""
from __future__ import annotations

import logging
from typing import Optional, Sequence, Union

import pytest
import yaml

from ehat_semantic_interfaces.implementations.metric import PydanticMetricTypeParams
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.parsing.dir_to_model import parse_yaml_files_to_semantic_manifest
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from ehat_semantic_interfaces.transformations.semantic_manifest_transformer import PydanticSemanticManifestTransformer
from ehat_semantic_interfaces.type_enums import MetricType
from ehat_semantic_interfaces.validations.semantic_manifest_validator import SemanticManifestValidator
from ehat_semantic_interfaces.validations.type_params import FIELDS_OF_ALL_TYPES, METRIC_TYPE_TO_FIELDS, get_type_params
from tests_ehat_semantic_interfaces.example_project_configuration import EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE

logger = logging.getLogger(__name__)

_SHOP_YAML = """
semantic_model:
  name: orders
  node_relation: {schema_name: shop, alias: orders}
  defaults: {agg_time_dimension: ordered_at}
  entities:
    - {name: order, type: primary, expr: order_id}
    - {name: customer, type: foreign, expr: customer_id}
  measures:
    - {name: revenue_measure, agg: sum, expr: amount}
    - {name: order_measure, agg: count, expr: order_id}
    - {name: customer_measure, agg: count_distinct, expr: customer_id}
  dimensions:
    - {name: ordered_at, type: time, type_params: {time_granularity: day}}
    - {name: billed_month, type: time, type_params: {time_granularity: month}}
    - {name: status, type: categorical}
---
metric:
  name: revenue
  type: simple
  type_params:
    metric_aggregation_params: {semantic_model: orders, agg: sum}
    expr: amount
---
metric:
  name: order_count
  type: simple
  type_params:
    metric_aggregation_params: {semantic_model: orders, agg: count}
    expr: order_id
---
metric:
  name: customer_count
  type: simple
  type_params:
    metric_aggregation_params: {semantic_model: orders, agg: count_distinct}
    expr: customer_id
"""
_SIMPLE = "metric_aggregation_params: {semantic_model: orders, agg: sum}, expr: amount"
_SIMPLE_WITH_MEASURE = "measure: revenue_measure"
_RATIO = "numerator: {name: revenue}, denominator: {name: order_count}"
_DERIVED = "expr: revenue / 2, metrics: [{name: revenue}]"
_CUMULATIVE = "cumulative_type_params: {metric: {name: revenue}, window: 7 days}"
_CUMULATIVE_WITH_MEASURE = "measure: revenue_measure, cumulative_type_params: {window: 7 days}"
_CONVERSION = "conversion_type_params: {base_metric: {name: order_count}, conversion_metric: {name: customer_count}, entity: customer}"
_CONVERSION_WITH_MEASURES = (
    "conversion_type_params: {base_measure: order_measure, conversion_measure: customer_measure, entity: customer}"
)


def _build(metric_type: str, type_params: str, other_fields: str = "") -> PydanticSemanticManifest:
    """Parse a manifest with one more metric."""
    metric_yaml = f"---\nmetric:\n  name: some_metric\n  type: {metric_type}\n  type_params: {{{type_params}}}\n"
    return _parse(f"{_SHOP_YAML}{metric_yaml}  {other_fields}\n")


def _parse(shop_yaml: str) -> PydanticSemanticManifest:
    result = parse_yaml_files_to_semantic_manifest(
        [EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE, YamlConfigFile(filepath="shop.yml", contents=shop_yaml)]
    )
    assert result.issues.all_issues == ()
    return result.semantic_manifest


def _find_errors(manifest: PydanticSemanticManifest) -> Sequence[str]:
    result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(manifest)
    return [issue.message for issue in result.errors]


def test_all_fields_are_listed() -> None:
    """A new field needs a decision on which types use it."""
    (metric, *_) = _build("simple", _SIMPLE).metrics
    fields = {field.alias for field in PydanticMetricTypeParams.__fields__.values()}
    assert set(get_type_params(metric)) == fields - FIELDS_OF_ALL_TYPES
    assert set().union(*METRIC_TYPE_TO_FIELDS.values()) == fields - FIELDS_OF_ALL_TYPES
    assert set(METRIC_TYPE_TO_FIELDS) == set(MetricType)


@pytest.mark.parametrize("is_transformed", (False, True))
@pytest.mark.parametrize(
    "metric_type, type_params",
    (
        ("simple", _SIMPLE),
        ("simple", _SIMPLE_WITH_MEASURE),
        # 0 and `false` are values that somebody can write, but `false` is the default.
        ("simple", f"{_SIMPLE}, fill_nulls_with: 0, join_to_timespine: true"),
        ("simple", f"{_SIMPLE_WITH_MEASURE}, fill_nulls_with: 0, join_to_timespine: true"),
        ("ratio", _RATIO),
        # A filter on the metric uses it.
        ("ratio", f"{_RATIO}, fill_nulls_with: 0"),
        ("ratio", f"{_RATIO}, join_to_timespine: false, is_private: true"),
        ("ratio", "numerator: {name: revenue, offset_window: 1 month, alias: old}, denominator: {name: revenue}"),
        ("derived", _DERIVED),
        ("derived", f"{_DERIVED}, fill_nulls_with: 0"),
        (
            "derived",
            "expr: revenue - old, metrics: [{name: revenue}, {name: revenue, offset_window: 1 month, alias: old}]",
        ),
        ("cumulative", _CUMULATIVE),
        ("cumulative", f"{_CUMULATIVE}, fill_nulls_with: 0"),
        ("cumulative", _CUMULATIVE_WITH_MEASURE),
        # A ratio of two metrics on the same measure needs the alias, see `MeasureConstraintAliasesRule`.
        ("simple", "measure: {name: revenue_measure, alias: money}"),
        ("cumulative", "measure: {name: revenue_measure, alias: money}, window: 7 days"),
        ("cumulative", "measure: revenue_measure, grain_to_date: month"),
        ("conversion", _CONVERSION),
        ("conversion", f"{_CONVERSION}, fill_nulls_with: 0"),
        ("conversion", _CONVERSION_WITH_MEASURES),
    ),
)
def test_valid_metric(metric_type: str, type_params: str, is_transformed: bool) -> None:
    """Transformations fill in more fields, so their result has to be valid too."""
    manifest = _build(metric_type, type_params)
    if is_transformed:
        manifest = PydanticSemanticManifestTransformer.transform(manifest)
    assert _find_errors(manifest) == []


@pytest.mark.parametrize(
    "metric_type, type_params, field, types",
    (
        ("simple", f"{_SIMPLE}, window: 7 days", "window", "cumulative"),
        ("simple", f"{_SIMPLE_WITH_MEASURE}, metrics: [{{name: revenue}}]", "metrics", "derived"),
        ("ratio", f"{_RATIO}, window: 7 days", "window", "cumulative"),
        ("ratio", f"{_RATIO}, expr: revenue", "expr", "simple and derived"),
        ("derived", f"{_DERIVED}, join_to_timespine: true", "join_to_timespine", "simple"),
        ("derived", f"{_DERIVED}, measure: revenue_measure", "measure", "simple and cumulative"),
        ("derived", f"{_DERIVED}, numerator: {{name: revenue}}", "numerator", "ratio"),
        ("cumulative", f"{_CUMULATIVE}, expr: amount", "expr", "simple and derived"),
        ("cumulative", f"{_CUMULATIVE_WITH_MEASURE}, join_to_timespine: true", "join_to_timespine", "simple"),
        ("cumulative", f"{_CUMULATIVE}, {_SIMPLE.split(', expr')[0]}", "metric_aggregation_params", "simple"),
        ("conversion", f"{_CONVERSION}, window: 7 days", "window", "cumulative"),
        ("conversion", f"{_CONVERSION_WITH_MEASURES}, expr: amount", "expr", "simple and derived"),
    ),
)
def test_unused_field(metric_type: str, type_params: str, field: str, types: str) -> None:  # noqa: D103
    manifest = _build(metric_type, type_params)
    message = f"Metric `some_metric` is a {metric_type} metric, which doesn't use `{field}`. Remove it. Only {types} metrics use it."
    assert _find_errors(manifest) == [message]
    # YAML files are only validated after the transformations.
    assert message in _find_errors(PydanticSemanticManifestTransformer.transform(manifest))


@pytest.mark.parametrize(
    "metric_type, type_params, field",
    (
        (
            "cumulative",
            "cumulative_type_params: {metric: {name: revenue, offset_window: 1 month}, window: 7 days}",
            "offset_window",
        ),
        ("cumulative", "cumulative_type_params: {metric: {name: revenue, alias: money}, window: 7 days}", "alias"),
        (
            "conversion",
            _CONVERSION.replace("order_count}", "order_count, offset_to_grain: month}"),
            "offset_to_grain",
        ),
        ("conversion", _CONVERSION.replace("order_count}", "order_count, alias: money}"), "alias"),
    ),
)
def test_unused_field_of_input(metric_type: str, type_params: str, field: str) -> None:  # noqa: D103
    input_name = "order_count" if metric_type == "conversion" else "revenue"
    assert _find_errors(_build(metric_type, type_params)) == [
        f"Metric `some_metric` is a {metric_type} metric, which doesn't use the `{field}` of its input `{input_name}`. Remove it. "
        "Only ratio and derived metrics use it."
    ]


@pytest.mark.parametrize(
    "offset, message",
    (
        ("offset_window: 1 fortnight", "Invalid time granularity 'fortnight' in window: '1 fortnight'"),
        ("offset_to_grain: fortnight", "Invalid time granularity found in `offset_to_grain`: 'fortnight'"),
    ),
)
@pytest.mark.parametrize("metric_type", ("ratio", "derived"))
def test_offset_of_input(metric_type: str, offset: str, message: str) -> None:
    """Ratio metrics use these too, but only the ones of derived metrics were checked."""
    metric_input = f"{{name: revenue, alias: old, {offset}}}"
    type_params = {
        "ratio": f"numerator: {metric_input}, denominator: {{name: order_count}}",
        "derived": f"expr: old, metrics: [{metric_input}]",
    }[metric_type]
    (error,) = _find_errors(_build(metric_type, type_params))
    assert error.startswith(message)


def test_case_of_offset() -> None:
    """A grain can be in upper case, as everywhere else."""
    numerator = "{name: revenue, offset_to_grain: MONTH, alias: old}"
    assert _find_errors(_build("ratio", f"numerator: {numerator}, denominator: {{name: order_count}}")) == []


def test_metric_without_source() -> None:  # noqa: D103
    (error,) = _find_errors(_build("simple", "expr: amount"))
    assert error.startswith("Metric `some_metric` is a simple metric, and it doesn't say what to calculate.")


@pytest.mark.parametrize(
    "semantic_model, suggestion",
    (("order", "Did you mean `orders`?"), ("warehouse", "Use one of: `orders`.")),
)
def test_unknown_semantic_model(semantic_model: str, suggestion: str) -> None:  # noqa: D103
    for other_params in ("", ", non_additive_dimension: {name: ordered_at, window_choice: max}"):
        type_params = (
            f"metric_aggregation_params: {{semantic_model: {semantic_model}, agg: sum{other_params}}}, expr: amount"
        )
        assert _find_errors(_build("simple", type_params)) == [
            f"Metric `some_metric` uses the semantic model `{semantic_model}`, which doesn't exist. {suggestion}"
        ]


def test_type_params_of_categorical_dimension() -> None:  # noqa: D103
    manifest = _parse(
        _SHOP_YAML.replace(
            "{name: status, type: categorical}",
            "{name: status, type: categorical, type_params: {time_granularity: day}}",
        )
    )
    assert _find_errors(manifest) == [
        "Dimension `status` in semantic model `orders` is categorical, which doesn't use `type_params`. Remove them, or use "
        "`type: time`."
    ]


_MONTHLY = (
    "metric_aggregation_params: {semantic_model: orders, agg: sum, agg_time_dimension: billed_month}, expr: amount"
)


@pytest.mark.parametrize(
    "metric_type, type_params, time_granularity, error",
    (
        ("simple", _SIMPLE, "month", None),
        ("simple", _SIMPLE, "MONTH", None),
        ("simple", _SIMPLE, "day", None),
        ("simple", _MONTHLY, "month", None),
        ("simple", _SIMPLE, "fortnight", ", which isn't a standard time granularity. Use one of: `day`, `hour`, "),
        ("simple", _SIMPLE, "mnth", ", which isn't a standard time granularity. Did you mean `month`?"),
        # There is a custom one with this name. Queries can have it, but it can't be the default.
        ("simple", _SIMPLE_WITH_MEASURE, "martian_week", ", which isn't a standard time granularity. Use one of: "),
        ("simple", _SIMPLE, "hour", ", but it only has one date for each day. Use `day` or a longer one."),
        ("simple", _SIMPLE_WITH_MEASURE, "hour", ", but it only has one date for each day. Use `day` or a longer one."),
        ("simple", _MONTHLY, "week", ", but it only has one date for each month. Use `month` or a longer one."),
        ("ratio", _RATIO, "hour", ", but it only has one date for each day. Use `day` or a longer one."),
        ("derived", _DERIVED, "hour", ", but it only has one date for each day. Use `day` or a longer one."),
        ("cumulative", _CUMULATIVE, "hour", ", but it only has one date for each day. Use `day` or a longer one."),
        (
            "cumulative",
            _CUMULATIVE_WITH_MEASURE,
            "hour",
            ", but it only has one date for each day. Use `day` or a longer",
        ),
        ("conversion", _CONVERSION, "hour", ", but it only has one date for each day. Use `day` or a longer one."),
        (
            "conversion",
            _CONVERSION_WITH_MEASURES,
            "hour",
            ", but it only has one date for each day. Use `day` or a longer",
        ),
    ),
)
def test_time_granularity(metric_type: str, type_params: str, time_granularity: str, error: Optional[str]) -> None:
    """Metrics with a measure and metrics with their own aggregation have the same rules."""
    errors = _find_errors(_build(metric_type, type_params, other_fields=f"time_granularity: {time_granularity}"))
    if error is None:
        assert errors == []
    else:
        (actual_error,) = errors
        assert actual_error.startswith(f"Metric `some_metric` has `time_granularity: {time_granularity}`{error}")


@pytest.mark.parametrize(
    "aggregation, expr, message",
    (
        ("agg: percentile", "amount", "Metric 'some_metric' uses a PERCENTILE aggregation, which requires"),
        (
            "agg: sum, agg_params: {percentile: 0.5}",
            "amount",
            "uses agg_params (percentile) only relevant to Percentile",
        ),
        ("agg: count", "distinct amount", "uses a 'count' aggregation with a DISTINCT"),
        ("agg: count", None, "uses a COUNT aggregation, which requires an expr to be provided. Provide 'expr: 1'"),
        (
            "agg: sum, non_additive_dimension: {name: status, window_choice: max}",
            "amount",
            "is defined as a categorical dimension which is not supported",
        ),
        ("agg: percentile, agg_params: {percentile: 0.5}", "amount", None),
        ("agg: sum, non_additive_dimension: {name: ordered_at, window_choice: max}", "amount", None),
        # What the error says to write.
        ("agg: count", 1, None),
    ),
)
def test_settings_of_own_aggregation(aggregation: str, expr: Optional[Union[str, int]], message: Optional[str]) -> None:
    """The rules for measures apply to metrics as well, and have to be in the full validation."""
    expr_field = f", expr: {expr}" if expr is not None else ""
    errors = _find_errors(
        _build("simple", f"metric_aggregation_params: {{semantic_model: orders, {aggregation}}}{expr_field}")
    )
    assert len(errors) == (0 if message is None else 1)
    assert message is None or message in errors[0]


def test_context_of_non_additive_dimension() -> None:
    """The error has the metric and its line, and not the semantic model."""
    aggregation = "{semantic_model: orders, agg: sum, non_additive_dimension: {name: status, window_choice: max}}"
    manifest = _build("simple", f"metric_aggregation_params: {aggregation}, expr: amount")
    result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(manifest)
    (issue,) = result.errors
    assert issue.context is not None
    assert issue.context.context_str().startswith("with metric `some_metric` in file `shop.yml` on line #")


def test_non_additive_dimension_without_date() -> None:
    """The error says where to add the date."""
    aggregation = "{semantic_model: orders, agg: sum, non_additive_dimension: {name: ordered_at, window_choice: max}}"
    manifest = _build("simple", f"metric_aggregation_params: {aggregation}, expr: amount")
    manifest.semantic_models[0].defaults = None
    assert [error for error in _find_errors(manifest) if "non_additive_dimension" in error] == [
        "Metric `some_metric` has a `non_additive_dimension`, which needs a date. Add `agg_time_dimension` to its "
        "`metric_aggregation_params`, or to the `defaults` of semantic model `orders`."
    ]


def test_yaml_in_this_file() -> None:
    """The metrics in the tests are only different from a valid one in what they test."""
    assert len(tuple(yaml.safe_load_all(_SHOP_YAML))) == 4
    assert _find_errors(_parse(_SHOP_YAML)) == []
