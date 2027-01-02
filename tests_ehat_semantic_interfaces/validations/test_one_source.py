"""Checks that a metric has one definition. If there are two, nobody can tell which one ehat uses."""
from __future__ import annotations

import logging
from typing import Sequence

import pytest

from ehat_semantic_interfaces.implementations.metric import PydanticMetricInputMeasure
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.parsing.dir_to_model import (
    SemanticManifestBuildResult,
    parse_yaml_files_to_validation_ready_semantic_manifest,
)
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from ehat_semantic_interfaces.transformations.semantic_manifest_transformer import PydanticSemanticManifestTransformer
from ehat_semantic_interfaces.validations.semantic_manifest_validator import SemanticManifestValidator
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
    - {name: rev, agg: sum, expr: amount}
    - {name: weight, agg: sum}
    - {name: net_measure, agg: sum, expr: net}
    - {name: order_count, agg: count, expr: order_id}
    - {name: row_count, agg: count}
    - {name: gifts, agg: sum, expr: CASE WHEN is_gift THEN 1 ELSE 0 END}
    - {name: known_customers, agg: sum, expr: CASE WHEN customer_id IS NOT NULL THEN 1 ELSE 0 END}
    - {name: spread, agg: stddev, expr: amount}
    - {name: typical, agg: median, expr: amount}
    - {name: high, agg: percentile, expr: amount, agg_params: {percentile: 0.9}}
    - {name: gift_share, agg: average, expr: CASE WHEN is_gift THEN 1 ELSE 0 END}
    - {name: gift_count, agg: count, where: is_gift}
    - {name: gift_value, agg: sum, expr: amount, where: is_gift}
    - {name: last_price, agg: max_by, expr: price, agg_params: {order_by: paid_at}}
    - name: last_stock
      agg: sum
      expr: stock
      non_additive_dimension: {name: ordered_at, window_choice: max, window_groupings: [customer]}
      agg_time_dimension: ordered_at
  dimensions:
    - {name: ordered_at, type: time, type_params: {time_granularity: day}}
    - {name: paid_at, type: time, type_params: {time_granularity: day}}
---
semantic_model:
  name: refunds
  node_relation: {schema_name: shop, alias: refunds}
  defaults: {agg_time_dimension: refunded_at}
  entities: [{name: refund, type: primary, expr: refund_id}]
  dimensions: [{name: refunded_at, type: time, type_params: {time_granularity: day}}]
---
metric:
  name: revenue
  type: simple
  type_params: {metric_aggregation_params: {semantic_model: orders, agg: sum}, expr: amount}
---
metric:
  name: orders_made
  type: simple
  type_params: {metric_aggregation_params: {semantic_model: orders, agg: count}, expr: order_id}
"""


def _build(metric_yaml: str, is_transformed: bool = False) -> SemanticManifestBuildResult:
    """Parse a manifest with one more metric, or several."""
    return parse_yaml_files_to_validation_ready_semantic_manifest(
        [
            EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE,
            YamlConfigFile(filepath="shop.yml", contents=f"{_SHOP_YAML}---\n{metric_yaml}"),
        ],
        apply_transformations=is_transformed,
        raise_issues_as_exceptions=False,
    )


def _find_errors(manifest: PydanticSemanticManifest) -> Sequence[str]:
    result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(manifest)
    return [issue.message for issue in result.errors]


def _simple(type_params: str, other_fields: str = "") -> str:
    return f"metric:\n  name: net\n  type: simple\n  type_params: {{{type_params}}}\n  {other_fields}\n"


_OWN_SUM = "metric_aggregation_params: {semantic_model: orders, agg: sum}"


@pytest.mark.parametrize(
    "type_params, differences",
    (
        ("measure: rev, expr: net", "`expr`"),
        ("measure: weight, expr: amount", "`expr`"),
        ("measure: row_count, expr: order_id", "`expr`"),
        ("measure: gifts, expr: is_new", "`expr`"),
        ("measure: gift_share, expr: is_gift", "`expr`"),
        (f"measure: rev, {_OWN_SUM}, expr: net", "`expr`"),
        ("measure: rev, metric_aggregation_params: {semantic_model: orders, agg: max}", "`agg`"),
        ("measure: rev, metric_aggregation_params: {semantic_model: refunds, agg: sum}", "`semantic_model`"),
        (
            "measure: rev, metric_aggregation_params: {semantic_model: orders, agg: sum, agg_time_dimension: paid_at}",
            "`agg_time_dimension`",
        ),
        (f"measure: last_stock, {_OWN_SUM}", "`non_additive_dimension`"),
        (f"measure: spread, {_OWN_SUM}", "`agg`"),
        (
            "measure: typical, metric_aggregation_params: "
            "{semantic_model: orders, agg: percentile, agg_params: {percentile: 0.9}}",
            "`percentile`",
        ),
        (
            "measure: typical, metric_aggregation_params: "
            "{semantic_model: orders, agg: percentile, agg_params: {percentile: 0.5, use_discrete_percentile: true}}",
            "`use_discrete_percentile`",
        ),
        # Without the measure, the metric would count all orders.
        ("measure: gift_count, metric_aggregation_params: {semantic_model: orders, agg: count}, expr: 1", "`where`"),
        ("measure: last_price, expr: amount", "`expr`"),
        (
            "measure: last_price, metric_aggregation_params: "
            "{semantic_model: orders, agg: min_by, agg_params: {order_by: paid_at}}",
            "`agg`",
        ),
        (
            "measure: last_price, metric_aggregation_params: "
            "{semantic_model: orders, agg: max_by, agg_params: {order_by: shipped_at}}",
            "`order_by`",
        ),
        ("measure: {name: rev, fill_nulls_with: 0, filter: amount > 1}, expr: net, join_to_timespine: true", "`expr`"),
    ),
)
def test_measure_and_other_definition(type_params: str, differences: str) -> None:
    """Both suggestions in the error are valid YAML for the metric, and they're definitions for different numbers."""
    metric_yaml = _simple(type_params)
    (error,) = _find_errors(_build(metric_yaml).semantic_manifest)
    assert error.startswith(f"Metric `net` has two definitions, which differ in {differences}")
    # Loading YAML files gives the same error, and it doesn't use one of the two.
    (issue,) = _build(metric_yaml, is_transformed=True).issues.errors
    assert issue.message.endswith(error)
    assert "shop.yml" in issue.message

    suggestions = error.split("\n\n")[1::2]
    assert len(suggestions) == 2
    sources = []
    for suggestion in suggestions:
        fields = "".join(f"  {line}\n" for line in suggestion.strip().splitlines())
        result = _build(f"metric:\n  name: net\n  type: simple\n{fields}", is_transformed=True)
        assert _find_errors(result.semantic_manifest) == [], suggestion
        (metric,) = (metric for metric in result.semantic_manifest.metrics if metric.name == "net")
        sources.append((metric.type_params.metric_aggregation_params, metric.type_params.expr))
        if "fill_nulls_with" in type_params:
            assert (metric.type_params.fill_nulls_with, metric.type_params.join_to_timespine) == (0, True)
            assert metric.filter is not None
            assert [item.where_sql_template for item in metric.filter.where_filters] == ["amount > 1"]
    assert sources[0] != sources[1]


def test_measure_with_where_and_other_expr() -> None:
    """A metric can't have a `where` itself, so the error doesn't suggest a definition that would use other rows."""
    (error,) = _find_errors(_build(_simple("measure: gift_value, expr: price")).semantic_manifest)
    assert error.startswith("Metric `net` has two definitions, which differ in `expr`.")
    assert "metric_aggregation_params" not in error
    assert error.endswith(
        "Or add another measure to semantic model `orders` and use that one, as only a measure can have a `where`."
    )


@pytest.mark.parametrize(
    "type_params",
    (
        "measure: rev",
        "measure: rev, expr: amount",
        # dbt writes the name of the measure.
        "measure: rev, expr: rev",
        "measure: row_count, expr: 1",
        "measure: order_count, expr: order_id",
        f"measure: rev, {_OWN_SUM}",
        "measure: rev, metric_aggregation_params: {semantic_model: orders, agg: sum, agg_time_dimension: ordered_at}",
        "measure: order_count, metric_aggregation_params: {semantic_model: orders, agg: count}, expr: order_id",
        "measure: order_count, metric_aggregation_params: {semantic_model: orders, agg: count}",
        "measure: spread, metric_aggregation_params: {semantic_model: orders, agg: stddev}, expr: amount",
        "measure: typical, metric_aggregation_params: {semantic_model: orders, agg: median}",
        "measure: gift_count",
        "measure: gift_value, expr: amount",
        "measure: last_price",
        "measure: last_price, metric_aggregation_params: "
        "{semantic_model: orders, agg: max_by, agg_params: {order_by: paid_at}}",
        "measure: {name: rev, fill_nulls_with: 0}, fill_nulls_with: 0",
        "measure: rev, fill_nulls_with: 0, join_to_timespine: true",
    ),
)
def test_measure_and_same_definition(type_params: str) -> None:
    """Loading a manifest copies the measure to the metric, so a manifest that was written has both."""
    manifest = _build(_simple(type_params)).semantic_manifest
    assert _find_errors(manifest) == []
    # Transforming it twice is what happens to a manifest that was written and loaded.
    transformed_manifest = PydanticSemanticManifestTransformer.transform(manifest)
    assert _find_errors(transformed_manifest) == []
    written_manifest = PydanticSemanticManifest.parse_raw(transformed_manifest.json())
    assert PydanticSemanticManifestTransformer.transform(written_manifest) == transformed_manifest


@pytest.mark.parametrize(
    "type_params, error",
    (
        # Loading YAML files converts these to a sum and a percentile.
        (
            "metric_aggregation_params: {semantic_model: orders, agg: count}, expr: DISTINCT order_id",
            "uses a 'count' aggregation with a DISTINCT expr",
        ),
        (
            "measure: typical, metric_aggregation_params: "
            "{semantic_model: orders, agg: median, agg_params: {percentile: 0.9}}",
            "has two definitions, which differ in `percentile`",
        ),
        (
            "measure: high, metric_aggregation_params: "
            "{semantic_model: orders, agg: median, agg_params: {percentile: 0.9}}",
            "uses a MEDIAN aggregation, while percentile is set to '0.9'",
        ),
    ),
)
def test_aggregation_before_transformations(type_params: str, error: str) -> None:  # noqa: D103
    (issue,) = (x for x in _build(_simple(type_params), is_transformed=True).issues.errors if error in x.message)
    assert "shop.yml" in issue.message


@pytest.mark.parametrize("own_aggregation", ("", f", {_OWN_SUM}"))
@pytest.mark.parametrize("measure, expr", (("gifts", "is_gift"), ("known_customers", "customer_id")))
def test_converted_measure(measure: str, expr: str, own_aggregation: str) -> None:
    """Versions 0.9.0 and 0.10.0 of dbt's library convert the measure to a sum, and don't change the `expr` of the metric."""
    manifest = _build(_simple(f"measure: {measure}, expr: {expr}{own_aggregation}")).semantic_manifest
    for input_measures in ([], [PydanticMetricInputMeasure(name="rev")]):
        manifest.metrics[-1].type_params.input_measures = input_measures
        (error,) = _find_errors(manifest)
        assert "has two definitions, which differ in `expr`" in error

    manifest.metrics[-1].type_params.input_measures = [PydanticMetricInputMeasure(name=measure)]
    assert _find_errors(manifest) == []
    type_params = PydanticSemanticManifestTransformer.transform(manifest).metrics[-1].type_params
    assert type_params.expr is not None and type_params.expr.startswith(f"CASE WHEN {expr} ")


@pytest.mark.parametrize("names", (("unknown", "rev"), ("rev", "unknown")))
def test_measure_in_json(names: Sequence[str]) -> None:
    """A manifest in JSON also has `input_measures`, which can have another name than the metric's own measure."""
    measure_name, input_measure_name = names
    manifest = _build(_simple(f"measure: {measure_name}, {_OWN_SUM}, expr: amount")).semantic_manifest
    manifest.metrics[-1].type_params.input_measures = [PydanticMetricInputMeasure(name=input_measure_name)]
    (error,) = _find_errors(manifest)
    assert error.startswith("Measure unknown referenced in metric net is not defined")


@pytest.mark.parametrize(
    "type_params, error",
    (
        (
            f"measure: {{name: rev, filter: amount > 1}}, {_OWN_SUM}",
            "has its own `metric_aggregation_params`, so it doesn't use the `filter` of its measure `rev`.",
        ),
        (
            f"measure: {{name: rev, fill_nulls_with: 0}}, {_OWN_SUM}",
            "has its own `metric_aggregation_params`, so it doesn't use the `fill_nulls_with` of its measure `rev`.",
        ),
        (
            f"measure: {{name: rev, join_to_timespine: true}}, {_OWN_SUM}",
            "has its own `metric_aggregation_params`, so it doesn't use the `join_to_timespine` of its measure `rev`.",
        ),
        (
            "measure: {name: rev, fill_nulls_with: 0}, fill_nulls_with: 1",
            "has `fill_nulls_with: 1`, and its measure `rev` has `fill_nulls_with: 0`. Keep one of them.",
        ),
    ),
)
def test_settings_of_measure(type_params: str, error: str) -> None:  # noqa: D103
    (actual_error,) = _find_errors(_build(_simple(type_params)).semantic_manifest)
    assert actual_error.startswith(f"Metric `net` {error}")


def _cumulative(metric_input: str, measure: str = "rev") -> str:
    return (
        "metric:\n  name: running\n  type: cumulative\n"
        f"  type_params: {{measure: {measure}, cumulative_type_params: {{window: 7 days, metric: {metric_input}}}}}\n"
    )


def _conversion(inputs: str) -> str:
    return (
        "metric:\n  name: buyers\n  type: conversion\n"
        f"  type_params: {{conversion_type_params: {{entity: customer, {inputs}}}}}\n"
    )


@pytest.mark.parametrize(
    "metric_yaml, error",
    (
        # The same number, so it makes no difference which one is used.
        (_cumulative("{name: revenue}"), None),
        (_cumulative("{name: revenue, filter: amount > 1}", "{name: rev, filter: amount > 1}"), None),
        (
            _cumulative("{name: orders_made}"),
            "Metric `running` has two different inputs: `measure`, which is `rev`, and `cumulative_type_params.metric`, which "
            "is `orders_made`. Remove one of them.",
        ),
        # Without an `expr`, it's the column with the name of the metric or measure.
        (
            f"{_cumulative('{name: net}', 'weight')}---\n{_simple(_OWN_SUM)}",
            "Metric `running` has two different inputs:",
        ),
        (f"{_cumulative('{name: net}', 'net_measure')}---\n{_simple(_OWN_SUM)}", None),
        (_cumulative("{name: revenue, filter: amount > 1}"), "Metric `running` has two different inputs: `measure`"),
        (
            _cumulative("{name: revenue}", "{name: rev, fill_nulls_with: 0}"),
            "Metric `running` has two different inputs:",
        ),
        (
            _conversion("base_measure: order_count, base_metric: {name: orders_made}, conversion_measure: row_count"),
            None,
        ),
        (
            _conversion("base_measure: row_count, base_metric: {name: orders_made}, conversion_measure: row_count"),
            "Metric `buyers` has two different inputs: `base_measure`, which is `row_count`, and `base_metric`, which is ",
        ),
        (
            _conversion(
                "base_measure: row_count, conversion_measure: row_count, conversion_metric: {name: orders_made}"
            ),
            "Metric `buyers` has two different inputs: `conversion_measure`, which is `row_count`, and `conversion_metric`",
        ),
    ),
)
def test_measure_and_metric_as_input(metric_yaml: str, error: str | None) -> None:  # noqa: D103
    errors = _find_errors(_build(metric_yaml).semantic_manifest)
    if error is None:
        assert errors == []
        assert _find_errors(_build(metric_yaml, is_transformed=True).semantic_manifest) == []
    else:
        (actual_error,) = errors
        assert actual_error.startswith(error)


@pytest.mark.parametrize(
    "type_params, other_fields, is_valid",
    (
        (f"{_OWN_SUM}, expr: amount", "", True),
        ("measure: rev", "", True),
        (f"{_OWN_SUM}, expr: net", "", False),
        ("measure: weight", "", False),
        # Without a measure, these are columns.
        (f"{_OWN_SUM}, expr: rev", "", False),
        (_OWN_SUM, "", False),
        ("measure: rev", "filter: amount > 1", False),
        ("measure: rev, fill_nulls_with: 0", "", False),
    ),
)
def test_measure_with_create_metric(type_params: str, other_fields: str, is_valid: bool) -> None:
    """`create_metric` was ignored if there was a metric with the name."""
    metric_yaml = _simple(type_params, other_fields).replace("name: net", "name: rev")
    manifest = _build(metric_yaml).semantic_manifest
    assert _find_errors(manifest) == []
    (measure,) = (
        measure
        for semantic_model in manifest.semantic_models
        for measure in semantic_model.measures
        if measure.name == "rev"
    )
    measure.create_metric = True
    assert _find_errors(manifest) == (
        []
        if is_valid
        else [
            "Metric `rev` has two definitions, as the measure `rev` in semantic model `orders` has `create_metric: true`. "
            "Remove that, or rename the metric."
        ]
    )


_DERIVED = "metric: {{name: {name}, type: derived, type_params: {{expr: {input} + 1, metrics: [{{name: {input}}}]}}}}\n"


def test_cycle() -> None:
    """This was a `RecursionError`."""
    metric_yaml = "---\n".join(
        (
            _DERIVED.format(name="alpha", input="beta"),
            _DERIVED.format(name="beta", input="gamma"),
            "metric: {name: gamma, type: ratio, type_params: {numerator: {name: revenue}, denominator: {name: alpha}}}\n",
            # Not a part of the circle.
            _DERIVED.format(name="other", input="alpha"),
        )
    )
    (error,) = (
        error for error in _find_errors(_build(metric_yaml).semantic_manifest) if "is calculated from itself" in error
    )
    for start in ("alpha", "beta", "gamma"):
        names = {"alpha": "beta", "beta": "gamma", "gamma": "alpha"}
        circle = f"`{start}` uses `{names[start]}`, which uses `{names[names[start]]}`, which uses `{start}`"
        if error == f"Metric `{start}` is calculated from itself: {circle}. Remove one of these links.":
            break
    else:
        pytest.fail(error)
    (issue,) = _build(metric_yaml, is_transformed=True).issues.errors
    assert error in issue.message


def test_cycle_in_filter() -> None:
    """Every query for such a metric was a `RecursionError`."""
    own_filter = "filter: \"{{ Metric('%s', ['customer']) }} > 1\""
    (error,) = _find_errors(_build(_simple("measure: rev", own_filter % "net")).semantic_manifest)
    assert error == ("Metric `net` is calculated from itself: `net` uses `net`. Remove one of these links.")
    assert _find_errors(_build(_simple("measure: rev", own_filter % "revenue")).semantic_manifest) == []


def test_input_that_is_used_twice() -> None:
    """Two ways to the same metric aren't a circle."""
    metric_yaml = "---\n".join(
        (
            _DERIVED.format(name="alpha", input="revenue"),
            "metric: {name: beta, type: ratio, type_params: {numerator: {name: revenue}, denominator: {name: alpha}}}\n",
        )
    )
    assert _find_errors(_build(metric_yaml).semantic_manifest) == []
