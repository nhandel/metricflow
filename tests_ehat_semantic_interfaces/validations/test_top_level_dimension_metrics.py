"""Tests which metrics a top-level dimension can use, and the errors for the others."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import pytest

from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.parsing.dir_to_model import parse_yaml_files_to_validation_ready_semantic_manifest
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from ehat_semantic_interfaces.validations.semantic_manifest_validator import SemanticManifestValidator
from ehat_semantic_interfaces.validations.top_level_dimensions import TopLevelDimensionRule
from ehat_semantic_interfaces.validations.validator_helpers import ValidationIssueLevel
from tests_ehat_semantic_interfaces.example_project_configuration import (
    EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE,
)

logger = logging.getLogger(__name__)

_CUSTOMER_GROUP = """---
dimension:
  name: customer_group
  entity: customer
  type: categorical
  dimensions: [region]
  metrics: [revenue]
  expr: "CASE WHEN revenue > 1000 AND region = 'eu' THEN 'big eu' ELSE 'other' END"
"""
_MODELS = """
semantic_model:
  name: orders
  node_relation: {schema_name: shop, alias: orders}
  defaults: {agg_time_dimension: ordered_at}
  entities:
    - {name: order, type: primary, expr: order_id}
    - {name: customer, type: foreign, expr: customer_id}
    - {name: customer, role: seller, type: foreign, expr: seller_id}
  dimensions:
    - {name: ordered_at, type: time, type_params: {time_granularity: day}}
    - {name: status, type: categorical}
---
semantic_model:
  name: customers
  node_relation: {schema_name: shop, alias: customers}
  entities:
    - {name: customer, type: primary, expr: customer_id}
  dimensions:
    - {name: region, type: categorical}
---
semantic_model:
  name: accounts
  node_relation: {schema_name: shop, alias: accounts}
  entities:
    - {name: account, type: primary, expr: account_id}
    - {name: customer, type: foreign, expr: customer_id}
---
semantic_model:
  name: payments
  node_relation: {schema_name: shop, alias: payments}
  defaults: {agg_time_dimension: paid_at}
  no_default_path_to: [customer]
  entities:
    - {name: payment, type: primary, expr: payment_id}
    - {name: order, type: foreign, expr: order_id}
    - {name: account, type: foreign, expr: account_id}
  dimensions:
    - {name: paid_at, type: time, type_params: {time_granularity: day}}
---
semantic_model:
  name: gifts
  node_relation: {schema_name: shop, alias: gifts}
  defaults: {agg_time_dimension: given_at}
  entities:
    - {name: gift, type: primary, expr: gift_id}
    - {name: customer, role: receiver, type: foreign, expr: receiver_id}
  dimensions:
    - {name: given_at, type: time, type_params: {time_granularity: day}}
---
semantic_model:
  name: weather
  node_relation: {schema_name: shop, alias: weather}
  defaults: {agg_time_dimension: measured_at}
  entities:
    - {name: station, type: primary, expr: station_id}
  dimensions:
    - {name: measured_at, type: time, type_params: {time_granularity: day}}
"""


def _simple_metric(name: str, model_name: str, more_yaml: str = "") -> str:
    return f"""---
metric:
  name: {name}
  type: simple
  type_params:
    expr: amount
    metric_aggregation_params: {{semantic_model: {model_name}, agg: sum}}
{more_yaml}"""


_METRICS = (
    _simple_metric("revenue", "orders")
    + _simple_metric("paid", "payments")
    + _simple_metric("paid_by_account", "payments", "  default_paths: {customer: account}\n")
    + _simple_metric("gifts_received", "gifts")
    + _simple_metric("rain", "weather")
    + _simple_metric("user", "orders")
    + """---
metric:
  name: revenue_to_date
  type: cumulative
  type_params: {cumulative_type_params: {metric: {name: revenue}}}
---
metric:
  name: orders_after_orders
  type: conversion
  type_params:
    conversion_type_params:
      {base_metric: {name: revenue}, conversion_metric: {name: gifts_received}, entity: receiver, calculation: conversions}
---
metric:
  name: revenue_last_week
  type: derived
  type_params: {expr: before, metrics: [{name: revenue, offset_window: 7 days, alias: before}]}
---
metric:
  name: revenue_at_start_of_month
  type: derived
  type_params: {expr: start, metrics: [{name: revenue, offset_to_grain: month, alias: start}]}
---
metric:
  name: growth
  type: ratio
  type_params: {numerator: {name: revenue}, denominator: {name: revenue_last_week}}
---
metric:
  name: double_growth
  type: derived
  type_params: {expr: 2 * growth, metrics: [{name: growth}]}
---
metric:
  name: net_revenue
  type: derived
  type_params: {expr: revenue - paid, metrics: [{name: revenue}, {name: paid}]}
"""
)


def _build(yaml: str, apply_transformations: bool = False) -> PydanticSemanticManifest:
    return parse_yaml_files_to_validation_ready_semantic_manifest(
        [EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE, YamlConfigFile(filepath="shop.yaml", contents=yaml)],
        apply_transformations=apply_transformations,
    ).semantic_manifest


def _find_messages(manifest: PydanticSemanticManifest, level: ValidationIssueLevel) -> Sequence[str]:
    """Return the messages of the rule, which also have to be in the full validation."""
    messages = [issue.message for issue in TopLevelDimensionRule.validate_manifest(manifest) if issue.level is level]
    result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(manifest)
    assert set(messages) <= {issue.message for issue in result.all_issues if issue.level is level}
    return messages


def _define(metric_names: str, dimension_names: str = "") -> str:
    """Return `customer_group` with other inputs, which the `expr` all uses."""
    input_names = [name.strip() for name in f"{dimension_names},{metric_names}".split(",") if name.strip()]
    return f"""---
dimension:
  name: customer_group
  entity: customer
  type: categorical
  dimensions: [{dimension_names}]
  metrics: [{metric_names}]
  expr: CONCAT({", ".join(dict.fromkeys(input_names))})
"""


def test_definition() -> None:
    """The metrics are still there after a round trip through JSON, and one list is enough."""
    manifest = _build(_MODELS + _METRICS + _CUSTOMER_GROUP)
    assert _find_messages(manifest, ValidationIssueLevel.ERROR) == []
    (dimension,) = PydanticSemanticManifest.parse_raw(manifest.json()).dimensions
    assert (dimension.dimensions, dimension.metrics) == (["region"], ["revenue"])

    yaml = _MODELS + _simple_metric("revenue", "orders") + _CUSTOMER_GROUP.replace("[revenue]", "[Revenue]")
    (dimension,) = _build(yaml, apply_transformations=True).dimensions
    assert dimension.metrics == ["revenue"]

    (dimension,) = _build(_MODELS + _METRICS + _CUSTOMER_GROUP.replace("  dimensions: [region]\n", "")).dimensions
    assert (dimension.dimensions, dimension.metrics) == ([], ["revenue"])
    (dimension,) = _build(_MODELS + _METRICS + _CUSTOMER_GROUP.replace("  metrics: [revenue]\n", "")).dimensions
    assert (dimension.dimensions, dimension.metrics) == (["region"], [])


@pytest.mark.parametrize(
    "dimension_yaml",
    (
        _define("revenue"),
        # The metric has its own path to the customer.
        _define("paid_by_account, revenue"),
        # The metric is from the table that has a row for each of them.
        _define("revenue").replace("entity: customer", "entity: order"),
    ),
)
def test_valid(dimension_yaml: str) -> None:  # noqa: D103
    assert _find_messages(_build(_MODELS + _METRICS + dimension_yaml), ValidationIssueLevel.ERROR) == []


_GROUP = "`customer__customer_group`"


@pytest.mark.parametrize(
    "dimension_yaml, expected_problems",
    (
        # The lists.
        (
            _CUSTOMER_GROUP.replace("  dimensions: [region]\n  metrics: [revenue]\n", ""),
            ["List the dimensions that its `expr` uses in `dimensions`, and the metrics in `metrics`."],
        ),
        (_define("revenue, revenue"), ["`revenue` is more than once in `metrics`."]),
        (_define("sales"), ["There is no metric `sales`."]),
        (_define("region"), ["There is no metric `region`. It's a dimension, so list it in `dimensions`."]),
        (_define("", "revenue"), ["`revenue` is a metric and not a dimension of `customer`. List it in `metrics`."]),
        (
            _define("revenue", "region, revenue"),
            [
                "`revenue` is in `dimensions` and in `metrics`, so the `expr` can't say which one it means. Remove one of "
                "them, or use a different name for the dimension or the metric.",
                "`revenue` is a metric and not a dimension of `customer`. List it in `metrics`.",
            ],
        ),
        (
            _define("user"),
            ["`user` can't be an input, as not all warehouses read it as a column. Use a different name for it."],
        ),
        (
            _define("revenue").replace("CONCAT(revenue)", "revenue - paid"),
            [
                "`paid` isn't one of its `dimensions` or `metrics`: `revenue`. If it's a dimension of the entity or a metric, "
                "add it there. The `expr` is: revenue - paid"
            ],
        ),
        # Metrics that need a date.
        (
            _define("revenue_to_date"),
            [
                "`revenue_to_date` can't be an input, as it is a cumulative metric, which needs a date. "
                f"{_GROUP} has one value for each `customer`, so use metrics without a date."
            ],
        ),
        (
            _define("revenue_last_week"),
            [
                "`revenue_last_week` can't be an input, as it uses `revenue` with an `offset_window`, which "
                f"needs a date. {_GROUP} has one value for each `customer`, so use metrics without a date."
            ],
        ),
        (
            _define("revenue_at_start_of_month"),
            [
                "`revenue_at_start_of_month` can't be an input, as it uses `revenue` with an "
                f"`offset_to_grain`, which needs a date. {_GROUP} has one value for each `customer`, so use metrics without a "
                "date."
            ],
        ),
        (
            _define("double_growth"),
            [
                "`double_growth` can't be an input, as `revenue_last_week` uses `revenue` with an `offset_window`, which needs "
                "a date. `double_growth` uses `growth`, which uses `revenue_last_week`. "
                f"{_GROUP} has one value for each `customer`, so use metrics without a date."
            ],
        ),
        # Paths to the customer.
        (
            _define("rain"),
            [
                "There is no path from `rain` to `customer`. Its semantic model `weather` has no such entity, and there is "
                "none after 2 joins."
            ],
        ),
        (
            _define("paid"),
            [
                "`paid` has no default path to `customer`. Possible paths start with `account`, `order`. Choose one with "
                "`default_path_to` in the semantic model `payments`, or with `default_paths` in the metric."
            ],
        ),
        (
            _define("net_revenue"),
            [
                "`paid`, which `net_revenue` uses, has no default path to `customer`. Possible paths start with `account`, "
                "`order`. Choose one with `default_path_to` in the semantic model `payments`, or with `default_paths` in the "
                "metric."
            ],
        ),
        (
            _define("gifts_received"),
            [
                "`gifts_received` has no default path to `customer`. Possible paths start with `receiver`. Choose one with "
                "`default_path_to` in the semantic model `gifts`, or with `default_paths` in the metric."
            ],
        ),
    ),
)
def test_problem(dimension_yaml: str, expected_problems: Sequence[str]) -> None:
    """The errors say which metric it is, and what to do."""
    messages = _find_messages(_build(_MODELS + _METRICS + dimension_yaml), ValidationIssueLevel.ERROR)
    assert messages == [f"The dimension `customer_group` isn't valid. {problem}" for problem in expected_problems]


def test_conversion_metric() -> None:
    """It can't be an input either. It also has no path to the customer here."""
    messages = _find_messages(_build(_MODELS + _METRICS + _define("orders_after_orders")), ValidationIssueLevel.ERROR)
    assert any("as it is a conversion metric, which needs a date." in text for text in messages)


def test_unused_metric() -> None:
    """It's a warning, as for an input that is a dimension."""
    manifest = _build(_MODELS + _METRICS + _define("revenue, paid_by_account").replace(", paid_by_account)", ")"))
    assert _find_messages(manifest, ValidationIssueLevel.ERROR) == []
    assert _find_messages(manifest, ValidationIssueLevel.WARNING) == [
        "The `expr` of dimension `customer_group` doesn't use `paid_by_account`. Remove it from `metrics`."
    ]


_FILTERED_INPUT = """---
metric:
  name: big_share
  type: ratio
  type_params: {{numerator: {{name: revenue, filter: "{filter_sql}"}}, denominator: {{name: revenue, alias: total}}}}
"""
_ORDER_GROUP = """---
dimension:
  name: order_group
  entity: order
  type: categorical
  metrics: [{metric_name}]
  expr: {metric_name}
"""


def _metric_with_filter(name: str, filter_sql: str) -> str:
    return _simple_metric(name, "orders", f'  filter: "{filter_sql}"\n')


@pytest.mark.parametrize(
    "yaml, expected_links",
    (
        (
            _define("big_revenue")
            + _metric_with_filter("big_revenue", "{{ Dimension('customer__customer_group') }} = 'big'"),
            [_GROUP, "`big_revenue`", _GROUP],
        ),
        # With a role, with a longer path, and with the path as a separate argument.
        (
            _define("big_revenue")
            + _metric_with_filter("big_revenue", "{{ Dimension('seller__customer_group') }} = 'big'"),
            [_GROUP, "`big_revenue`", _GROUP],
        ),
        (
            _define("big_revenue")
            + _metric_with_filter("big_revenue", "{{ Dimension('order__seller__customer_group') }} = 'big'"),
            [_GROUP, "`big_revenue`", _GROUP],
        ),
        (
            _define("big_revenue")
            + _metric_with_filter(
                "big_revenue", "{{ Dimension('customer__customer_group', entity_path=['order']) }} = 'big'"
            ),
            [_GROUP, "`big_revenue`", _GROUP],
        ),
        # The filter is for an input of a metric.
        (
            _define("big_share")
            + _FILTERED_INPUT.format(filter_sql="{{ Dimension('customer__customer_group') }} = 'big'"),
            [_GROUP, "`big_share`", _GROUP],
        ),
        # Through the metric in a filter.
        (
            _define("some_revenue")
            + _metric_with_filter("some_revenue", "{{ Metric('big_revenue', ['customer']) }} > 1")
            + _metric_with_filter("big_revenue", "{{ Dimension('customer__customer_group') }} = 'big'"),
            [_GROUP, "`some_revenue`", "`big_revenue`", _GROUP],
        ),
        # Through another dimension.
        (
            _define("grouped_revenue")
            + _metric_with_filter("grouped_revenue", "{{ Dimension('order__order_group') }} > 1")
            + _ORDER_GROUP.format(metric_name="big_revenue")
            + _metric_with_filter("big_revenue", "{{ Dimension('customer__customer_group') }} = 'big'"),
            [_GROUP, "`grouped_revenue`", "`order__order_group`", "`big_revenue`", _GROUP],
        ),
        # The metric has the cycle, and not the dimension.
        (
            _define("own_revenue")
            + _metric_with_filter("own_revenue", "{{ Metric('own_revenue', ['customer']) }} > 1"),
            ["`own_revenue`", "`own_revenue`"],
        ),
    ),
)
def test_cycle(yaml: str, expected_links: Sequence[str]) -> None:
    """The error has every definition of the cycle."""
    messages = _find_messages(_build(_MODELS + _METRICS + yaml), ValidationIssueLevel.ERROR)
    assert (
        "The dimension `customer_group` isn't valid. Its value depends on itself: "
        f"{expected_links[0]} uses {', which uses '.join(expected_links[1:])}. Remove one of these links."
    ) in messages


@pytest.mark.parametrize(
    "yaml, metric_name, expected_links",
    (
        (
            _metric_with_filter("some_revenue", "{{ Metric('revenue_to_date', ['customer']) }} > 1"),
            "some_revenue",
            "`some_revenue` uses `revenue_to_date`",
        ),
        (
            _metric_with_filter("grouped_revenue", "{{ Dimension('order__order_group') }} > 1")
            + _ORDER_GROUP.format(metric_name="revenue_to_date"),
            "grouped_revenue",
            "`grouped_revenue` uses `order__order_group`, which uses `revenue_to_date`",
        ),
        (
            _FILTERED_INPUT.format(filter_sql="{{ Metric('growth', ['customer']) }} > 1"),
            "big_share",
            "`big_share` uses `growth`, which uses `revenue_last_week`",
        ),
    ),
)
def test_date_in_filter(yaml: str, metric_name: str, expected_links: str) -> None:
    """A metric in the filter of a definition can't need a date either."""
    messages = _find_messages(_build(_MODELS + _METRICS + _define(metric_name) + yaml), ValidationIssueLevel.ERROR)
    assert any(
        f"`{metric_name}` can't be an input, as " in text and f"which needs a date. {expected_links}. {_GROUP}" in text
        for text in messages
    ), messages


def test_metric_in_filter_without_cycle() -> None:
    """Two metrics can use the same one, and filters with other metrics and dimensions are fine."""
    yaml = (
        _define("some_revenue, other_revenue")
        + _metric_with_filter("some_revenue", "{{ Metric('revenue', ['customer']) }} > 1")
        + _metric_with_filter("other_revenue", "{{ Dimension('order__order_group') }} > 1")
        + _ORDER_GROUP.format(metric_name="revenue")
    )
    assert _find_messages(_build(_MODELS + _METRICS + yaml), ValidationIssueLevel.ERROR) == []
