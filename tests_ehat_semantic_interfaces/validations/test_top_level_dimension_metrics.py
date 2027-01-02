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
            _simple_metric("customer", "orders") + _define("customer"),
            ["The metric `customer` has the name of the entity. Use a different name for the metric."],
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
            ["There is no path from `rain` to `customer` in 3 joins. Its semantic model is `weather`."],
        ),
        (
            _define("net_revenue"),
            [
                "`paid`, which `net_revenue` uses, has no default path to `customer`. These entities lead to it. In semantic "
                "model `payments`: `account`, `order`, with `no_default_path_to` in `payments`. It needs one default path with "
                "at most 3 joins. Set it with `default_path_to` in a semantic model, or with `default_paths` in the metric."
            ],
        ),
    ),
)
def test_problem(dimension_yaml: str, expected_problems: Sequence[str]) -> None:
    """The errors say which metric it is, and what to do."""
    messages = _find_messages(_build(_MODELS + _METRICS + dimension_yaml), ValidationIssueLevel.ERROR)
    assert messages == [f"The dimension `customer_group` isn't valid. {problem}" for problem in expected_problems]


# A sale only has the customer in two roles. `refunds`, `exchanges` and `disputes` need a sale or a payment first.
_MODELS_WITH_PATHS = """---
semantic_model:
  name: sales
  node_relation: {schema_name: shop, alias: sales}
  entities:
    - {name: sale, type: primary, expr: sale_id}
    - {name: customer, role: buyer, type: foreign, expr: buyer_id}
    - {name: customer, role: agent, type: foreign, expr: agent_id}
---
semantic_model:
  name: refunds
  node_relation: {schema_name: shop, alias: refunds}
  defaults: {agg_time_dimension: refunded_at}
  entities:
    - {name: refund, type: primary, expr: refund_id}
    - {name: sale, type: foreign, expr: sale_id}
  dimensions:
    - {name: refunded_at, type: time, type_params: {time_granularity: day}}
---
semantic_model:
  name: exchanges
  node_relation: {schema_name: shop, alias: exchanges}
  defaults: {agg_time_dimension: exchanged_at}
  entities:
    - {name: exchange, type: primary, expr: exchange_id}
    - {name: sale, type: foreign, expr: sale_id, default_path_to: [buyer, agent, customer]}
    - {name: sale, role: new_sale, type: foreign, expr: new_sale_id}
  dimensions:
    - {name: exchanged_at, type: time, type_params: {time_granularity: day}}
---
semantic_model:
  name: disputes
  node_relation: {schema_name: shop, alias: disputes}
  defaults: {agg_time_dimension: opened_at}
  entities:
    - {name: dispute, type: primary, expr: dispute_id}
    - {name: payment, type: foreign, expr: payment_id}
  dimensions:
    - {name: opened_at, type: time, type_params: {time_granularity: day}}
"""
_BUYER = "{name: customer, role: buyer, type: foreign, expr: buyer_id}"
_AGENT = "{name: customer, role: agent, type: foreign, expr: agent_id}"
_DEFAULT_BUYER = _BUYER.replace("}", ", default_path_to: [customer]}")
_DEFAULT_AGENT = _AGENT.replace("}", ", default_path_to: [customer]}")
# The second table with a row for each sale has the agent.
_MODELS_THAT_DISAGREE = (
    _MODELS_WITH_PATHS.replace(f"    - {_AGENT}\n", "").replace(_BUYER, _DEFAULT_BUYER)
    + f"""---
semantic_model:
  name: sale_details
  node_relation: {{schema_name: shop, alias: sale_details}}
  primary_entity: sale_detail
  entities:
    - {{name: sale, type: unique, expr: sale_id}}
    - {_DEFAULT_AGENT}
"""
)
# A sale has the customer after the bill, or after the cart, the basket and the box.
_MODELS_WITH_LONG_DEFAULT = (
    _MODELS_WITH_PATHS.replace(_BUYER, "{name: cart, type: foreign, expr: cart_id, default_path_to: [customer]}")
    .replace(_AGENT, "{name: bill, type: foreign, expr: bill_id}")
    .replace("[buyer, agent, customer]", "[cart, bill, basket, box, customer]")
) + "".join(
    f"""---
semantic_model:
  name: {name}s
  node_relation: {{schema_name: shop, alias: {name}s}}
  entities:
    - {{name: {name}, type: primary, expr: {name}_id}}
    - {{name: {next_name}, type: foreign, expr: {next_name}_id}}
"""
    for name, next_name in (("cart", "basket"), ("basket", "box"), ("box", "customer"), ("bill", "customer"))
)


_BILL_AS_DEFAULT = (
    ("expr: cart_id, default_path_to: [customer]}", "expr: cart_id}"),
    ("expr: bill_id}\n---", "expr: bill_id, default_path_to: [customer]}\n---"),
)
# Both ways from a cart to the customer need a fourth join. The one through the bill has two.
_MODELS_WITH_LONG_CHOICE = (
    _MODELS_WITH_LONG_DEFAULT.replace(
        "    - {name: basket, type: foreign, expr: basket_id}\n",
        "    - {name: basket, type: foreign, expr: basket_id, default_path_to: [customer]}\n"
        "    - {name: parcel, type: foreign, expr: parcel_id}\n",
    ).replace("[cart, bill, basket, box, customer]", "[cart, bill, basket, parcel, box, crate, customer]")
    + """---
semantic_model:
  name: parcels
  node_relation: {schema_name: shop, alias: parcels}
  entities:
    - {name: parcel, type: primary, expr: parcel_id}
    - {name: crate, type: foreign, expr: crate_id}
---
semantic_model:
  name: crates
  node_relation: {schema_name: shop, alias: crates}
  entities:
    - {name: crate, type: primary, expr: crate_id}
    - {name: customer, type: foreign, expr: customer_id}
"""
)
# A sale has the customer after the account. In another table, it also has an address, which needs one join too many. So
# `no_default_path_to` isn't useful, but it still applies.
_MODELS_WITH_SECOND_TABLE = """---
semantic_model:
  name: sales
  node_relation: {schema_name: shop, alias: sales}
  defaults: {agg_time_dimension: sold_at}
  no_default_path_to: [customer]
  entities:
    - {name: sale, type: primary, expr: sale_id}
    - {name: account, type: foreign, expr: account_id}
  dimensions:
    - {name: sold_at, type: time, type_params: {time_granularity: day}}
---
semantic_model:
  name: assignments
  node_relation: {schema_name: shop, alias: assignments}
  entities:
    - {name: sale, type: primary, expr: sale_id}
    - {name: address, type: foreign, expr: address_id}
---
semantic_model:
  name: addresses
  node_relation: {schema_name: shop, alias: addresses}
  entities:
    - {name: address, type: primary, expr: address_id}
    - {name: area, type: foreign, expr: area_id}
---
semantic_model:
  name: areas
  node_relation: {schema_name: shop, alias: areas}
  entities:
    - {name: area, type: primary, expr: area_id}
    - {name: city, type: foreign, expr: city_id}
---
semantic_model:
  name: cities
  node_relation: {schema_name: shop, alias: cities}
  entities:
    - {name: city, type: primary, expr: city_id}
    - {name: customer, type: foreign, expr: customer_id}
---
semantic_model:
  name: refunds
  node_relation: {schema_name: shop, alias: refunds}
  entities:
    - {name: refund, type: primary, expr: refund_id}
    - {name: sale, type: foreign, expr: sale_id}
"""


@pytest.mark.parametrize(
    "models_yaml, model_name, expected_places, changes",
    (
        # Two roles without a default.
        (_MODELS_WITH_PATHS, "refunds", "After `sale`: `agent`, `buyer`.", ((_BUYER, _DEFAULT_BUYER),)),
        # The first place has a default, and the next one doesn't.
        (
            _MODELS_WITH_PATHS,
            "exchanges",
            "In semantic model `exchanges`: `new_sale`, `sale` (default). After `sale`: `agent`, `buyer`.",
            ((_AGENT, _DEFAULT_AGENT),),
        ),
        # Two semantic models have a different default for the same row.
        (
            _MODELS_THAT_DISAGREE,
            "refunds",
            "After `sale`: `agent` (default), `buyer` (default).",
            ((_DEFAULT_AGENT, _AGENT),),
        ),
        (
            _MODELS_THAT_DISAGREE.replace(
                "  primary_entity: sale_detail\n", "  primary_entity: sale_detail\n  no_default_path_to: [customer]\n"
            ).replace(_DEFAULT_AGENT, _AGENT),
            "refunds",
            "After `sale`: `agent`, `buyer` (default), with `no_default_path_to` in `sale_details`.",
            (("  primary_entity: sale_detail\n  no_default_path_to: [customer]\n", "  primary_entity: sale_detail\n"),),
        ),
        # The default needs a fourth join. The other path has two.
        (
            _MODELS_WITH_LONG_DEFAULT,
            "refunds",
            "After `sale`: `bill`, `cart` (default, but needs too many joins).",
            _BILL_AS_DEFAULT,
        ),
        # Here, the default that is too long has another choice, and that one can't help.
        (
            _MODELS_WITH_LONG_CHOICE,
            "refunds",
            "After `sale`: `bill`, `cart` (default, but needs too many joins).",
            _BILL_AS_DEFAULT,
        ),
        (
            _MODELS_WITH_LONG_CHOICE.replace("expr: basket_id, default_path_to: [customer]}", "expr: basket_id}"),
            "refunds",
            "After `sale`: `bill`, `cart` (default, but needs too many joins).",
            _BILL_AS_DEFAULT,
        ),
        # The metric chooses the first place, and not the next one.
        (
            _MODELS_WITH_PATHS,
            "exchanges",
            "In semantic model `exchanges`: `new_sale` (default), `sale`. After `new_sale`: `agent`, `buyer`.",
            ((_AGENT, _DEFAULT_AGENT),),
        ),
        # `no_default_path_to`, at the semantic model of the metric and after an entity.
        (
            _MODELS_WITH_PATHS,
            "payments",
            "In semantic model `payments`: `account`, `order`, with `no_default_path_to` in `payments`.",
            (("  # default_paths\n", "  default_paths: {customer: order}\n"),),
        ),
        (
            _MODELS_WITH_PATHS,
            "disputes",
            "After `payment`: `account`, `order`, with `no_default_path_to` in `payments`.",
            (
                ("  no_default_path_to: [customer]\n", ""),
                ("expr: account_id}\n  dimensions:", "expr: account_id, default_path_to: [customer]}\n  dimensions:"),
            ),
        ),
        # There is only one way from the sales, so it's the default without `no_default_path_to`.
        (
            _MODELS_WITH_SECOND_TABLE,
            "sales",
            "In semantic model `sales`: `account`, with `no_default_path_to` in `sales`.",
            (("sold_at}\n  no_default_path_to: [customer]\n", "sold_at}\n"),),
        ),
        # A role needs a default, also if it's the only entity. That can be in the metric, too.
        (
            _MODELS_WITH_PATHS.replace(f"    - {_AGENT}\n", "").replace(
                "[buyer, agent, customer]", "[buyer, customer]"
            ),
            "refunds",
            "After `sale`: `buyer`.",
            ((_BUYER, _DEFAULT_BUYER),),
        ),
        (
            _MODELS_WITH_PATHS,
            "gifts",
            "In semantic model `gifts`: `receiver`.",
            (("  # default_paths\n", "  default_paths: {customer: receiver}\n"),),
        ),
    ),
)
def test_missing_default(
    models_yaml: str, model_name: str, expected_places: str, changes: Sequence[tuple[str, str]]
) -> None:
    """The text has the entities and the defaults at each place. With one default path, the manifest is valid."""
    default_paths = (
        "  default_paths: {customer: new_sale}\n"
        if "`new_sale` (default)" in expected_places
        else "  # default_paths\n"
    )
    yaml = _MODELS + models_yaml + _simple_metric("total", model_name, default_paths) + _define("total")
    assert _find_messages(_build(yaml), ValidationIssueLevel.ERROR) == [
        "The dimension `customer_group` isn't valid. `total` has no default path to `customer`. These entities lead to it. "
        f"{expected_places} It needs one default path with at most 3 joins. Set it with `default_path_to` in a semantic model, or "
        "with `default_paths` in the metric."
    ]
    for old, new in changes:
        assert old in yaml
        yaml = yaml.replace(old, new)
    result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(_build(yaml))
    assert [error.message for error in result.errors] == []


def test_role_without_semantic_model() -> None:
    """A dimension that only uses metrics needs no semantic model for its entity, and neither does a role of the entity."""
    order = "    - {name: order, type: primary, expr: order_id}\n"
    store = "    - {name: store, type: foreign, expr: store_id}\n"
    pickup_store = "    - {name: store, role: pickup_store, type: foreign, expr: pickup_store_id}\n"
    yaml = _MODELS.replace(order, f"{order}{store}{pickup_store}") + _METRICS
    store_size = _define("revenue").replace("entity: customer", "entity: store")
    for dimension_yaml, is_valid in ((store_size, True), (_define("revenue"), False)):
        result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(
            _build(yaml + dimension_yaml)
        )
        messages = [error.message for error in result.errors]
        assert (messages == []) is is_valid, messages
        assert is_valid or "has a role, but no semantic model has a primary, unique or natural entity" in messages[0]


_CONVERSION_METRIC = """---
metric:
  name: orders_after_orders
  type: conversion
  type_params:
    conversion_type_params:
      {base_metric: {name: revenue}, conversion_metric: {name: gifts_received}, entity: receiver, calculation: conversions}
"""


def test_conversion_metric() -> None:
    """It can't be an input either. It also has no path to the customer here."""
    messages = _find_messages(
        _build(_MODELS + _METRICS + _CONVERSION_METRIC + _define("orders_after_orders")), ValidationIssueLevel.ERROR
    )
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


_MEASURE_WITH_FILTER = """{name: amounts, filter: "{{ Dimension('customer__customer_group') }} = 'big'"}"""
_CONVERSIONS = "entity: order, calculation: conversions"


@pytest.mark.parametrize(
    "metric_type, type_params",
    (
        ("simple", f"{{measure: {_MEASURE_WITH_FILTER}}}"),
        ("cumulative", f"{{measure: {_MEASURE_WITH_FILTER}}}"),
        (
            "conversion",
            f"{{conversion_type_params: {{base_measure: {_MEASURE_WITH_FILTER}, conversion_measure: amounts, {_CONVERSIONS}}}}}",
        ),
        (
            "conversion",
            f"{{conversion_type_params: {{base_measure: amounts, conversion_measure: {_MEASURE_WITH_FILTER}, {_CONVERSIONS}}}}}",
        ),
    ),
)
def test_cycle_through_filter_of_measure(metric_type: str, type_params: str) -> None:
    """These filters are part of a metric after the transformations, and the manifest is always checked after them."""
    measures = '  measures: [{name: amounts, expr: "1", agg: sum}]\n'
    yaml = _MODELS.replace("  dimensions:\n", f"{measures}  dimensions:\n", 1)
    metric_yaml = f"---\nmetric:\n  name: big\n  type: {metric_type}\n  type_params: {type_params}\n"
    manifest = _build(yaml + metric_yaml + _define("big"), apply_transformations=True)
    messages = _find_messages(manifest, ValidationIssueLevel.ERROR)
    assert (
        len(messages) == 1 and f"Its value depends on itself: {_GROUP} uses `big`, which uses" in messages[0]
    ), messages
    assert messages[0].endswith(f"which uses {_GROUP}. Remove one of these links.")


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
