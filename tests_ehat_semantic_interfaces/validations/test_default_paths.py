"""Tests the rule that each name with multiple join paths needs a decision, from loading the YAML to the validation."""
from __future__ import annotations

import logging
from typing import Mapping, Sequence

import pytest

from ehat_semantic_interfaces.implementations.metric import PydanticMetric
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.parsing.dir_to_model import parse_yaml_files_to_validation_ready_semantic_manifest
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from ehat_semantic_interfaces.validations.default_paths import DefaultPathRule
from ehat_semantic_interfaces.validations.semantic_manifest_validator import SemanticManifestValidator
from ehat_semantic_interfaces.validations.validator_helpers import SemanticManifestValidationException
from tests_ehat_semantic_interfaces.example_project_configuration import (
    EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE,
)

logger = logging.getLogger(__name__)

# An event gets to a customer through the order and through the subscription.
_MODELS: Mapping[str, str] = {
    "events": "[{name: event, type: primary}, {name: order, type: foreign}, {name: subscription, type: foreign}]",
    "orders": "[{name: order, type: primary}, {name: customer, type: foreign}]",
    "subscriptions": "[{name: subscription, type: primary}, {name: customer, type: foreign}]",
    "customers": "[{name: customer, type: primary}]",
}
_BY_ORDER = (
    "[{name: event, type: primary}, {name: order, type: foreign, default_path_to: [customer]}, "
    "{name: subscription, type: foreign}]"
)
_BOTH = (
    "[{name: event, type: primary}, {name: order, type: foreign, default_path_to: [customer]}, "
    "{name: subscription, type: foreign, default_path_to: [customer]}]"
)
_TOTAL_METRIC = """\
metric:
  name: total
  type: simple
  type_params: {measure: events_count}
"""


def _load(
    models: Mapping[str, str] = {},  # noqa: B006
    no_default_path_to: Mapping[str, str] = {},  # noqa: B006
    metrics_yaml: str = "",
) -> PydanticSemanticManifest:
    """Load the semantic models above with changes, and then from JSON as that's the format of the built manifest.

    Args:
        models: The entities by the name of the semantic model. An empty string removes the semantic model.
        no_default_path_to: The value of that field by the name of the semantic model.
        metrics_yaml: Other metrics. There's already one for `events`.
    """
    documents = [
        f"""\
semantic_model:
  name: {name}
  node_relation: {{schema_name: some_schema, alias: {name}}}
  no_default_path_to: {no_default_path_to.get(name, "[]")}
  defaults: {{agg_time_dimension: ds}}
  entities: {entities}
  dimensions: [{{name: ds, type: time, type_params: {{time_granularity: day}}}}]
  measures: [{{name: {name}_count, agg: sum, expr: "1", create_metric: {"true" if name == "events" else "false"}}}]
"""
        for name, entities in {**_MODELS, **models}.items()
        if entities
    ]
    if metrics_yaml:
        documents.append(metrics_yaml)
    manifest = parse_yaml_files_to_validation_ready_semantic_manifest(
        [
            EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE,
            YamlConfigFile(filepath="shop.yaml", contents="---\n".join(documents)),
        ]
    ).semantic_manifest
    return PydanticSemanticManifest.parse_raw(manifest.json())


def _find_problems(manifest: PydanticSemanticManifest) -> Sequence[str]:
    """Return the messages of the rule, which also have to be errors in the full validation."""
    messages = [issue.message for issue in DefaultPathRule.validate_manifest(manifest)]
    result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(manifest)
    assert set(messages) <= {error.message for error in result.errors}
    return messages


def test_missing_decision() -> None:
    """The error has the line to add."""
    assert _find_problems(_load()) == [
        "Semantic model `events` has multiple paths to `customer`: through `order`, `subscription`. Choose one with "
        "`default_path_to: [customer]` for that entity. If none of them is the default, use "
        "`no_default_path_to: [customer]` for the semantic model, and then queries need the full name."
    ]


@pytest.mark.parametrize(
    "manifest",
    (
        pytest.param(_load({"events": _BY_ORDER}), id="default"),
        pytest.param(_load(no_default_path_to={"events": "[customer]"}), id="no_default"),
        pytest.param(_load({"events": _BY_ORDER.replace("[customer]", "[Customer]")}), id="uppercase"),
        pytest.param(_load({"subscriptions": "[{name: subscription, type: primary}]"}), id="one_path"),
        pytest.param(
            _load({"events": _MODELS["events"].replace("]", ", {name: customer, type: foreign}]")}), id="own_key"
        ),
        # Nothing can be queried through this semantic model without a metric in it.
        pytest.param(
            _load({"events": "[{name: event, type: primary}]", "visits": _MODELS["events"].replace("event", "visit")}),
            id="no_metric",
        ),
        # Those have their own names.
        pytest.param(
            _load(
                {
                    "events": "[{name: event, type: primary}, {name: customer, role: buyer, type: foreign}, "
                    "{name: customer, role: seller, type: foreign}]"
                }
            ),
            id="only_roles",
        ),
        # The previous event is another one, so that isn't a path to the customer of this one.
        pytest.param(
            _load(
                {
                    "events": "[{name: event, type: primary}, {name: event, role: previous_event, type: foreign}, "
                    "{name: order, type: foreign}]",
                }
            ),
            id="role_of_the_same_semantic_model",
        ),
    ),
)
def test_valid_manifest(manifest: PydanticSemanticManifest) -> None:  # noqa: D103
    assert _find_problems(manifest) == []


def test_entity_behind_roles() -> None:
    """A buyer and a seller have names, but it isn't clear which one the company is for."""
    roles = "{name: customer, role: buyer, type: foreign}, {name: customer, role: seller, type: foreign}"
    models = {
        "events": f"[{{name: event, type: primary}}, {roles}]",
        "customers": "[{name: customer, type: primary}, {name: company, type: foreign}]",
        "companies": "[{name: company, type: primary}]",
    }
    (problem,) = _find_problems(_load(models))
    assert "`events` has multiple paths to `company`: through `buyer`, `seller`" in problem
    assert _find_problems(_load(models, no_default_path_to={"events": "[company]"})) == []


def test_decision_at_the_next_semantic_model() -> None:
    """If a refund only leads to an event, the decision is the one for the event."""
    models = {"refunds": "[{name: refund, type: primary}, {name: event, type: foreign}]", "events": _BY_ORDER}
    metrics_yaml = "metric: {name: refunds, type: simple, type_params: {measure: refunds_count}}"
    assert _find_problems(_load(models, metrics_yaml=metrics_yaml)) == []


@pytest.mark.parametrize(
    "models, no_default_path_to, expected_text",
    (
        pytest.param(
            {"events": _BOTH},
            {},
            "has `customer` in `default_path_to` of `order` and `default_path_to` of `subscription`. It can only be in one",
            id="two_defaults",
        ),
        pytest.param(
            {"events": _BY_ORDER},
            {"events": "[customer]"},
            "has `customer` in `default_path_to` of `order` and `no_default_path_to`. It can only be in one",
            id="default_and_no_default",
        ),
        pytest.param(
            {"events": _BY_ORDER, "subscriptions": "[{name: subscription, type: primary}]"},
            {},
            "but it's the only path to it, so it's always used. Remove it.",
            id="one_path",
        ),
        pytest.param(
            {"events": _BY_ORDER[:-1] + ", {name: customer, type: foreign}]"},
            {},
            "but `customer` is an entity of the semantic model, and that one is always used. Remove it.",
            id="own_key",
        ),
        pytest.param(
            {"events": _BY_ORDER.replace("[customer]", "[customer, store]")},
            {},
            "has `store` in `default_path_to` of `order`, but it doesn't lead to an entity with that name in 3 joins",
            id="unknown_name",
        ),
        pytest.param(
            {"events": _BY_ORDER},
            {"events": "[store]"},
            "has `store` in `no_default_path_to`, but there aren't multiple paths to it. Remove it.",
            id="unknown_name_without_default",
        ),
        pytest.param(
            {"events": _BY_ORDER},
            {"orders": "[customer]"},
            "`orders` has `customer` in `no_default_path_to`, but there aren't multiple paths to it. Remove it.",
            id="no_default_for_own_key",
        ),
        pytest.param(
            {
                "events": "[{name: event, type: primary}, {name: employee, type: foreign}]",
                "employees": "[{name: employee, type: primary}, {name: department, type: foreign}, "
                "{name: employee, role: manager, type: foreign, default_path_to: [department]}]",
                "departments": "[{name: department, type: primary}]",
            },
            {},
            "has `department` in `default_path_to` of `manager`, but",
            id="role_of_the_same_semantic_model",
        ),
        # Without the customer, the buyer could be the default for it.
        pytest.param(
            {
                "events": "[{name: event, type: primary}, {name: customer, type: foreign}, "
                "{name: customer, role: buyer, type: foreign, default_path_to: [customer]}]"
            },
            {},
            "but `customer` is an entity of the semantic model, and that one is always used. Remove it.",
            id="role_and_own_key",
        ),
    ),
)
def test_invalid_list(models: Mapping[str, str], no_default_path_to: Mapping[str, str], expected_text: str) -> None:
    """A list that has no effect is an error, so that a new path isn't missed later."""
    problems = _find_problems(_load(models, no_default_path_to))
    assert any(expected_text in problem for problem in problems), problems


def test_same_name_in_joined_semantic_models() -> None:
    """Both are joined by the order, so `order__customer` could be either one. A role makes it a different name."""
    details = "[{name: detail, type: primary}, {name: order, type: unique}, {name: customer, type: foreign}]"
    (problem,) = _find_problems(_load({"events": _BY_ORDER, "details": details}))
    assert "`details` has the same name for `customer` as `orders`" in problem
    assert "add a `role`" in problem
    details = details.replace("name: customer,", "name: customer, role: payer,")
    assert _find_problems(_load({"events": _BY_ORDER, "details": details})) == []


def test_same_name_after_two_joins() -> None:
    """Nothing can be joined after that, but the keys still have names."""
    models = {
        "events": "[{name: event, type: primary}, {name: order, type: foreign}]",
        "customers": "[{name: customer, type: primary}, {name: region, type: foreign}]",
        "customer_details": "[{name: detail, type: primary}, {name: customer, type: unique}, "
        "{name: region, type: foreign}]",
    }
    (problem,) = _find_problems(_load(models))
    assert "`customer_details` has the same name for `region` as `customers`" in problem


def test_same_unique_key() -> None:
    """Only a foreign entity can have a role, so there's nothing to change here."""
    models = {
        "events": _BY_ORDER,
        "orders": "[{name: order, type: primary}, {name: customer, type: foreign}, {name: invoice, type: unique}]",
        "details": "[{name: detail, type: primary}, {name: order, type: unique}, {name: invoice, type: unique}]",
    }
    assert _find_problems(_load(models)) == []


def test_default_without_path_behind_it() -> None:
    """The order is the default, but there it isn't clear how to get to the region."""
    models = {
        "events": _BY_ORDER.replace("[customer]", "[customer, store, region]"),
        "orders": "[{name: order, type: primary}, {name: customer, type: foreign}, {name: store, type: foreign}]",
        "subscriptions": "[{name: subscription, type: primary}, {name: customer, type: foreign}, "
        "{name: store, type: foreign}]",
        "customers": "[{name: customer, type: primary}, {name: region, type: foreign}]",
        "stores": "[{name: store, type: primary}, {name: region, type: foreign}]",
    }
    (problem,) = _find_problems(_load(models, {"orders": "[region]", "subscriptions": "[region]"}))
    assert "`events` has `region` in `default_path_to` of `order`, but there is no default path to it" in problem
    models["orders"] = models["orders"].replace("name: store,", "name: store, default_path_to: [region],")
    assert _find_problems(_load(models, {"subscriptions": "[region]"})) == []


# An event gets to the city through its order, either by the store where it was sold or the address it was sent to.
_PLACES: Mapping[str, str] = {
    "events": "[{name: event, type: primary}, {name: order, type: foreign}]",
    "orders": "[{name: order, type: primary}, {name: store, type: foreign}, {name: address, type: foreign}]",
    "subscriptions": "",
    "customers": "",
    "stores": "[{name: store, type: primary}, {name: city, type: foreign}]",
    "addresses": "[{name: address, type: primary}, {name: city, type: foreign}]",
}


def test_split_after_two_joins() -> None:
    """An account of a customer has a city as well as the store."""
    models = {
        **_PLACES,
        "orders": "[{name: order, type: primary}, {name: customer, type: foreign}]",
        "customers": "[{name: customer, type: primary}, {name: store, type: foreign}, {name: address, type: foreign}]",
    }
    (problem,) = _find_problems(_load(models))
    assert "`customers` has multiple paths to `city`: through `address`, `store`" in problem


def test_split_after_one_join() -> None:
    """An order gets to the city in two ways. This is the comparison for the tests below."""
    (problem,) = _find_problems(_load(_PLACES))
    assert "`orders` has multiple paths to `city`: through `address`, `store`" in problem


@pytest.mark.parametrize(
    "models",
    (
        # Three joins get to the district, but the city is only in the next semantic model.
        pytest.param(
            {
                "addresses": "[{name: address, type: primary}, {name: area, type: foreign}]",
                "areas": "[{name: area, type: primary}, {name: district, type: foreign}]",
                "districts": "[{name: district, type: primary}, {name: city, type: foreign}]",
            },
            id="too_many_joins",
        ),
        # The address leads back to the event, which has the city.
        pytest.param(
            {
                "events": _PLACES["events"].replace("]", ", {name: city, type: foreign}]"),
                "orders": "[{name: order, type: primary}, {name: store, type: foreign}, {name: event, type: foreign}]",
            },
            id="back_to_the_metric",
        ),
        # The customer of the first order would be `order__customer__first_order__customer`, but a name has each entity once.
        pytest.param(
            {
                "orders": "[{name: order, type: primary}, {name: customer, type: foreign}]",
                "customers": "[{name: customer, type: primary}, {name: order, role: first_order, type: foreign}, "
                "{name: order, role: last_order, type: foreign}]",
            },
            id="same_entity_again",
        ),
    ),
)
def test_split_that_no_query_gets_to(models: Mapping[str, str]) -> None:
    """Only one of the two ways is possible from an event, so there is nothing to decide."""
    assert _find_problems(_load({**_PLACES, **models})) == []


@pytest.mark.parametrize(
    "models",
    (
        pytest.param({}, id="only_orders"),
        # These have the city of the order itself, which says nothing about the default in `orders`.
        pytest.param(
            {"parcels": "[{name: parcel, type: primary}, {name: order, type: unique}, {name: city, type: foreign}]"},
            id="other_semantic_model_has_it",
        ),
    ),
)
def test_default_without_path_after_one_join(models: Mapping[str, str]) -> None:
    """The default in `orders` is the store, but there it isn't clear which city it is."""
    roles = "{name: city, role: $first, type: foreign}, {name: city, role: $second, type: foreign}"
    models = {
        **_PLACES,
        "orders": _PLACES["orders"].replace("name: store,", "name: store, default_path_to: [city],"),
        "stores": "[{name: store, type: primary}, "
        + roles.replace("$first", "owner_city").replace("$second", "store_city")
        + "]",
        **models,
    }
    (problem,) = _find_problems(_load(models, {"stores": "[city]"}))
    assert "`orders` has `city` in `default_path_to` of `store`, but there is no default path to it" in problem
    models["stores"] = models["stores"].replace("role: store_city,", "role: store_city, default_path_to: [city],")
    assert _find_problems(_load(models)) == []


def test_default_that_is_too_far_for_one_metric() -> None:
    """A metric in `orders` gets to the city through the store, and from an event that's one join too many.

    Without that metric, the default never works, and it would only hide the city of the address.
    """
    models = {
        **_PLACES,
        "orders": _PLACES["orders"].replace("name: store,", "name: store, default_path_to: [city],"),
        "stores": "[{name: store, type: primary}, {name: area, type: foreign}]",
        "areas": "[{name: area, type: primary}, {name: district, type: foreign}]",
        "districts": "[{name: district, type: primary}, {name: city, type: foreign}]",
    }
    metrics_yaml = "metric: {name: orders, type: simple, type_params: {measure: orders_count}}"
    assert _find_problems(_load(models, metrics_yaml=metrics_yaml)) == []
    (problem,) = _find_problems(_load(models))
    assert "`orders` has `city` in `default_path_to` of `store`, but there is no default path to it" in problem


def test_default_of_each_joined_semantic_model() -> None:
    """Both are joined by the order, and each one has its own default for its names."""
    models = {
        "events": "[{name: event, type: primary}, {name: order, type: foreign}]",
        "orders": "[{name: order, type: primary}, "
        "{name: customer, role: buyer, type: foreign, default_path_to: [customer]}]",
        "parcels": "[{name: parcel, type: primary}, {name: order, type: unique}, "
        "{name: customer, role: recipient, type: foreign, default_path_to: [customer]}]",
    }
    assert _find_problems(_load(models)) == []


def test_metric_paths() -> None:
    """A metric can have another path than its semantic model, also if that doesn't have a default."""
    metrics_yaml = _TOTAL_METRIC + "  default_paths: {Customer: Subscription}"
    for manifest in (
        _load({"events": _BY_ORDER}, metrics_yaml=metrics_yaml),
        _load(no_default_path_to={"events": "[customer]"}, metrics_yaml=metrics_yaml),
    ):
        assert _find_problems(manifest) == []
        assert [metric.default_paths for metric in manifest.metrics if metric.name == "total"] == [
            {"customer": "subscription"}
        ]


@pytest.mark.parametrize(
    "metrics_yaml, expected_text",
    (
        pytest.param(
            _TOTAL_METRIC + "  default_paths: {customer: event}",
            "`event` doesn't lead to `customer`. Use one of `order`, `subscription`",
            id="wrong_entity",
        ),
        pytest.param(
            _TOTAL_METRIC + "  default_paths: {store: order}",
            "there is nothing to choose for `store` in semantic model `events`",
            id="unknown_name",
        ),
        pytest.param(
            _TOTAL_METRIC + "  default_paths: {invoice: order}",
            "there is nothing to choose for `invoice` in semantic model `events`",
            id="one_path",
        ),
        pytest.param(
            """\
metric:
  name: double
  type: derived
  type_params: {expr: events_count * 2, metrics: [{name: events_count}]}
  default_paths: {customer: order}
""",
            "Metric `double` has `default_paths`, but that's only possible for simple metrics",
            id="derived_metric",
        ),
    ),
)
def test_invalid_metric_paths(metrics_yaml: str, expected_text: str) -> None:  # noqa: D103
    orders = _MODELS["orders"].replace("]", ", {name: invoice, type: foreign}]")
    problems = _find_problems(_load({"events": _BY_ORDER, "orders": orders}, metrics_yaml=metrics_yaml))
    assert any(expected_text in problem for problem in problems), problems


@pytest.mark.parametrize(
    "models, metrics_yaml, expected_text",
    (
        pytest.param(
            {"events": _BY_ORDER.replace("[customer]", "customer")}, "", "'customer' is not of type 'array'", id="name"
        ),
        pytest.param(
            {"events": _BY_ORDER.replace("[customer]", "true")}, "", "True is not of type 'array'", id="boolean"
        ),
        pytest.param(
            {}, _TOTAL_METRIC + "  default_paths: {customer: [order]}", "is not of type 'string'", id="list_for_metric"
        ),
        pytest.param(
            {},
            _TOTAL_METRIC + "  default_paths: {customer: order, Customer: subscription}",
            "there are multiple paths for `customer`, as uppercase and lowercase are the same",
            id="same_name",
        ),
    ),
)
def test_invalid_type(models: Mapping[str, str], metrics_yaml: str, expected_text: str) -> None:  # noqa: D103
    with pytest.raises(SemanticManifestValidationException, match=expected_text):
        _load(models, metrics_yaml=metrics_yaml)


def test_inputs_with_different_paths() -> None:
    """A derived metric can combine different customers, so that's only a warning."""
    share_yaml = """\
---
metric:
  name: share
  type: ratio
  type_params: {numerator: {name: total}, denominator: {name: $denominator}}
"""
    by_subscription_yaml = (
        "---\n" + _TOTAL_METRIC.replace("total", "other_total") + "  default_paths: {customer: $path}\n"
    )
    orders_yaml = "---\n" + _TOTAL_METRIC.replace("total", "order_total").replace("events_count", "orders_count")
    refunds_yaml = "---\n" + _TOTAL_METRIC.replace("total", "refund_total").replace("events_count", "refunds_count")
    metrics_yaml = _TOTAL_METRIC + by_subscription_yaml + orders_yaml + refunds_yaml + share_yaml

    def _find_warnings(denominator: str, path: str) -> Sequence[str]:
        manifest = _load(
            {
                "events": _BY_ORDER,
                "refunds": "[{name: refund, type: primary}, {name: subscription, type: foreign}]",
            },
            metrics_yaml=metrics_yaml.replace("$denominator", denominator).replace("$path", path),
        )
        result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(manifest)
        assert not result.errors
        return [warning.message for warning in result.warnings if "default paths" in warning.message]

    assert _find_warnings("other_total", "subscription") == [
        "Metric `share` combines metrics with different default paths to `customer`: `other_total` goes through "
        "`subscription`, and `total` through `order`. If that isn't intended, use the same one, e.g. with `default_paths` "
        "of a metric."
    ]
    assert _find_warnings("other_total", "order") == []
    # An order and a refund only have one customer, so there is nothing to choose.
    assert _find_warnings("order_total", "subscription") == []
    assert _find_warnings("refund_total", "order") == []


@pytest.mark.parametrize("value", (None, 1, ["order"], [[1, 2]], [["customer", "order"], ["customer", "subscription"]]))
def test_invalid_type_in_json(value: object) -> None:
    """A manifest in JSON isn't checked with the YAML schema."""
    metric_fields = {
        "name": "total",
        "type": "simple",
        "type_params": {"metric_aggregation_params": {"semantic_model": "events", "agg": "count"}},
    }
    assert PydanticMetric.parse_obj(metric_fields).default_paths == {}
    with pytest.raises(ValueError, match="1 validation error for PydanticMetric\ndefault_paths"):
        PydanticMetric.parse_obj({**metric_fields, "default_paths": value})
