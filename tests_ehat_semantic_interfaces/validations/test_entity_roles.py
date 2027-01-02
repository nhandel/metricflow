"""Tests entities with a role, from loading the YAML to validating the manifest."""
from __future__ import annotations

import logging
from typing import Sequence

import pytest

from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.parsing.dir_to_model import parse_yaml_files_to_validation_ready_semantic_manifest
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from ehat_semantic_interfaces.validations.semantic_manifest_validator import SemanticManifestValidator
from tests_ehat_semantic_interfaces.example_project_configuration import (
    EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE,
)

logger = logging.getLogger(__name__)

_BUYER = "{name: user, role: buyer, type: foreign, expr: buyer_id}"
_SELLER = "{name: user, role: seller, type: foreign, expr: seller_id}"
_USER = "{name: user, type: primary, expr: user_id}"


def _load(
    orders_entities: Sequence[str] = (_BUYER, _SELLER),
    users_entities: Sequence[str] = (_USER,),
    visits_entity: str = _BUYER,
    accounts_primary_entity: str = "account",
    orders_no_default_path_to: str = "[]",
) -> PydanticSemanticManifest:
    """Load a manifest from YAML, and then from JSON as that's the format that dbt writes."""
    contents = f"""\
semantic_model:
  name: orders
  node_relation: {{schema_name: some_schema, alias: orders}}
  no_default_path_to: {orders_no_default_path_to}
  defaults: {{agg_time_dimension: ds}}
  entities: [{{name: order, type: primary, expr: order_id}}, {", ".join(orders_entities)}]
  dimensions: [{{name: ds, type: time, type_params: {{time_granularity: day}}}}]
  measures:
    - {{name: order_count, agg: sum, expr: "1", create_metric: true}}
    - name: last_order_count
      agg: sum
      expr: "1"
      create_metric: true
      non_additive_dimension: {{name: ds, window_choice: max, window_groupings: [buyer]}}
---
semantic_model:
  name: visits
  node_relation: {{schema_name: some_schema, alias: visits}}
  defaults: {{agg_time_dimension: ds}}
  entities: [{{name: visit, type: primary, expr: visit_id}}, {visits_entity}]
  dimensions: [{{name: ds, type: time, type_params: {{time_granularity: day}}}}]
  measures: [{{name: visit_count, agg: sum, expr: "1"}}]
---
semantic_model:
  name: users
  node_relation: {{schema_name: some_schema, alias: users}}
  entities: [{", ".join(users_entities)}]
  dimensions: [{{name: country, type: categorical}}]
---
semantic_model:
  name: companies
  node_relation: {{schema_name: some_schema, alias: companies}}
  entities: [{{name: company, type: primary, expr: company_id}}]
  dimensions: [{{name: company_name, type: categorical}}]
---
semantic_model:
  name: accounts
  node_relation: {{schema_name: some_schema, alias: accounts}}
  primary_entity: {accounts_primary_entity}
  dimensions: [{{name: plan, type: categorical}}]
---
metric:
  name: orders_after_visit
  type: conversion
  type_params:
    conversion_type_params: {{base_measure: visit_count, conversion_measure: order_count, entity: buyer}}
---
saved_query:
  name: orders_by_role
  query_params:
    metrics: [order_count]
    group_by: ["Entity('buyer')", "Dimension('seller__country')"]
"""
    manifest = parse_yaml_files_to_validation_ready_semantic_manifest(
        [EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE, YamlConfigFile(filepath="shop.yaml", contents=contents)]
    ).semantic_manifest
    return PydanticSemanticManifest.parse_raw(manifest.json())


def _find_errors(manifest: PydanticSemanticManifest) -> Sequence[str]:
    """Return the messages including the description of where the error is."""
    result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(manifest)
    return [error.as_readable_str() for error in result.errors]


def _check_has_error(manifest: PydanticSemanticManifest, *expected_texts: str) -> None:
    """Check that there is an error with all texts."""
    errors = _find_errors(manifest)
    if not any(all(text in error for text in expected_texts) for error in errors):
        pytest.fail(f"Expected an error with {expected_texts}, got {errors}")


def test_roles() -> None:
    """Tests that roles are valid, also in a conversion metric, saved query and `window_groupings`.

    The labels are different, as a buyer and a seller aren't the same in queries.
    """
    manifest = _load(
        orders_entities=(
            _BUYER.replace("role: buyer", "role: Buyer, label: The buyer"),
            _SELLER.replace("}", ", label: The seller}"),
            "{name: user, type: foreign, expr: created_by}",
        )
    )
    errors = _find_errors(manifest)
    if errors:
        pytest.fail(f"Got {errors}")
    names = [entity.reference.element_name for entity in manifest.semantic_models[0].entities]
    if names != ["order", "buyer", "seller", "user"]:
        pytest.fail(f"Got {names}")


@pytest.mark.parametrize("entity_type", ("primary", "unique", "natural"))
def test_role_of_entity_that_is_not_foreign(entity_type: str) -> None:  # noqa: D103
    _check_has_error(
        _load(users_entities=(_USER, f"{{name: person, role: member, type: {entity_type}, expr: user_id}}")),
        "Entity `person` in semantic model `users`",
        "shop.yaml",
        f"has the type `{entity_type}`, but only a foreign entity can have a role",
    )


@pytest.mark.parametrize("entity_type", ("primary", "unique", "natural"))
def test_types_of_joined_entity(entity_type: str) -> None:
    """Tests that a role can be for an entity of any type with one row for a value (in a period)."""
    errors = _find_errors(_load(users_entities=(f"{{name: user, type: {entity_type}, expr: user_id}}",)))
    if any("role" in error for error in errors):
        pytest.fail(f"Got {errors}")


@pytest.mark.parametrize(
    "name",
    (
        pytest.param("usr", id="unknown"),
        # There is no column for this one.
        pytest.param("account", id="primary_entity_without_column"),
    ),
)
def test_role_of_entity_that_cannot_be_joined(name: str) -> None:  # noqa: D103
    _check_has_error(
        _load(orders_entities=(f"{{name: {name}, role: buyer, type: foreign, expr: buyer_id}}",)),
        f"Entity `{name}` in semantic model `orders`",
        "shop.yaml",
        "no semantic model has a primary, unique or natural entity with that name",
    )


def test_swapped_name_and_role() -> None:  # noqa: D103
    swapped = "{name: buyer, role: user, type: foreign, expr: buyer_id}"
    _check_has_error(
        _load(orders_entities=(swapped,)),
        "Entity `buyer` in semantic model `orders`",
        "The name and the role look swapped. To join to `user`, use `name: user` and `role: buyer`.",
    )
    # Neither of them is an entity that can be joined here.
    if any("swapped" in error for error in _find_errors(_load(orders_entities=(swapped.replace("user", "guest"),)))):
        pytest.fail("Expected the hint only if the role is an entity that can be joined")


def test_role_of_entity_in_the_same_semantic_model() -> None:
    """Tests that a semantic model can be joined to itself. e.g. from a user to the one who invited them."""
    errors = _find_errors(
        _load(
            users_entities=(_USER, "{name: user, role: referrer, type: foreign, expr: referrer_id}"),
            orders_no_default_path_to="[referrer]",
        )
    )
    if errors:
        pytest.fail(f"Got {errors}")


@pytest.mark.parametrize(
    "orders_entities, expected_text",
    (
        pytest.param((_BUYER, _BUYER), "can't use name `buyer` for a entity", id="same_role"),
        pytest.param(
            ("{name: user, type: foreign, expr: buyer_id}", "{name: user, type: foreign, expr: seller_id}"),
            "can't use name `user` for a entity",
            id="same_name_without_roles",
        ),
        pytest.param(
            (_BUYER.replace("role: buyer", "role: order"),), "can't use name `order` for a entity", id="name_of_entity"
        ),
        pytest.param((_BUYER.replace("role: buyer", "role: ds"),), "element `ds` is of type", id="name_of_dimension"),
        pytest.param((_BUYER.replace("role: buyer", "role: buy__er"),), "Invalid name `buy__er`", id="dunder"),
        pytest.param((_BUYER.replace("role: buyer", "role: day"),), "Invalid name `day`", id="reserved"),
        pytest.param((_BUYER.replace("role: buyer", "role: ''"),), "Invalid name ``", id="empty"),
    ),
)
def test_invalid_role(orders_entities: Sequence[str], expected_text: str) -> None:  # noqa: D103
    _check_has_error(_load(orders_entities=orders_entities), "semantic model `orders`", "shop.yaml", expected_text)


def test_role_with_name_of_custom_granularity() -> None:
    """Otherwise, it isn't clear if `ds__martian_week` is a grain or an entity."""
    _check_has_error(
        _load(orders_entities=(_BUYER.replace("role: buyer", "role: martian_week"),)),
        "Can't use name `martian_week` for a custom granularity when it was already used for a entity",
    )


@pytest.mark.parametrize(
    "visits_entity, users_entities, accounts_primary_entity, other_entity, other_model",
    (
        pytest.param(
            "{name: company, role: buyer, type: foreign, expr: buyer_id}",
            (_USER,),
            "account",
            "company",
            "visits",
            id="other_entity_with_the_role",
        ),
        pytest.param("{name: buyer, type: foreign}", (_USER,), "account", "buyer", "visits", id="foreign"),
        pytest.param(_BUYER, (_USER, "{name: buyer, type: unique}"), "account", "buyer", "users", id="unique"),
        # Without a column, but `buyer__plan` would be from this semantic model.
        pytest.param(_BUYER, (_USER,), "buyer", "buyer", "accounts", id="primary_entity_without_column"),
    ),
)
def test_same_name_for_different_entities(
    visits_entity: str,
    users_entities: Sequence[str],
    accounts_primary_entity: str,
    other_entity: str,
    other_model: str,
) -> None:
    """Tests a `buyer` that is a user in one of the semantic models, and something else in another one."""
    _check_has_error(
        _load(
            visits_entity=visits_entity,
            users_entities=users_entities,
            accounts_primary_entity=accounts_primary_entity,
        ),
        "Entity `user` in semantic model `orders`",
        "shop.yaml",
        f"has the role `buyer`, but in semantic model `{other_model}` that is the entity `{other_entity}`",
    )


def test_related_name() -> None:
    """The name is kept in the JSON, and it isn't a name in its own semantic model."""
    manifest = _load(orders_entities=(_BUYER.replace("}", ", related_name: purchases}"), _SELLER))
    errors = _find_errors(manifest)
    if errors:
        pytest.fail(f"Got {errors}")
    related_names = [entity.related_name for entity in manifest.semantic_models[0].entities]
    if related_names != [None, "purchases", None]:
        pytest.fail(f"Got {related_names}")


def test_related_name_of_entity_that_is_not_foreign() -> None:  # noqa: D103
    _check_has_error(
        _load(users_entities=(_USER.replace("}", ", related_name: people}"),)),
        "Entity `user` in semantic model `users`",
        "shop.yaml",
        "has the type `primary`, but only a foreign entity can have a related name",
    )


def test_invalid_related_name() -> None:
    """A name with two underscores couldn't be told from a path in a query."""
    manifest = _load(orders_entities=(_BUYER.replace("}", ", related_name: purchases}"),))
    manifest.semantic_models[0].entities[1].related_name = "my__purchases"
    _check_has_error(manifest, "semantic model `orders`", "related name `my__purchases`, which isn't a valid name")
