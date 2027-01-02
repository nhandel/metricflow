"""Tests semantic models that can get to `customer` in multiple ways, e.g. events that have an order and a subscription."""
from __future__ import annotations

import itertools
import logging
import textwrap
from datetime import datetime
from typing import Mapping, Optional, Tuple

import pytest
from ehat_semantics.errors.error_classes import InvalidQueryException
from ehat_semantics.query.other_paths import OtherPaths
from ehat_semantics.test_helpers.config_helpers import EhatTestConfiguration

from ehat.engine.ehat_engine import EhatEngine, EhatQueryRequest, OutputColumnOrderMode
from ehat.protocols.sql_client import SqlClient
from ehat.sql.optimizer.optimization_levels import SqlOptimizationLevel
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.parsing.dir_to_model import parse_yaml_files_to_validation_ready_semantic_manifest
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from ehat_semantic_interfaces.validations.semantic_manifest_validator import SemanticManifestValidator
from ehat_semantic_interfaces.validations.validator_helpers import SemanticManifestValidationException
from tests_ehat.fixtures.manifest_fixtures import EhatEngineTestFixture

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.duckdb_only

# For each event, the customer of the order is a different one than the customer of the subscription.
#
#   event  amount  order -> customer  subscription -> customer
#   e1     1       o1 -> c1 (US)      s1 -> c2 (FR)
#   e2     2       o1 -> c1 (US)      s2 -> c3 (DE)
#   e3     4       o2 -> c2 (FR)      s1 -> c2 (FR)
#   e4     8       o3 -> c3 (DE)      s3 -> c1 (US)
#
# `order_details` has the same orders as `orders`, but with other customers.
_TABLES = {
    "events": """
        (event_id, ds, order_id, subscription_id, amount) AS (VALUES
            ('e1', TIMESTAMP '2020-01-01', 'o1', 's1', 1), ('e2', TIMESTAMP '2020-01-01', 'o1', 's2', 2),
            ('e3', TIMESTAMP '2020-01-02', 'o2', 's1', 4), ('e4', TIMESTAMP '2020-01-02', 'o3', 's3', 8))
    """,
    "refunds": """
        (refund_id, ds, order_id, subscription_id, amount) AS (VALUES
            ('r1', TIMESTAMP '2020-01-01', 'o1', 's1', 100), ('r2', TIMESTAMP '2020-01-02', 'o3', 's2', 200))
    """,
    "calls": """
        (call_id, ds, customer_id, order_id, minutes) AS (VALUES
            ('p1', TIMESTAMP '2020-01-01', 'c3', 'o1', 10), ('p2', TIMESTAMP '2020-01-01', 'c3', 'o2', 20))
    """,
    "orders": """
        (order_id, ds, customer_id) AS (VALUES
            ('o1', TIMESTAMP '2020-01-01', 'c1'), ('o2', TIMESTAMP '2020-01-01', 'c2'),
            ('o3', TIMESTAMP '2020-01-01', 'c3'))
    """,
    "order_details": """
        (order_id, ds, customer_id) AS (VALUES
            ('o1', TIMESTAMP '2020-02-01', 'c3'), ('o2', TIMESTAMP '2020-02-01', 'c3'),
            ('o3', TIMESTAMP '2020-02-01', 'c1'))
    """,
    "subscriptions": """
        (subscription_id, customer_id, tier) AS (VALUES
            ('s1', 'c2', 'gold'), ('s2', 'c3', 'silver'), ('s3', 'c1', 'gold'))
    """,
    "customers": """
        (customer_id, ds, country, region_id) AS (VALUES
            ('c1', TIMESTAMP '2020-01-01', 'US', 'west'), ('c2', TIMESTAMP '2020-01-02', 'FR', 'east'),
            ('c3', TIMESTAMP '2020-01-01', 'DE', 'east'))
    """,
    # A ticket is about a sale, and it's from a visit. The buyer in the visit is a different one than in the sale.
    "tickets": """
        (ticket_id, ds, sale_id, visit_id, hours) AS (VALUES
            ('t1', TIMESTAMP '2020-01-01', 'k1', 'v1', 1), ('t2', TIMESTAMP '2020-01-01', 'k2', 'v1', 2),
            ('t3', TIMESTAMP '2020-01-01', 'k1', 'v2', 4))
    """,
    "sales": """
        (sale_id, ds, buyer_id, seller_id) AS (VALUES
            ('k1', TIMESTAMP '2020-01-01', 'c1', 'c2'), ('k2', TIMESTAMP '2020-01-01', 'c2', 'c3'))
    """,
    "visits": "(visit_id, buyer_id) AS (VALUES ('v1', 'c3'), ('v2', 'c2'))",
    "plans": "(plan_id, price) AS (VALUES ('gold', 20), ('silver', 10))",
    "regions": "(region_id, manager) AS (VALUES ('west', 'Ann'), ('east', 'Bob'))",
}

_DS = "{name: ds, type: time, type_params: {time_granularity: day}}"
_AMOUNT = "agg: sum, expr: amount, create_metric: true"

_MANIFEST_YAML = f"""\
semantic_model:
  name: events
  node_relation: {{schema_name: $source_schema, alias: diamond_events}}
  $events
  defaults: {{agg_time_dimension: ds}}
  entities:
    - {{name: event, type: primary, expr: event_id}}
    - {{name: order, type: foreign, expr: order_id$events.order}}
    - {{name: subscription, type: foreign, expr: subscription_id$events.subscription}}
  dimensions: [{_DS}]
  measures: [{{name: event_total, {_AMOUNT}}}]
---
semantic_model:
  name: refunds
  node_relation: {{schema_name: $source_schema, alias: diamond_refunds}}
  $refunds
  defaults: {{agg_time_dimension: ds}}
  entities:
    - {{name: refund, type: primary, expr: refund_id}}
    - {{name: order, type: foreign, expr: order_id$refunds.order}}
    - {{name: subscription, type: foreign, expr: subscription_id$refunds.subscription}}
  dimensions: [{_DS}]
  measures: [{{name: refund_total, {_AMOUNT}}}]
---
semantic_model:
  name: calls
  node_relation: {{schema_name: $source_schema, alias: diamond_calls}}
  $calls
  defaults: {{agg_time_dimension: ds}}
  entities:
    - {{name: call, type: primary, expr: call_id}}
    - {{name: customer, type: foreign, expr: customer_id}}
    - {{name: order, type: foreign, expr: order_id$calls.order}}
  dimensions: [{_DS}]
  measures: [{{name: call_minutes, agg: sum, expr: minutes, create_metric: true}}]
---
semantic_model:
  name: orders
  node_relation: {{schema_name: $source_schema, alias: diamond_orders}}
  $orders
  defaults: {{agg_time_dimension: ds}}
  entities:
    - {{name: order, type: primary, expr: order_id}}
    - {{name: customer, type: foreign, expr: customer_id$orders.customer}}
  dimensions: [{_DS}]
  measures: [{{name: order_count, agg: sum, expr: "1", create_metric: true}}]
---
semantic_model:
  name: subscriptions
  node_relation: {{schema_name: $source_schema, alias: diamond_subscriptions}}
  entities:
    - {{name: subscription, type: primary, expr: subscription_id}}
    - {{name: customer, type: foreign, expr: customer_id}}
  dimensions: [{{name: tier, type: categorical}}]
---
semantic_model:
  name: customers
  node_relation: {{schema_name: $source_schema, alias: diamond_customers}}
  defaults: {{agg_time_dimension: ds}}
  entities:
    - {{name: customer, type: primary, expr: customer_id}}
    - {{name: region, type: foreign, expr: region_id}}
  dimensions: [{_DS}, {{name: country, type: categorical}}]
  measures: [{{name: customer_count, agg: sum, expr: "1", create_metric: true}}]
---
semantic_model:
  name: regions
  node_relation: {{schema_name: $source_schema, alias: diamond_regions}}
  entities: [{{name: region, type: primary, expr: region_id}}]
  dimensions: [{{name: manager, type: categorical}}]
---
project_configuration:
  time_spines:
    - node_relation: {{schema_name: $source_schema, alias: mf_time_spine}}
      primary_column: {{name: ds, time_granularity: day}}
"""

# The customer doesn't have a role, so that's the same name as in `orders`.
_ORDER_DETAILS_YAML = """
---
semantic_model:
  name: order_details
  node_relation: {schema_name: $source_schema, alias: diamond_order_details}
  $order_details
  entities:
    - {name: order_detail, type: primary, expr: order_id}
    - {name: order, type: unique, expr: order_id}
    - {name: customer, type: foreign, expr: customer_id$order_details.role}
  dimensions: [{name: ds, type: time, type_params: {time_granularity: month}}]
"""

_TICKETS_YAML = """
---
semantic_model:
  name: tickets
  node_relation: {schema_name: $source_schema, alias: diamond_tickets}
  $tickets
  defaults: {agg_time_dimension: ds}
  entities:
    - {name: ticket, type: primary, expr: ticket_id}
    - {name: sale, type: foreign, expr: sale_id$tickets.sale}
    - {name: visit, type: foreign, expr: visit_id}
  dimensions: [{name: ds, type: time, type_params: {time_granularity: day}}]
  measures: [{name: ticket_hours, agg: sum, expr: hours, create_metric: true}]
---
semantic_model:
  name: sales
  node_relation: {schema_name: $source_schema, alias: diamond_sales}
  $sales
  defaults: {agg_time_dimension: ds}
  entities:
    - {name: sale, type: primary, expr: sale_id}
    - {name: customer, role: buyer, type: foreign, expr: buyer_id$sales.buyer}
    - {name: customer, role: seller, type: foreign, expr: seller_id$sales.seller}
  dimensions: [{name: ds, type: time, type_params: {time_granularity: day}}]
  measures: [{name: sale_count, agg: sum, expr: "1", create_metric: true}]
---
semantic_model:
  name: visits
  node_relation: {schema_name: $source_schema, alias: diamond_visits}
  entities:
    - {name: visit, type: primary, expr: visit_id}
    - {name: customer, role: buyer, type: foreign, expr: buyer_id}
"""

# Customers are in this one as well, so there is a longer path to them, such as `buyer__customer__country`.
_ACCOUNTS_YAML = """
---
semantic_model:
  name: accounts
  node_relation: {schema_name: $source_schema, alias: diamond_customers}
  entities: [{name: account, type: primary, expr: customer_id}, {name: customer, type: unique, expr: customer_id}]
"""

# The seller doesn't have a role here, so it's the `customer`.
_RESALES_YAML = """
---
semantic_model:
  name: resales
  node_relation: {schema_name: $source_schema, alias: diamond_sales}
  no_default_path_to: [region]
  defaults: {agg_time_dimension: ds}
  entities:
    - {name: resale, type: primary, expr: sale_id}
    - {name: customer, type: foreign, expr: seller_id}
    - {name: customer, role: buyer, type: foreign, expr: buyer_id}
  dimensions: [{name: ds, type: time, type_params: {time_granularity: day}}]
  measures: [{name: resale_count, agg: sum, expr: "1", create_metric: true}]
"""

_GIFTS_YAML = """
---
semantic_model:
  name: gifts
  node_relation: {schema_name: $source_schema, alias: diamond_sales}
  defaults: {agg_time_dimension: ds}
  entities:
    - {name: gift, type: primary, expr: sale_id}
    - {name: customer, role: buyer, type: foreign, expr: buyer_id}
  dimensions: [{name: ds, type: time, type_params: {time_granularity: day}}]
  measures: [{name: gift_count, agg: sum, expr: "1", create_metric: true}]
"""

# The ticket of a reply is about a sale with a buyer, a seller and a customer that doesn't have a role.
_REPLIES_YAML = """
---
semantic_model:
  name: replies
  node_relation: {schema_name: $source_schema, alias: diamond_tickets}
  defaults: {agg_time_dimension: ds}
  entities: [{name: reply, type: primary, expr: ticket_id}, {name: ticket, type: foreign, expr: ticket_id}]
  dimensions: [{name: ds, type: time, type_params: {time_granularity: day}}]
  measures: [{name: reply_hours, agg: sum, expr: hours, create_metric: true}]
---
semantic_model:
  name: sale_owners
  node_relation: {schema_name: $source_schema, alias: diamond_sales}
  entities:
    - {name: sale_owner, type: primary, expr: sale_id}
    - {name: sale, type: unique, expr: sale_id}
    - {name: customer, type: foreign, expr: "CASE WHEN sale_id = 'k1' THEN 'c3' ELSE 'c1' END"}
"""

# Both the customer and the region can have a role. The sales region is the other region than the one of the customer.
_CALLERS_YAML = """
---
semantic_model:
  name: call_logs
  node_relation: {schema_name: $source_schema, alias: diamond_calls}
  defaults: {agg_time_dimension: ds}
  entities:
    - {name: call_log, type: primary, expr: call_id}
    - {name: customer, role: caller, type: foreign, expr: customer_id}
    - {name: order, type: foreign, expr: order_id}
  no_default_path_to: [customer, region, sales_region, territory]
  dimensions: [{name: ds, type: time, type_params: {time_granularity: day}}]
  measures: [{name: logged_minutes, agg: sum, expr: minutes, create_metric: true}]
---
semantic_model:
  name: territories
  no_default_path_to: [region]
  node_relation: {schema_name: $source_schema, alias: diamond_customers}
  defaults: {agg_time_dimension: ds}
  entities:
    - {name: territory, type: primary, expr: customer_id}
    - {name: customer, type: unique, expr: customer_id}
    - name: region
      role: sales_region
      type: foreign
      expr: "CASE WHEN region_id = 'west' THEN 'east' ELSE 'west' END"
  dimensions: [{name: ds, type: time, type_params: {time_granularity: day}}]
  measures: [{name: territory_count, agg: sum, expr: "1", create_metric: true}]
"""

# These have the same customers as `sales`, but the seller is the default.
_DELIVERIES_YAML = """
---
semantic_model:
  name: deliveries
  node_relation: {schema_name: $source_schema, alias: diamond_sales}
  no_default_path_to: [region]
  defaults: {agg_time_dimension: ds}
  entities:
    - {name: delivery, type: primary, expr: sale_id}
    - {name: customer, role: buyer, type: foreign, expr: buyer_id}
    - {name: customer, role: seller, type: foreign, expr: seller_id, default_path_to: [customer]}
  dimensions: [{name: ds, type: time, type_params: {time_granularity: day}}]
  measures: [{name: delivery_count, agg: sum, expr: "10", create_metric: true}]
---
metric:
  name: sale_and_delivery_count
  type: derived
  type_params: {expr: sale_count + delivery_count, metrics: [{name: sale_count}, {name: delivery_count}]}
"""

# The role is the same as the name.
_SAME_ROLE_YAML = """
---
semantic_model:
  name: purchases
  node_relation: {schema_name: $source_schema, alias: diamond_sales}
  defaults: {agg_time_dimension: ds}
  entities:
    - {name: purchase, type: primary, expr: sale_id}
    - {name: customer, role: customer, type: foreign, expr: buyer_id}
  dimensions: [{name: ds, type: time, type_params: {time_granularity: day}}]
  measures: [{name: purchase_count, agg: sum, expr: "1", create_metric: true}]
"""

# An order version and a level are only valid for a period, so those can't be joined to each other. The levels can be joined to
# the subscriptions.
_CONTRACTS_YAML = """
---
semantic_model:
  name: contracts
  node_relation: {schema_name: $source_schema, alias: diamond_events}
  defaults: {agg_time_dimension: ds}
  entities:
    - {name: contract, type: primary, expr: event_id}
    - {name: order_version, type: foreign, expr: order_id, default_path_to: [customer, region]}
    - {name: subscription, type: foreign, expr: subscription_id}
  dimensions: [{name: ds, type: time, type_params: {time_granularity: day}}]
  measures: [{name: contract_count, agg: sum, expr: "1", create_metric: true}]
---
semantic_model:
  name: order_versions
  node_relation: {schema_name: $source_schema, alias: diamond_orders}
  primary_entity: order_history
  entities: [{name: order_version, type: natural, expr: order_id}, {name: customer, type: foreign, expr: customer_id}]
  dimensions:
    - name: valid_from
      type: time
      expr: "TIMESTAMP '2019-01-01'"
      type_params: {time_granularity: day, validity_params: {is_start: true}}
    - name: valid_to
      type: time
      expr: "CAST(NULL AS TIMESTAMP)"
      type_params: {time_granularity: day, validity_params: {is_end: true}}
---
semantic_model:
  name: levels
  node_relation: {schema_name: $source_schema, alias: diamond_customers}
  primary_entity: level_history
  entities: [{name: customer, type: natural, expr: customer_id}]
  dimensions:
    - {name: level, type: categorical, expr: "CASE WHEN country = 'US' THEN 'high' ELSE 'low' END"}
    - name: valid_from
      type: time
      expr: "TIMESTAMP '2019-01-01'"
      type_params: {time_granularity: day, validity_params: {is_start: true}}
    - name: valid_to
      type: time
      expr: "CAST(NULL AS TIMESTAMP)"
      type_params: {time_granularity: day, validity_params: {is_end: true}}
"""

_SUBSCRIPTION_PLANS_YAML = """
---
semantic_model:
  name: subscription_plans
  node_relation: {schema_name: $source_schema, alias: diamond_subscriptions}
  entities:
    - {name: subscription_plan, type: primary, expr: subscription_id}
    - {name: subscription, type: unique, expr: subscription_id}
    - {name: plan, type: foreign, expr: tier}
---
semantic_model:
  name: plans
  node_relation: {schema_name: $source_schema, alias: diamond_plans}
  entities: [{name: plan, type: primary, expr: plan_id}]
  dimensions: [{name: price, type: categorical}]
"""

_ORDER_PLANS_YAML = """
---
semantic_model:
  name: order_plans
  node_relation: {schema_name: $source_schema, alias: diamond_orders}
  entities:
    - {name: order_plan, type: primary, expr: order_id}
    - {name: order, type: unique, expr: order_id}
    - {name: plan, type: foreign, expr: "'silver'"}
"""

_NET_TOTAL_YAML = """
---
metric:
  name: net_total
  type: derived
  type_params: {expr: event_total - refund_total, metrics: [{name: event_total}, {name: refund_total}]}
"""

# Uses the same measure as `event_total`, so only the path is different.
_SUBSCRIPTION_EVENTS_YAML = """
---
metric:
  name: event_total_by_subscriber
  type: simple
  type_params: {measure: event_total}
  default_paths: {customer: subscription}
"""

# This is for the measure, so the path of the metric above isn't used.
_RUNNING_EVENTS_YAML = """
---
metric:
  name: running_event_total
  type: cumulative
  type_params: {measure: event_total}
"""

_US_EVENTS_YAML = """
---
metric:
  name: us_event_total
  type: simple
  type_params: {measure: event_total}
  filter: "{{ Dimension('customer__country') }} = 'US'"
"""

# Each of these has a row for every date, and the filter is applied again after those are added.
_IF_US = "filter: \"{{ Dimension('customer__country') }} = 'US'\""
_FILLED_EVENTS_YAML = f"""
---
metric:
  name: filled
  type: simple
  type_params: {{measure: {{name: event_total, fill_nulls_with: 0, join_to_timespine: true}}}}
---
metric:
  name: running
  type: cumulative
  type_params: {{cumulative_type_params: {{metric: {{name: filled}}, window: 2 days}}}}
---
metric:
  name: running_us
  type: cumulative
  type_params: {{cumulative_type_params: {{metric: {{name: filled}}, window: 2 days}}}}
  {_IF_US}
---
metric:
  name: previous_day
  type: derived
  type_params: {{expr: filled, metrics: [{{name: filled, offset_window: 1 day}}]}}
---
metric:
  name: previous_running
  type: derived
  type_params: {{expr: running, metrics: [{{name: running, offset_window: 1 day}}]}}
---
metric:
  name: filled_event_count
  type: simple
  type_params:
    metric_aggregation_params: {{semantic_model: events, agg: count}}
    expr: event_id
    fill_nulls_with: 0
    join_to_timespine: true
---
metric:
  name: filled_refund_count
  type: simple
  type_params:
    metric_aggregation_params: {{semantic_model: refunds, agg: count}}
    expr: refund_id
    fill_nulls_with: 0
    join_to_timespine: true
---
metric:
  name: refunded
  type: conversion
  type_params:
    conversion_type_params:
      base_metric: {{name: filled_event_count}}
      conversion_metric: {{name: filled_refund_count}}
      entity: order
      calculation: conversions
---
metric:
  name: refunded_us
  type: conversion
  type_params:
    conversion_type_params:
      base_metric: {{name: filled_event_count}}
      conversion_metric: {{name: filled_refund_count}}
      entity: order
      calculation: conversions
  {_IF_US}
"""

_COUNTRY_BY_ORDER = (("US", 3), ("FR", 4), ("DE", 8))
_COUNTRY_BY_SUBSCRIPTION = (("US", 8), ("FR", 5), ("DE", 2))


def _by(model_name: str, entity_name: str, target_names: str = "customer, region") -> Mapping[str, str]:
    """The settings to get to the given names through the entity, e.g. to the customer of an event through the order."""
    return {model_name: "", f"{model_name}.{entity_name}": f"default_path_to: [{target_names}]"}


# Without other settings, there is no default, so queries need the full name.
_NO_DEFAULT_PATHS = {
    "events": "no_default_path_to: [customer, region]",
    "refunds": "no_default_path_to: [customer, region]",
    "calls": "no_default_path_to: [region]",
    "tickets": "no_default_path_to: [buyer, customer, region]",
    "sales": "no_default_path_to: [region]",
}


def _no_default_paths(also_for: str) -> Mapping[str, str]:
    """The settings above for a manifest where there are also multiple paths to the given names."""
    return {model_name: setting.replace("]", f", {also_for}]") for model_name, setting in _NO_DEFAULT_PATHS.items()}


class _EngineFactory:
    """Creates an engine for the semantic models above, with the given settings.

    The settings are keyed by the semantic model or entity, e.g. `{"events.order": "default_path_to: [customer]"}`. They
    replace the ones in `_NO_DEFAULT_PATHS`.
    """

    def __init__(self, sql_client: SqlClient, source_schema: str) -> None:
        self._sql_client = sql_client
        self._source_schema = source_schema

    def create(self, settings: Mapping[str, str], extra_yaml: str = "", validate: bool = True) -> EhatEngine:
        return EhatEngineTestFixture.from_parameters(
            self._sql_client, self.create_manifest(settings, extra_yaml, validate)
        ).ehat_engine

    def create_manifest(
        self, settings: Mapping[str, str], extra_yaml: str = "", validate: bool = True
    ) -> PydanticSemanticManifest:
        contents = _MANIFEST_YAML + extra_yaml
        settings = {**_NO_DEFAULT_PATHS, **settings}
        # Without a setting, the field isn't in the YAML. Longer names are first, as `$events` is also in `$events.order`.
        for name in (
            "events.order",
            "events.subscription",
            "events",
            "refunds.order",
            "refunds.subscription",
            "refunds",
            "calls.order",
            "calls",
            "order_details.role",
            "order_details",
            "orders.customer",
            "orders",
            "tickets.sale",
            "tickets",
            "sales.buyer",
            "sales.seller",
            "sales",
        ):
            prefix = ", " if "." in name and name in settings else ""
            contents = contents.replace(f"${name}", prefix + settings.get(name, ""))
        manifest = parse_yaml_files_to_validation_ready_semantic_manifest(
            [
                YamlConfigFile(
                    filepath="diamond_paths.yaml", contents=contents.replace("$source_schema", self._source_schema)
                )
            ]
        ).semantic_manifest
        if validate:
            SemanticManifestValidator[PydanticSemanticManifest]().checked_validations(manifest)
        # Manifests are also loaded from JSON, so the settings have to be in there as well.
        return PydanticSemanticManifest.parse_raw(manifest.json())


@pytest.fixture(scope="module")
def engine_factory(  # noqa: D103
    sql_client: SqlClient, create_source_tables: bool, ehat_test_configuration: EhatTestConfiguration
) -> _EngineFactory:
    source_schema = ehat_test_configuration.ehat_source_schema
    for table_name, rows in _TABLES.items():
        table = f"{source_schema}.diamond_{table_name}"
        sql_client.execute(f"DROP TABLE IF EXISTS {table}")
        sql_client.execute(
            f"CREATE TABLE {table} AS WITH source_rows {textwrap.dedent(rows).strip()} SELECT * FROM source_rows"
        )
    return _EngineFactory(sql_client, source_schema)


_Row = Tuple[Optional[str | int | datetime], ...]


def _check_rows(
    engine: EhatEngine,
    metric_names: Tuple[str, ...],
    group_by_names: Tuple[str, ...],
    expected_columns: Tuple[str, ...],
    expected_rows: Tuple[_Row, ...],
    where_constraints: Tuple[str, ...] = (),
    order_by_names: Tuple[str, ...] = (),
) -> None:
    for level in (SqlOptimizationLevel.O0, SqlOptimizationLevel.O5):
        result = engine.query(
            EhatQueryRequest.create(
                metric_names=metric_names,
                group_by_names=group_by_names,
                where_constraints=where_constraints,
                order_by_names=order_by_names,
                sql_optimization_level=level,
                output_column_order_mode=OutputColumnOrderMode.INPUT_ORDER,
            )
        ).result_df
        if result is None:
            pytest.fail(f"With {level}, there is no result")
        rows = tuple(result.rows) if order_by_names else tuple(sorted(result.rows, key=str))
        if rows != (expected_rows if order_by_names else tuple(sorted(expected_rows, key=str))):
            pytest.fail(f"With {level}, expected {expected_rows}, got {result.rows}")
        if tuple(result.column_names) != expected_columns:
            pytest.fail(f"With {level}, got columns {result.column_names}")


def _get_candidate_paths(
    engine: EhatEngine,
    metric_names: Tuple[str, ...],
    group_by_names: Tuple[str, ...] = (),
    where_constraints: Tuple[str, ...] = (),
    order_by_names: Tuple[str, ...] = (),
) -> Tuple[str, ...]:
    """Run a query that should fail, and return the candidates in the issue. The message should have them as well."""
    with pytest.raises(InvalidQueryException) as exception_info:
        engine.explain(
            EhatQueryRequest.create(
                metric_names=metric_names,
                group_by_names=group_by_names,
                where_constraints=where_constraints,
                order_by_names=order_by_names,
            )
        )
    input_to_issue_set = exception_info.value.input_to_issue_set
    if input_to_issue_set is None:
        pytest.fail("There are no issues in the exception")
    candidate_paths = {issue.candidate_paths for item in input_to_issue_set.items for issue in item.issue_set.issues}
    if len(candidate_paths) != 1:
        pytest.fail(f"Expected the same candidates in all issues, got {candidate_paths}")
    result = candidate_paths.pop()
    for name in result:
        assert name in str(exception_info.value)
    return result


def test_default_entity_path(engine_factory: _EngineFactory) -> None:
    """The default path is used for a short name, and the other path is available with its full name."""
    engine = engine_factory.create(_by("events", "order"))
    metric = ("event_total",)

    # The column has the name from the query.
    for name in ("customer__country", "order__customer__country"):
        _check_rows(engine, metric, (name,), (name,) + metric, _COUNTRY_BY_ORDER)
    _check_rows(
        engine,
        metric,
        ("subscription__customer__country",),
        ("subscription__customer__country", "event_total"),
        _COUNTRY_BY_SUBSCRIPTION,
    )
    _check_rows(
        engine,
        metric,
        ("customer__country", "subscription__customer__country"),
        ("customer__country", "subscription__customer__country", "event_total"),
        (("US", "FR", 1), ("US", "DE", 2), ("FR", "FR", 4), ("DE", "US", 8)),
    )
    # The entity itself.
    _check_rows(engine, metric, ("customer",), ("customer", "event_total"), (("c1", 3), ("c2", 4), ("c3", 8)))
    # The amount for the French customer is 4 with the order, and 5 with the subscription.
    _check_rows(engine, metric, (), ("event_total",), ((4,),), ("{{ Dimension('customer__country') }} = 'FR'",))
    _check_rows(engine, metric, (), ("event_total",), ((4,),), ("{{ Entity('customer') }} = 'c2'",))
    _check_rows(
        engine,
        metric,
        ("customer__country",),
        ("customer__country", "event_total"),
        (("US", 3), ("FR", 4), ("DE", 8)),
        order_by_names=("-customer__country",),
    )
    # The order-by item is one of two that end with `customer__country`.
    _check_rows(
        engine,
        metric,
        ("subscription__customer__country", "customer__country"),
        ("subscription__customer__country", "customer__country", "event_total"),
        (("DE", "US", 2), ("FR", "US", 1), ("FR", "FR", 4), ("US", "DE", 8)),
        order_by_names=("-customer__country", "subscription__customer__country"),
    )


@pytest.mark.parametrize(
    "metric_name, group_by_names, where_constraint, expected_other_paths",
    (
        pytest.param(
            "event_total",
            ("customer__country", "metric_time"),
            None,
            (("order__customer__country", ("subscription__customer__country",)),),
            id="group_by",
        ),
        pytest.param(
            "event_total",
            ("customer",),
            "{{ Dimension('customer__country') }} = 'US' AND {{ Entity('customer') }} = 'c1'",
            (
                ("order__customer", ("subscription__customer",)),
                ("order__customer__country", ("subscription__customer__country",)),
            ),
            id="filter",
        ),
        pytest.param(
            "customer_count",
            (),
            "{{ Metric('event_total', group_by=['customer']) }} > 7",
            (("order__customer", ("subscription__customer",)),),
            id="metric_in_filter",
        ),
        pytest.param(
            "event_total",
            ("EACH(customer__calls.call)",),
            None,
            (("order__customer", ("subscription__customer",)),),
            id="each",
        ),
        pytest.param("event_total", ("order__customer__country",), None, (), id="full_name"),
        pytest.param("event_total", ("subscription__tier",), None, (), id="one_path"),
        pytest.param(
            "call_minutes",
            ("customer__country",),
            None,
            (("customer__country", ("order__customer__country",)),),
            id="own_key",
        ),
        pytest.param("us_event_total", (), None, (), id="filter_in_metric"),
        pytest.param(None, ("customer__country",), None, (), id="no_metric"),
        pytest.param(
            None,
            ("customer",),
            "{{ Metric('event_total', group_by=['customer']) }} > 7",
            (("order__customer", ("subscription__customer",)),),
            id="no_metric_with_metric_in_filter",
        ),
    ),
)
def test_other_paths(
    engine_factory: _EngineFactory,
    metric_name: Optional[str],
    group_by_names: Tuple[str, ...],
    where_constraint: Optional[str],
    expected_other_paths: Tuple[Tuple[str, Tuple[str, ...]], ...],
) -> None:
    """The result has the paths that weren't used for the names in the query."""
    engine = engine_factory.create(_by("events", "order"), extra_yaml=_US_EVENTS_YAML)
    request = EhatQueryRequest.create(
        metric_names=(metric_name,) if metric_name is not None else None,
        group_by_names=group_by_names,
        where_constraints=(where_constraint,) if where_constraint is not None else None,
    )
    for other_paths in (engine.query(request).other_paths, engine.explain(request).other_paths):
        assert tuple((item.full_name, item.other_full_names) for item in other_paths) == expected_other_paths
        for item in other_paths:
            assert item.full_name.endswith(item.name)


def test_other_paths_for_order_by(engine_factory: _EngineFactory) -> None:
    """The short name is only in `order_by`, and it's for an item with a full name."""
    request = EhatQueryRequest.create(
        metric_names=("event_total",),
        group_by_names=("order__customer__country",),
        order_by_names=("-customer__country",),
    )
    (other_paths,) = engine_factory.create(_by("events", "order")).query(request).other_paths
    assert other_paths.full_name == "order__customer__country"
    assert other_paths.other_full_names == ("subscription__customer__country",)


def test_order_by_with_other_grain(engine_factory: _EngineFactory) -> None:
    """The short name is also in the query, but with another grain. All customers are from January."""
    names = ("customer__ds__month", "order__customer__ds__day")
    _check_rows(
        engine_factory.create(_by("events", "order")),
        ("event_total",),
        names,
        names + ("event_total",),
        ((datetime(2020, 1, 1), datetime(2020, 1, 2), 4), (datetime(2020, 1, 1), datetime(2020, 1, 1), 11)),
        order_by_names=("-customer__ds__day",),
    )


def test_lists_without_metrics(engine_factory: _EngineFactory) -> None:  # noqa: D103
    engine = engine_factory.create({})
    assert engine.simple_dimensions_for_metrics([]) == []
    assert engine.entities_for_metrics([]) == []
    assert engine.list_collections([]) == []


def test_other_default_entity_path(engine_factory: _EngineFactory) -> None:
    """With the other path as the default, the same query has the other customers."""
    engine = engine_factory.create(_by("events", "subscription"))
    _check_rows(
        engine,
        ("event_total",),
        ("customer__country",),
        ("customer__country", "event_total"),
        _COUNTRY_BY_SUBSCRIPTION,
    )


def test_exact_name_is_used_before_default_path(engine_factory: _EngineFactory) -> None:
    """`calls` has its own `customer`, so the default path for that isn't used."""
    engine = engine_factory.create(_by("calls", "order", "region"))
    _check_rows(engine, ("call_minutes",), ("customer__country",), ("customer__country", "call_minutes"), (("DE", 30),))
    _check_rows(
        engine,
        ("call_minutes",),
        ("order__customer__country",),
        ("order__customer__country", "call_minutes"),
        (("US", 10), ("FR", 20)),
    )


def test_candidates_without_default_path(engine_factory: _EngineFactory) -> None:
    """Without settings, the query fails with the names to choose from, and each of them works."""
    engine = engine_factory.create({})
    candidate_paths = ("order__customer__country", "subscription__customer__country")
    assert _get_candidate_paths(engine, ("event_total",), ("customer__country",)) == candidate_paths
    assert (
        _get_candidate_paths(engine, ("event_total",), (), ("{{ Dimension('customer__country') }} = 'FR'",))
        == candidate_paths
    )
    for name, rows in zip(candidate_paths, (_COUNTRY_BY_ORDER, _COUNTRY_BY_SUBSCRIPTION)):
        _check_rows(engine, ("event_total",), (name,), (name, "event_total"), rows)

    entity_candidate_paths = ("order__customer", "subscription__customer")
    assert _get_candidate_paths(engine, ("event_total",), ("customer",)) == entity_candidate_paths
    for name, entity_rows in zip(
        entity_candidate_paths, ((("c1", 3), ("c2", 4), ("c3", 8)), (("c1", 8), ("c2", 5), ("c3", 2)))
    ):
        _check_rows(engine, ("event_total",), (name,), (name, "event_total"), entity_rows)


@pytest.mark.parametrize(
    "filter_template, short_name, candidate_paths_and_totals",
    (
        pytest.param(
            "{{ Dimension('$name') }} = 'FR'",
            "customer__country",
            (("order__customer__country", 4), ("subscription__customer__country", 5)),
            id="dimension",
        ),
        pytest.param(
            "{{ TimeDimension('$name') }} = '2020-01-02'",
            "customer__ds",
            (("order__customer__ds__day", 4), ("subscription__customer__ds__day", 5)),
            id="time_dimension",
        ),
        pytest.param(
            "{{ Dimension('$name') }} = '2020-01-02'",
            "customer__ds",
            (("order__customer__ds__day", 4), ("subscription__customer__ds__day", 5)),
            id="time_dimension_as_dimension",
        ),
        # The names have the grain as well, and all customers are from January.
        pytest.param(
            "{{ Dimension('$name').grain('month') }} = '2020-01-01'",
            "customer__ds",
            (("order__customer__ds__month", 15), ("subscription__customer__ds__month", 15)),
            id="time_dimension_with_grain",
        ),
        pytest.param(
            "{{ Entity('$name') }} = 'c2'",
            "customer",
            (("order__customer", 4), ("subscription__customer", 5)),
            id="entity",
        ),
    ),
)
def test_candidates_in_filter(
    engine_factory: _EngineFactory,
    filter_template: str,
    short_name: str,
    candidate_paths_and_totals: Tuple[Tuple[str, int], ...],
) -> None:
    """The candidates for a name in a filter work when they replace that name."""
    engine = engine_factory.create({})
    metric = ("event_total",)
    candidate_paths = tuple(name for name, _ in candidate_paths_and_totals)
    where_constraint = filter_template.replace("$name", short_name)
    assert _get_candidate_paths(engine, metric, (), (where_constraint,)) == candidate_paths
    for name, total in candidate_paths_and_totals:
        _check_rows(
            engine, metric, (), metric, ((total,),), where_constraints=(filter_template.replace("$name", name),)
        )


def test_metric_with_other_default_path(engine_factory: _EngineFactory) -> None:
    """`default_paths` of a metric replaces the default for that metric, and only for the names that it has."""
    engine = engine_factory.create(_by("events", "order"), extra_yaml=_SUBSCRIPTION_EVENTS_YAML)
    metric = ("event_total_by_subscriber",)
    country = ("customer__country",)
    _check_rows(engine, metric, country, country + metric, _COUNTRY_BY_SUBSCRIPTION)
    _check_rows(engine, metric, ("customer",), ("customer",) + metric, (("c1", 8), ("c2", 5), ("c3", 2)))
    _check_rows(engine, metric, (), metric, ((5,),), ("{{ Dimension('customer__country') }} = 'FR'",))
    _check_rows(
        engine,
        metric,
        country,
        country + metric,
        (("US", 8), ("FR", 5), ("DE", 2)),
        order_by_names=("-customer__country",),
    )
    _check_rows(
        engine,
        ("customer_count",),
        ("customer",),
        ("customer", "customer_count"),
        (("c1", 1),),
        where_constraints=("{{ Metric('event_total_by_subscriber', group_by=['customer']) }} > 7",),
    )
    # The region is still the one of the order.
    _check_rows(engine, metric, ("region",), ("region",) + metric, (("west", 3), ("east", 12)))

    # The other metric has the same measure, and still uses the order.
    _check_rows(engine, ("event_total",), country, country + ("event_total",), _COUNTRY_BY_ORDER)
    metrics = ("event_total",) + metric
    _check_rows(engine, metrics, country, country + metrics, (("US", 3, 8), ("FR", 4, 5), ("DE", 8, 2)))
    # Both metrics need the same joins here, and only differ in what the short name is.
    names = country + ("order__customer__country", "subscription__customer__country")
    _check_rows(
        engine,
        metrics,
        names,
        names + metrics,
        (
            ("US", "US", "FR", 1, None),
            ("US", "US", "DE", 2, None),
            ("FR", "FR", "FR", 4, 4),
            ("DE", "DE", "US", 8, None),
            ("FR", "US", "FR", None, 1),
            ("DE", "US", "DE", None, 2),
            ("US", "DE", "US", None, 8),
        ),
    )
    path = ("subscription__customer__country",)
    _check_rows(engine, metrics, path, path + metrics, (("US", 8, 8), ("FR", 5, 5), ("DE", 2, 2)))
    # The short name is for another customer in each metric, so it isn't the name of this column.
    with pytest.raises(InvalidQueryException, match="order-by"):
        engine.explain(
            EhatQueryRequest.create(
                metric_names=metrics,
                group_by_names=("order__customer__country",),
                order_by_names=country,
            )
        )


def test_metric_for_the_same_measure(engine_factory: _EngineFactory) -> None:
    """The input of a cumulative metric is a measure, so it doesn't use `default_paths` of a metric for that measure."""
    extra_yaml = _SUBSCRIPTION_EVENTS_YAML + _RUNNING_EVENTS_YAML
    metric = ("running_event_total",)
    _check_rows(
        engine_factory.create(_by("events", "order"), extra_yaml=extra_yaml),
        metric,
        ("customer__country",),
        ("customer__country",) + metric,
        _COUNTRY_BY_ORDER,
    )
    assert _get_candidate_paths(engine_factory.create({}, extra_yaml=extra_yaml), metric, ("customer__country",)) == (
        "order__customer__country",
        "subscription__customer__country",
    )


def test_only_the_start_of_a_name_is_optional(engine_factory: _EngineFactory) -> None:
    """`order__region` isn't a name, as an order doesn't have a region. It's the one of the customer."""
    engine = engine_factory.create(_by("events", "order"))
    metric, full_name = ("event_total",), "order__customer__region"
    rows = (("west", 3), ("east", 12))
    for name in ("region", "customer__region", full_name):
        _check_rows(engine, metric, (name,), (name,) + metric, rows)
    assert _get_candidate_paths(engine, metric, ("order__region",)) == ()


def test_same_unique_key_in_multiple_semantic_models(engine_factory: _EngineFactory) -> None:
    """Both semantic models have an email, which can't have a role. A query by it is an error, and others work."""
    emails_yaml = """
---
semantic_model:
  name: $name
  node_relation: {schema_name: $source_schema, alias: diamond_customers}
  entities:
    - {name: $name_id, type: primary, expr: customer_id}
    - {name: customer, type: unique, expr: customer_id}
    - {name: email, type: unique, expr: $expr}
"""
    extra_yaml = emails_yaml.replace("$name", "contact").replace("$expr", "customer_id") + emails_yaml.replace(
        "$name", "login"
    ).replace("$expr", "country")
    engine = engine_factory.create(_no_default_paths(also_for="contact_id, login_id, email"), extra_yaml=extra_yaml)
    metric = ("call_minutes",)
    assert _get_candidate_paths(engine, metric, ("customer__email",)) == ()
    _check_rows(engine, metric, ("customer__country",), ("customer__country",) + metric, (("DE", 30),))


def test_rows_of_another_semantic_model(engine_factory: _EngineFactory) -> None:
    """`EXISTS` and `EACH` start with an entity, which has the same path as in a group-by item. Only c3 has calls."""
    metric, each_call = ("event_total",), "EACH(customer__calls.call)"
    exists = ("EXISTS(customer__calls)",)
    candidate_paths = ("order__customer", "subscription__customer")
    engine = engine_factory.create({})
    assert _get_candidate_paths(engine, metric, (each_call,)) == candidate_paths
    assert _get_candidate_paths(engine, metric, (), exists) == candidate_paths

    for entity_name, total in (("order", 8), ("subscription", 2)):
        engine = engine_factory.create(_by("events", entity_name))
        _check_rows(engine, metric, (), metric, ((total,),), where_constraints=exists)
        _check_rows(
            engine,
            metric,
            (each_call,),
            ("each_customer__calls__call",) + metric,
            (("p1", total), ("p2", total)),
            exists,
        )


def test_other_metrics_do_not_choose_the_path(engine_factory: _EngineFactory) -> None:
    """Without a default for events, the one for refunds isn't used for them."""
    engine = engine_factory.create(_by("refunds", "subscription"))
    names = ("order__customer__country", "subscription__customer__country")
    for metrics in (("event_total",), ("event_total", "refund_total"), ("refund_total", "event_total")):
        assert _get_candidate_paths(engine, metrics, ("customer__country",)) == names
    _check_rows(
        engine,
        ("refund_total",),
        ("customer__country",),
        ("customer__country", "refund_total"),
        (("FR", 100), ("DE", 200)),
    )


def test_missing_dimension_does_not_choose_the_path(engine_factory: _EngineFactory) -> None:
    """If the default path doesn't have a dimension, it's an error, as the other path has it for another customer."""
    engine = engine_factory.create({}, extra_yaml=_CONTRACTS_YAML)
    metric, other_path = ("contract_count",), "subscription__customer__level"
    _check_rows(
        engine,
        metric,
        ("customer__country",),
        ("customer__country",) + metric,
        (("US", 2), ("FR", 1), ("DE", 1)),
    )
    assert _get_candidate_paths(engine, metric, ("customer__level",)) == (other_path,)
    assert _get_candidate_paths(engine, metric, (), ("{{ Dimension('customer__level') }} = 'high'",)) == (other_path,)
    _check_rows(engine, metric, (other_path,), (other_path,) + metric, (("high", 1), ("low", 3)))


def test_new_key_does_not_change_a_short_name(engine_factory: _EngineFactory) -> None:
    """When orders get a plan as well, events need a decision before `plan__price` can be used again."""
    metric = ("event_total",)
    settings = _by("events", "order")
    path = "subscription__plan__price"
    engine = engine_factory.create(settings, extra_yaml=_SUBSCRIPTION_PLANS_YAML)
    _check_rows(engine, metric, ("plan__price",), ("plan__price",) + metric, ((20, 13), (10, 2)))

    extra_yaml = _SUBSCRIPTION_PLANS_YAML + _ORDER_PLANS_YAML
    with pytest.raises(
        SemanticManifestValidationException,
        match="`events` has multiple paths to `plan`: through `order`, `subscription`",
    ):
        engine_factory.create(settings, extra_yaml=extra_yaml)
    engine = engine_factory.create(settings, extra_yaml=extra_yaml, validate=False)
    assert _get_candidate_paths(engine, metric, ("plan__price",)) == ("order__plan__price", path)

    # Each name can have its own path.
    settings = {
        "events": "",
        "events.order": "default_path_to: [customer, region]",
        "events.subscription": "default_path_to: [plan]",
        "refunds": "no_default_path_to: [customer, region, plan]",
    }
    engine = engine_factory.create(settings, extra_yaml=extra_yaml)
    _check_rows(
        engine,
        metric,
        ("plan__price", "customer__country"),
        ("plan__price", "customer__country") + metric,
        ((20, "US", 1), (10, "US", 2), (20, "FR", 4), (20, "DE", 8)),
    )


_CONVERSION_YAML = """
---
metric:
  name: event_count
  type: simple
  type_params: {metric_aggregation_params: {semantic_model: events, agg: count}, expr: event_id}
---
metric:
  name: refund_count
  type: simple
  type_params: {metric_aggregation_params: {semantic_model: refunds, agg: count}, expr: refund_id}
---
metric:
  name: refunded_events
  type: conversion
  type_params:
    conversion_type_params:
      base_metric: {name: event_count}
      conversion_metric: {name: refund_count}
      entity: order
      calculation: conversions
"""


def test_metrics_of_each_type(engine_factory: _EngineFactory) -> None:
    """A short name has the same rows as its full name, at each time grain and with filters."""
    extra_yaml = _RUNNING_EVENTS_YAML + _CONVERSION_YAML + _NET_TOTAL_YAML
    engine = engine_factory.create({**_by("events", "order"), **_by("refunds", "order")}, extra_yaml=extra_yaml)
    for metric_name in ("event_total", "running_event_total", "refunded_events", "net_total"):
        for group_by_names, where_constraint in (
            (("metric_time__day", "$name__country"), None),
            (("$name", "$name__ds__month"), None),
            (("metric_time__month",), "{{ Dimension('$name__country') }} != 'US'"),
            (("$name__region",), "{{ TimeDimension('$name__ds', 'day') }} = '2020-01-01'"),
            (("$name__country", "subscription__customer"), "{{ Entity('$name') }} != 'c1'"),
        ):
            rows = []
            for name, level in itertools.product(
                ("customer", "order__customer"), (SqlOptimizationLevel.O0, SqlOptimizationLevel.O5)
            ):
                result = engine.query(
                    EhatQueryRequest.create(
                        metric_names=(metric_name,),
                        group_by_names=tuple(item.replace("$name", name) for item in group_by_names),
                        where_constraints=(
                            None if where_constraint is None else (where_constraint.replace("$name", name),)
                        ),
                        sql_optimization_level=level,
                        output_column_order_mode=OutputColumnOrderMode.INPUT_ORDER,
                    )
                ).result_df
                assert result is not None and len(result.rows) > 0
                rows.append(sorted(result.rows, key=str))
            assert all(other_rows == rows[0] for other_rows in rows), (metric_name, group_by_names)


def test_metrics_with_and_without_own_key(engine_factory: _EngineFactory) -> None:
    """Orders have a customer, and events only have the one of the order. So these had no common name for a customer."""
    metrics = ("event_total", "order_count")
    country = ("customer__country",)
    engine = engine_factory.create(_by("events", "subscription"))
    _check_rows(engine, metrics, country, country + metrics, (("US", 8, 1), ("FR", 5, 1), ("DE", 2, 1)))
    _check_rows(engine, metrics, (), metrics, ((5, 1),), ("{{ Dimension('customer__country') }} = 'FR'",))

    result = engine.explain(EhatQueryRequest.create(metric_names=metrics, group_by_names=country))
    assert result.other_paths == (
        OtherPaths(
            name="customer__country",
            metric_names=("event_total",),
            full_name="subscription__customer__country",
            other_full_names=("order__customer__country",),
        ),
    )
    listed_names = {item.default_search_and_sort_attribute for item in engine.list_group_bys(list(metrics))}
    assert "customer__country" in listed_names
    # For events, `customer` is the one of the subscription.
    collection_names = {collection.dunder_name for collection in engine.list_collections(list(metrics))}
    assert {"customer__calls", "order__customer__calls"}.issubset(collection_names)
    # Without a default for events, the name isn't clear. Orders don't have the full names of events.
    engine = engine_factory.create({})
    assert "customer__country" not in {
        item.default_search_and_sort_attribute for item in engine.list_group_bys(list(metrics))
    }
    assert _get_candidate_paths(engine, metrics, country) == ()


def test_rows_of_another_semantic_model_with_different_paths(engine_factory: _EngineFactory) -> None:
    """`EXISTS` and `EACH` use the customer of each metric as well. Only c3 has calls."""
    metrics, each_call, exists = (
        ("event_total", "refund_total"),
        "EACH(customer__calls.call)",
        "EXISTS(customer__calls)",
    )
    engine = engine_factory.create({**_by("events", "order"), **_by("refunds", "subscription")})
    _check_rows(engine, metrics, (), metrics, ((8, 200),), (exists,))
    rows = (("p1", 8, 200), ("p2", 8, 200))
    _check_rows(engine, metrics, (each_call,), ("each_customer__calls__call",) + metrics, rows, (exists,))
    # For an event, both are about the same calls. For a refund, they aren't, so there is no meaning that fits both metrics.
    each_order = "EACH(order__customer__calls.order)"
    columns = ("each_customer__calls__call", "each_order__customer__calls__order", "event_total")
    _check_rows(
        engine, ("event_total",), (each_call, each_order), columns, (("p1", "o1", 8), ("p2", "o2", 8)), (exists,)
    )
    with pytest.raises(InvalidQueryException, match="are for the same rows in some of the metrics, but not in all"):
        engine.explain(EhatQueryRequest.create(metric_names=metrics, group_by_names=(each_call, each_order)))

    # The `customer` is the seller.
    sale_count = ("sale_count",)
    engine = engine_factory.create(_by("sales", "seller"), extra_yaml=_TICKETS_YAML)
    _check_rows(engine, sale_count, (), sale_count, ((1,),), (exists,))
    _check_rows(
        engine,
        sale_count,
        (each_call,),
        ("each_customer__calls__call",) + sale_count,
        (("p1", 1), ("p2", 1)),
        (exists,),
    )
    # The `customer` is the buyer. A gift would count under each of the gifts of its buyer.
    gifts_yaml = _GIFTS_YAML.replace("expr: buyer_id", "expr: buyer_id, default_path_to: [customer]")
    engine = engine_factory.create({}, extra_yaml=gifts_yaml)
    with pytest.raises(InvalidQueryException, match="already has one of `customer__gifts` for each row"):
        engine.explain(
            EhatQueryRequest.create(metric_names=("gift_count",), group_by_names=("EACH(customer__gifts.gift)",))
        )
    for metric_names, is_listed in ((["customer_count"], True), (["customer_count", "gift_count"], False)):
        names = {item.default_search_and_sort_attribute for item in engine.list_group_bys(metric_names)}
        assert ("EACH(customer__gifts.gift)" in names) == is_listed


def test_grain_in_filter(engine_factory: _EngineFactory) -> None:
    """`Dimension` uses the grain in a full name. All customers are from January, but c2 isn't from the 1st."""
    engine = engine_factory.create({})
    metric = ("event_total",)
    for item, total in (
        ("TimeDimension('order__customer__ds__month')", 15),
        ("Dimension('order__customer__ds').grain('month')", 15),
        ("Dimension('order__customer__ds__month')", 15),
        ("Dimension('order__customer__ds__month').grain('month')", 15),
        ("Dimension('order__customer__ds__day')", 11),
        ("Dimension('order__customer__ds')", 11),
    ):
        _check_rows(engine, metric, (), metric, ((total,),), where_constraints=(f"{{{{ {item} }}}} = '2020-01-01'",))

    with pytest.raises(InvalidQueryException, match="Received different grains"):
        engine.explain(
            EhatQueryRequest.create(
                metric_names=metric,
                where_constraints=("{{ Dimension('order__customer__ds__month').grain('day') }} = '2020-01-01'",),
            )
        )


def test_metrics_with_different_default_paths(engine_factory: _EngineFactory) -> None:
    """Each metric uses its own path for a short name, and a full name is the same path for all of them."""
    metrics = ("event_total", "refund_total")

    engine = engine_factory.create({**_by("events", "order"), **_by("refunds", "subscription")})
    candidate_paths = ("order__customer__country", "subscription__customer__country")
    country = ("customer__country",)
    _check_rows(engine, metrics, country, country + metrics, (("US", 3, None), ("FR", 4, 100), ("DE", 8, 200)))
    _check_rows(engine, metrics, (), metrics, ((4, 100),), ("{{ Dimension('customer__country') }} = 'FR'",))
    rows_for_name = {
        "order__customer__country": (("US", 3, 100), ("FR", 4, None), ("DE", 8, 200)),
        "subscription__customer__country": (("US", 8, None), ("FR", 5, 100), ("DE", 2, 200)),
    }
    for name in candidate_paths:
        _check_rows(engine, metrics, (name,), (name,) + metrics, rows_for_name[name])

    # The entity itself.
    entity_candidate_paths = ("order__customer", "subscription__customer")
    _check_rows(
        engine,
        metrics,
        ("customer",),
        ("customer",) + metrics,
        (("c3", 8, 200), ("c2", 4, 100), ("c1", 3, None)),
        order_by_names=("-customer",),
    )
    entity_rows_for_name = {
        "order__customer": (("c1", 3, 100), ("c2", 4, None), ("c3", 8, 200)),
        "subscription__customer": (("c1", 8, None), ("c2", 5, 100), ("c3", 2, 200)),
    }
    for name in entity_candidate_paths:
        _check_rows(engine, metrics, (name,), (name,) + metrics, entity_rows_for_name[name])

    # The name in `order_by` is for neither item in the query, as those have one path for both metrics.
    for short_name, names in (("customer__country", candidate_paths), ("customer", entity_candidate_paths)):
        assert _get_candidate_paths(engine, metrics, names, order_by_names=(short_name,)) == names
    # Another item with a shorter path, such as `customer__region`, doesn't change that.
    group_by_names = ("customer__region", "order__customer__country")
    assert _get_candidate_paths(engine, ("call_minutes",), group_by_names, order_by_names=("customer__country",)) == (
        "order__customer__country",
    )
    _check_rows(
        engine,
        ("event_total",),
        candidate_paths,
        candidate_paths + ("event_total",),
        (("US", "DE", 2), ("US", "FR", 1), ("FR", "FR", 4), ("DE", "US", 8)),
        order_by_names=("-order__customer__country", "subscription__customer__country"),
    )

    engine = engine_factory.create({**_by("events", "order"), **_by("refunds", "order")})
    _check_rows(
        engine,
        metrics,
        ("customer__country",),
        ("customer__country",) + metrics,
        rows_for_name["order__customer__country"],
    )


def test_metric_in_filter(engine_factory: _EngineFactory) -> None:
    """The `group_by` of a metric in a filter can have a full name."""
    # With the customer of the subscription, `west` has a total of 8 and `east` has 7.
    _check_rows(
        engine_factory.create({}),
        ("customer_count",),
        ("region",),
        ("region", "customer_count"),
        (("west", 1),),
        where_constraints=("{{ Metric('event_total', group_by=['subscription__customer__region']) }} > 7",),
    )


def test_default_path_for_metric_in_filter(engine_factory: _EngineFactory) -> None:
    """The name in `group_by` of a metric in a filter uses the default path of the semantic model of that metric."""
    query = (("customer_count",), ("customer",), ("customer", "customer_count"))
    by_customer = "{{ Metric('$metric', group_by=['$name']) }}"
    event_filter = by_customer.replace("$metric", "event_total") + " > 7"

    # The total by customer is over 7 for `c3` with the order, and for `c1` with the subscription.
    rows_for_name = {"order__customer": (("c3", 1),), "subscription__customer": (("c1", 1),)}
    candidate_paths = ("order__customer", "subscription__customer")
    engine = engine_factory.create({})
    assert _get_candidate_paths(engine, *query[:2], (event_filter.replace("$name", "customer"),)) == candidate_paths
    for name in candidate_paths:
        _check_rows(engine, *query, rows_for_name[name], where_constraints=(event_filter.replace("$name", name),))

    # The default path of another metric in the query isn't used.
    engine = engine_factory.create(_by("calls", "order", "region"))
    where_constraints = (event_filter.replace("$name", "customer"),)
    assert _get_candidate_paths(engine, ("call_minutes",), (), where_constraints) == candidate_paths

    for entity_name, name in (("order", "order__customer"), ("subscription", "subscription__customer")):
        _check_rows(
            engine_factory.create(_by("events", entity_name)),
            *query,
            rows_for_name[name],
            where_constraints=(event_filter.replace("$name", "customer"),),
        )

    # By the customer of the order, the net total is -97 for `c1` and -192 for `c3`. `c2` has no refunds.
    net_filter = by_customer.replace("$metric", "net_total").replace("$name", "customer") + " > -100"
    engine = engine_factory.create({**_by("events", "order"), **_by("refunds", "order")}, extra_yaml=_NET_TOTAL_YAML)
    _check_rows(engine, *query, (("c1", 1),), where_constraints=(net_filter,))
    engine = engine_factory.create(
        {**_by("events", "order"), **_by("refunds", "subscription")}, extra_yaml=_NET_TOTAL_YAML
    )
    assert _get_candidate_paths(engine, *query[:2], (net_filter,)) == candidate_paths


def test_default_role_for_metric_in_filter(engine_factory: _EngineFactory) -> None:
    """The default for a customer is a role, so the queried metric has to use the same role for a customer."""
    metric_filter = "{{ Metric('sale_count', group_by=['$name']) }} > 0"
    short_filter = (metric_filter.replace("$name", "customer"),)
    extra_yaml = _TICKETS_YAML + _GIFTS_YAML + _RESALES_YAML
    for role, other_role in (("buyer", "seller"), ("seller", "buyer")):
        engine = engine_factory.create(_by("sales", role), extra_yaml=extra_yaml)
        _check_rows(engine, ("sale_count",), (), ("sale_count",), ((2,),), short_filter)
        request = EhatQueryRequest.create(metric_names=("sale_count",), where_constraints=short_filter)
        (other_paths,) = engine.explain(request).other_paths
        assert (other_paths.full_name, other_paths.other_full_names) == (role, (other_role,))

    # The customers and the resales have their own `customer`, and the one of a gift isn't clear.
    engine = engine_factory.create(_by("sales", "buyer"), extra_yaml=extra_yaml)
    assert _get_candidate_paths(engine, ("customer_count",), (), short_filter) == (
        "buyer__customer",
        "seller__customer",
    )
    assert _get_candidate_paths(engine, ("gift_count",), (), short_filter) == ("buyer", "sale__buyer")
    assert _get_candidate_paths(engine, ("resale_count",), (), short_filter) == (
        "buyer",
        "buyer__customer",
        "sale__buyer",
        "seller__customer",
    )
    # The customer of a resale is the seller. c2 is a buyer and a seller, c1 is only a buyer and c3 only a seller.
    for name, count in (("buyer", 2), ("buyer__customer", 1), ("seller__customer", 2)):
        where_constraints = (metric_filter.replace("$name", name),)
        _check_rows(engine, ("resale_count",), (), ("resale_count",), ((count,),), where_constraints)

    # With the same default for gifts, the name is clear. They don't have a seller, so that isn't another path.
    gifts_yaml = _GIFTS_YAML.replace("expr: buyer_id", "expr: buyer_id, default_path_to: [customer]")
    engine = engine_factory.create(_by("sales", "buyer"), extra_yaml=_TICKETS_YAML + gifts_yaml)
    _check_rows(engine, ("gift_count",), (), ("gift_count",), ((2,),), short_filter)
    request = EhatQueryRequest.create(metric_names=("gift_count",), where_constraints=short_filter)
    assert engine.explain(request).other_paths == ()


def test_same_name_in_multiple_semantic_models(engine_factory: _EngineFactory) -> None:
    """`orders` and `order_details` have the same name for different customers, so no name can choose one of them."""
    subscription_path = "subscription__customer__country"
    with pytest.raises(SemanticManifestValidationException, match="has the same name for `customer` as `orders`"):
        engine_factory.create({}, extra_yaml=_ORDER_DETAILS_YAML)

    # A query doesn't choose one either.
    settings_name_and_candidate_paths: Tuple[Tuple[Mapping[str, str], str, Tuple[str, ...]], ...] = (
        ({}, "order__customer__country", ()),
        ({}, "customer__country", (subscription_path,)),
        (_by("events", "order"), "customer__country", (subscription_path,)),
    )
    for settings, name, candidate_paths in settings_name_and_candidate_paths:
        engine = engine_factory.create(settings, extra_yaml=_ORDER_DETAILS_YAML, validate=False)
        assert _get_candidate_paths(engine, ("event_total",), (name,)) == candidate_paths
        _check_rows(
            engine,
            ("event_total",),
            (subscription_path,),
            (subscription_path, "event_total"),
            _COUNTRY_BY_SUBSCRIPTION,
        )

    # With a role, both have a name.
    settings = {
        "order_details.role": "role: recipient",
        **_by("events", "order"),
        **_by("orders", "customer", "region"),
    }
    engine = engine_factory.create(settings, extra_yaml=_ORDER_DETAILS_YAML)
    for name, rows in (
        ("order__customer__country", _COUNTRY_BY_ORDER),
        ("order__recipient__country", (("DE", 7), ("US", 8))),
    ):
        _check_rows(engine, ("event_total",), (name,), (name, "event_total"), rows)


def test_name_with_multiple_semantic_models_for_some_grains(engine_factory: _EngineFactory) -> None:
    """Only `orders` has the day of an order, so `order__ds` is that one, even if `order__ds__month` is ambiguous."""
    engine = engine_factory.create({}, extra_yaml=_ORDER_DETAILS_YAML, validate=False)
    _check_rows(
        engine, ("event_total",), ("order__ds",), ("order__ds__day", "event_total"), ((datetime(2020, 1, 1), 15),)
    )
    assert _get_candidate_paths(engine, ("event_total",), ("order__ds__month",)) == ()


def test_with_roles(engine_factory: _EngineFactory) -> None:
    """Paths have the role of the entity, such as `buyer`, and end at the customers."""
    hours, sale_count = ("ticket_hours",), ("sale_count",)
    candidate_paths = ("sale__buyer__country", "visit__buyer__country")

    engine = engine_factory.create({}, extra_yaml=_TICKETS_YAML)
    assert _get_candidate_paths(engine, hours, ("buyer__country",)) == candidate_paths

    settings = {"tickets": "no_default_path_to: [customer, region]", "tickets.sale": "default_path_to: [buyer]"}
    engine = engine_factory.create(settings, extra_yaml=_TICKETS_YAML)
    _check_rows(engine, hours, ("buyer__country",), ("buyer__country",) + hours, (("US", 5), ("FR", 2)))
    _check_rows(engine, hours, ("buyer",), ("buyer",) + hours, (("c1", 5), ("c2", 2)))
    _check_rows(engine, hours, ("visit__buyer__country",), ("visit__buyer__country",) + hours, (("DE", 3), ("FR", 4)))

    # There is only one way to get to a seller, so that doesn't need a setting.
    _check_rows(engine, hours, ("seller",), ("seller",) + hours, (("c2", 5), ("c3", 2)))
    _check_rows(engine, sale_count, ("seller__country",), ("seller__country",) + sale_count, (("FR", 1), ("DE", 1)))
    _check_rows(
        engine,
        sale_count,
        ("buyer__region__manager",),
        ("buyer__region__manager",) + sale_count,
        (("Ann", 1), ("Bob", 1)),
    )


def test_two_roles_for_the_same_entity(engine_factory: _EngineFactory) -> None:
    """The buyer and the seller of a sale are both a customer, so `customer` is an error without a default path."""
    metric = ("sale_count",)
    country, country_filter = ("customer__country",), ("{{ Dimension('customer__country') }} = 'US'",)
    metric_filter = ("{{ Metric('sale_count', group_by=['customer']) }} > 0",)
    rows_for_name = {"buyer__country": (("US", 1), ("FR", 1)), "seller__country": (("FR", 1), ("DE", 1))}
    candidate_paths = tuple(rows_for_name)

    engine = engine_factory.create({}, extra_yaml=_TICKETS_YAML)
    assert _get_candidate_paths(engine, metric, country) == candidate_paths
    assert _get_candidate_paths(engine, metric, (), country_filter) == candidate_paths
    assert _get_candidate_paths(engine, metric, candidate_paths, order_by_names=country) == candidate_paths
    for name, rows in rows_for_name.items():
        _check_rows(engine, metric, (name,), (name,) + metric, rows)
    for candidates in (
        _get_candidate_paths(engine, metric, ("customer",)),
        _get_candidate_paths(engine, metric, (), metric_filter),
    ):
        assert {"buyer", "seller"}.issubset(candidates)
    assert _get_candidate_paths(engine, ("ticket_hours",), country) == (
        "sale__buyer__country",
        "sale__seller__country",
        "visit__buyer__country",
    )

    # With the accounts, there are also longer names for the same customers.
    engine = engine_factory.create(_no_default_paths("account"), extra_yaml=_TICKETS_YAML + _ACCOUNTS_YAML)
    longer_path = "buyer__customer__country"
    candidate_paths_with_accounts = ("buyer__country", longer_path, "seller__country", "seller__customer__country")
    assert _get_candidate_paths(engine, metric, country) == candidate_paths_with_accounts
    assert _get_candidate_paths(engine, metric, (), country_filter) == candidate_paths_with_accounts
    for name, rows in {**rows_for_name, longer_path: rows_for_name["buyer__country"]}.items():
        _check_rows(engine, metric, (name,), (name,) + metric, rows)
    items_in_query = (longer_path, "seller__country")
    assert _get_candidate_paths(engine, metric, items_in_query, order_by_names=country) == items_in_query

    for extra_yaml, other_settings, target_names in (
        (_TICKETS_YAML, _NO_DEFAULT_PATHS, "Customer, region"),
        (_TICKETS_YAML + _ACCOUNTS_YAML, _no_default_paths("account"), "Customer, region, account"),
    ):
        for role, customer_rows, filtered_rows in (
            ("buyer", (("c1", 1), ("c2", 1)), ((1,),)),
            ("seller", (("c2", 1), ("c3", 1)), ((None,),)),
        ):
            settings = {**other_settings, **_by("sales", role, target_names)}
            engine = engine_factory.create(settings, extra_yaml=extra_yaml)
            name = f"{role}__country"
            _check_rows(engine, metric, country, country + metric, rows_for_name[name])
            _check_rows(engine, metric, ("customer",), ("customer",) + metric, customer_rows)
            _check_rows(engine, metric, (), metric, filtered_rows, where_constraints=country_filter)
            _check_rows(engine, metric, (role,), (role,) + metric, customer_rows, where_constraints=metric_filter)
            _check_rows(
                engine, metric, country, country + metric, tuple(sorted(rows_for_name[name])), order_by_names=country
            )

    engine = engine_factory.create(
        {**_by("tickets", "sale", "buyer, customer, region"), **_by("sales", "buyer")}, _TICKETS_YAML
    )
    _check_rows(engine, ("ticket_hours",), country, country + ("ticket_hours",), (("US", 5), ("FR", 2)))

    # A single role isn't used for the customer either, as the name doesn't say that it's the buyer.
    engine = engine_factory.create({}, extra_yaml=_GIFTS_YAML)
    assert _get_candidate_paths(engine, ("gift_count",), country) == ("buyer__country",)
    assert _get_candidate_paths(engine, ("gift_count",), (), country_filter) == ("buyer__country",)

    # An entity without a role has the exact name.
    engine = engine_factory.create({}, extra_yaml=_RESALES_YAML)
    _check_rows(
        engine, ("resale_count",), country, ("customer__country", "resale_count"), rows_for_name["seller__country"]
    )


def test_entity_with_and_without_role(engine_factory: _EngineFactory) -> None:
    """A sale has a buyer, a seller and a customer without a role, so `sale__customer` is that one."""
    metric, short_name = ("reply_hours",), ("sale__customer",)
    rows_for_name = {
        "ticket__sale__buyer": (("c1", 5), ("c2", 2)),
        "ticket__sale__customer": (("c3", 5), ("c1", 2)),
        "ticket__sale__seller": (("c2", 5), ("c3", 2)),
    }
    engine = engine_factory.create(
        {"sales": "no_default_path_to: [customer, region]"}, extra_yaml=_TICKETS_YAML + _REPLIES_YAML
    )
    for name, rows in rows_for_name.items():
        _check_rows(engine, metric, (name,), (name,) + metric, rows)
    _check_rows(
        engine,
        metric,
        short_name,
        short_name + metric,
        (("c1", 2), ("c3", 5)),
        order_by_names=short_name,
    )
    _check_rows(engine, metric, (), metric, ((2,),), where_constraints=("{{ Entity('sale__customer') }} = 'c1'",))


def test_two_roles_in_a_name(engine_factory: _EngineFactory) -> None:
    """In `customer__region__manager`, both the customer and the region could mean a role."""
    metric = ("logged_minutes",)
    engine = engine_factory.create(
        _no_default_paths("sales_region, territory"),
        extra_yaml=_CALLERS_YAML,
    )
    rows_for_name: Mapping[str, Tuple[_Row, ...]] = {
        "caller__customer__region__manager": (("Bob", 30),),
        "caller__customer__sales_region__manager": (("Ann", 30),),
        "caller__region__manager": (("Bob", 30),),
        "caller__sales_region__manager": (("Ann", 30),),
        "order__customer__region__manager": (("Ann", 10), ("Bob", 20)),
        "order__customer__sales_region__manager": (("Bob", 10), ("Ann", 20)),
    }
    candidate_paths = tuple(rows_for_name)
    assert _get_candidate_paths(engine, metric, ("customer__region__manager",)) == candidate_paths
    manager_filter = ("{{ Dimension('customer__region__manager') }} = 'Ann'",)
    assert _get_candidate_paths(engine, metric, (), manager_filter) == candidate_paths
    for name, rows in rows_for_name.items():
        _check_rows(engine, metric, (name,), (name,) + metric, rows)

    entity_rows_for_name: Mapping[str, Tuple[_Row, ...]] = {
        "caller__customer__region": (("east", 30),),
        "caller__customer__sales_region": (("west", 30),),
        "caller__region": (("east", 30),),
        "caller__sales_region": (("west", 30),),
        "order__customer__region": (("west", 10), ("east", 20)),
        "order__customer__sales_region": (("east", 10), ("west", 20)),
    }
    entity_candidate_paths = tuple(entity_rows_for_name)
    assert _get_candidate_paths(engine, metric, ("customer__region",)) == entity_candidate_paths
    region_filter = ("{{ Entity('customer__region') }} = 'west'",)
    assert _get_candidate_paths(engine, metric, (), region_filter) == entity_candidate_paths
    # A territory only has a sales region to join the minutes to.
    metric_filter = ("{{ Metric('logged_minutes', group_by=['customer__region']) }} > 10",)
    assert _get_candidate_paths(engine, ("territory_count",), (), metric_filter) == (
        "caller__customer__sales_region",
        "caller__sales_region",
        "order__customer__sales_region",
    )
    for name, rows in entity_rows_for_name.items():
        _check_rows(engine, metric, (name,), (name,) + metric, rows)

    # One item in the query has the name at the end, and the other one has a role for both entities.
    items_in_query = ("caller__sales_region", "order__customer__region")
    assert _get_candidate_paths(engine, metric, items_in_query, order_by_names=("customer__region",)) == items_in_query


def test_metrics_with_different_default_roles(engine_factory: _EngineFactory) -> None:
    """The `customer` is the buyer for one metric, and the seller for the other one."""
    metrics = ("sale_count", "delivery_count")
    settings = _by("sales", "buyer")
    engine = engine_factory.create(settings, extra_yaml=_TICKETS_YAML + _DELIVERIES_YAML)
    buyer_rows, seller_rows = (("c1", 1, 10), ("c2", 1, 10)), (("c2", 1, 10), ("c3", 1, 10))
    rows_for_name = {
        "buyer": buyer_rows,
        "buyer__customer": buyer_rows,
        "seller": seller_rows,
        "seller__customer": seller_rows,
    }
    candidate_paths = tuple(rows_for_name)
    customer, country = ("customer",), ("customer__country",)
    _check_rows(engine, metrics, customer, customer + metrics, (("c1", 1, None), ("c2", 1, 10), ("c3", None, 10)))
    _check_rows(engine, metrics, country, country + metrics, (("US", 1, None), ("FR", 1, 10), ("DE", None, 10)))
    _check_rows(engine, metrics, (), metrics, ((None, 10),), ("{{ Entity('customer') }} = 'c3'",))
    # The full name of the same customer can be in the query as well.
    _check_rows(
        engine,
        ("sale_count",),
        ("buyer", "customer", "customer__country"),
        ("buyer", "customer", "customer__country", "sale_count"),
        (("c1", "c1", "US", 1), ("c2", "c2", "FR", 1)),
    )
    _check_rows(
        engine,
        ("sale_and_delivery_count",),
        customer,
        ("customer", "sale_and_delivery_count"),
        (("c1", None), ("c2", 11), ("c3", None)),
    )
    assert _get_candidate_paths(engine, metrics, candidate_paths, order_by_names=customer) == candidate_paths
    metric_filter = ("{{ Metric('sale_and_delivery_count', group_by=['customer']) }} > 0",)
    assert _get_candidate_paths(engine, metrics, (), metric_filter) == ("buyer", "seller")
    for name, rows in rows_for_name.items():
        _check_rows(engine, metrics, (name,), (name,) + metrics, rows)


def test_role_in_another_semantic_model(engine_factory: _EngineFactory) -> None:
    """The roles that other semantic models have for a customer don't change the path from events."""
    country = ("customer__country",)
    for extra_yaml in (_TICKETS_YAML, _SAME_ROLE_YAML):
        engine = engine_factory.create(_by("events", "order"), extra_yaml=extra_yaml)
        _check_rows(engine, ("event_total",), country, country + ("event_total",), _COUNTRY_BY_ORDER)
    _check_rows(engine, ("purchase_count",), country, country + ("purchase_count",), (("US", 1), ("FR", 1)))


@pytest.mark.parametrize(
    "group_by_name, filter_name",
    (
        pytest.param("customer__country", "order__customer__country", id="by_short_name"),
        pytest.param("order__customer__country", "customer__country", id="by_full_name"),
    ),
)
@pytest.mark.parametrize(
    "metric_name, expected_values",
    (
        pytest.param("filled", ((1, 3),), id="simple"),
        pytest.param("running", ((1, 3), (2, 3)), id="cumulative"),
        pytest.param("previous_day", ((2, 3),), id="offset"),
        pytest.param("previous_running", ((2, 3), (3, 3)), id="offset_cumulative"),
        pytest.param("refunded", ((1, 1),), id="conversion"),
    ),
)
def test_filter_with_other_name_on_filled_dates(
    engine_factory: _EngineFactory,
    metric_name: str,
    expected_values: Tuple[Tuple[int, int], ...],
    group_by_name: str,
    filter_name: str,
) -> None:
    """Dates without a customer aren't in the US, also if the filter has the other name of the same path."""
    _check_rows(
        engine_factory.create(_by("events", "order"), extra_yaml=_FILLED_EVENTS_YAML),
        metric_names=(metric_name,),
        group_by_names=("metric_time__day", group_by_name),
        where_constraints=(f"{{{{ Dimension('{filter_name}') }}}} = 'US'",),
        expected_columns=("metric_time__day", group_by_name, metric_name),
        expected_rows=tuple((datetime(2020, 1, day), "US", value) for day, value in expected_values),
    )


@pytest.mark.parametrize("group_by_name", ("customer__country", "order__customer__country"))
@pytest.mark.parametrize("metric_name, expected_values", (("running_us", ((1, 3), (2, 3))), ("refunded_us", ((1, 1),))))
def test_filter_of_metric_on_filled_dates(
    engine_factory: _EngineFactory, metric_name: str, expected_values: Tuple[Tuple[int, int], ...], group_by_name: str
) -> None:
    """The metric has the filter with the short name, and the query can use either one."""
    _check_rows(
        engine_factory.create(_by("events", "order"), extra_yaml=_FILLED_EVENTS_YAML),
        metric_names=(metric_name,),
        group_by_names=("metric_time__day", group_by_name),
        expected_columns=("metric_time__day", group_by_name, metric_name),
        expected_rows=tuple((datetime(2020, 1, day), "US", value) for day, value in expected_values),
    )


@pytest.mark.parametrize(
    "metric_name, name, other_name, tickets_yaml",
    (
        pytest.param("filled_orders", "customer", "order__customer", _TICKETS_YAML, id="own_key"),
        pytest.param("filled_sales", "buyer", "sale__buyer", _TICKETS_YAML, id="own_role"),
        pytest.param(
            "filled_sales",
            "buyer",
            "sale_row__buyer",
            _TICKETS_YAML.replace("$sales\n", "$sales\n  primary_entity: sale_row\n").replace(
                "name: sale, type: primary", "name: sale, type: unique"
            ),
            id="primary_entity_setting",
        ),
    ),
)
def test_filter_with_other_name_of_own_key(
    engine_factory: _EngineFactory, metric_name: str, name: str, other_name: str, tickets_yaml: str
) -> None:
    """A key in the table of the metric also has multiple names, without any joins."""
    filled_yaml = """
---
metric:
  name: filled_orders
  type: simple
  type_params: {measure: {name: order_count, fill_nulls_with: 0, join_to_timespine: true}}
---
metric:
  name: filled_sales
  type: simple
  type_params: {measure: {name: sale_count, fill_nulls_with: 0, join_to_timespine: true}}
"""
    engine = engine_factory.create({}, extra_yaml=tickets_yaml + filled_yaml)
    for group_by_name, filter_name in ((name, other_name), (other_name, name)):
        _check_rows(
            engine,
            metric_names=(metric_name,),
            group_by_names=("metric_time__day", group_by_name),
            where_constraints=(f"{{{{ Entity('{filter_name}') }}}} = 'c1'",),
            expected_columns=("metric_time__day", group_by_name, metric_name),
            expected_rows=((datetime(2020, 1, 1), "c1", 1),),
        )


def test_filter_of_another_role_on_filled_dates(engine_factory: _EngineFactory) -> None:
    """The region of the buyer isn't another name for the one of the seller, so it doesn't change the groups."""
    filled_yaml = """
---
metric:
  name: filled_sales
  type: simple
  type_params: {measure: {name: sale_count, fill_nulls_with: 0, join_to_timespine: true}}
"""
    _check_rows(
        engine_factory.create(_no_default_paths("account"), extra_yaml=_TICKETS_YAML + _ACCOUNTS_YAML + filled_yaml),
        metric_names=("filled_sales",),
        group_by_names=("metric_time__day", "seller__customer__region"),
        where_constraints=(
            "{{ Entity('buyer__customer__region') }} IS NOT NULL",
            "{{ TimeDimension('metric_time', 'day') }} = '2020-01-01'",
        ),
        expected_columns=("metric_time__day", "seller__customer__region", "filled_sales"),
        expected_rows=((datetime(2020, 1, 1), "east", 2),),
    )


def test_filled_metric_in_filter(engine_factory: _EngineFactory) -> None:
    """There are no dates to fill without a date in the query. Only the US customer has a refund."""
    for entity_name in ("customer", "order__customer"):
        _check_rows(
            engine_factory.create(_by("events", "order"), extra_yaml=_FILLED_EVENTS_YAML),
            metric_names=("customer_count",),
            group_by_names=("customer",),
            where_constraints=(f"{{{{ Metric('refunded_us', group_by=['{entity_name}']) }}}} > 0",),
            expected_columns=("customer", "customer_count"),
            expected_rows=(("c1", 1),),
        )
