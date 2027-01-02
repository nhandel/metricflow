"""Tests top-level dimensions with metrics as inputs, such as `customer_group` from the `revenue` of a customer.

    order  customer  seller  store  amount   status  ordered_at
    1      1         2       s1     10       open    January 1
    2      1         3       s1     20       paid    January 2
    3      2         1       s2     40       open    January 2
    4      none      1       s2     80       open    January 3
    5      5         none    s3     unknown  paid    January 3

The `revenue` of customers 1, 2, 3 and 5 is 30, 40, 0 and NULL, as customer 3 has no orders, and the amount of customer 5 isn't
known. So 1 and 2 are in the group `big`, and 3 and 5 are `small`. The customers also have `written_group`, a normal dimension
with the same values. No semantic model has a row for each store.
"""

from __future__ import annotations

import logging
import re
import textwrap
from collections.abc import Iterator, Mapping, Sequence

import pytest
from ehat_semantics.errors.error_classes import InvalidQueryException, UnableToSatisfyQueryError
from ehat_semantics.model.linkable_element_property import GroupByItemProperty

from ehat.compiler import EhatCompiler
from ehat.compiler_models import ChangedDates, DateRange
from ehat.engine.ehat_engine import EhatEngine, EhatQueryRequest
from ehat.protocols.sql_client import SqlEngine
from ehat.sql.optimizer.optimization_levels import SqlOptimizationLevel
from ehat.sql.render.big_query import BigQuerySqlPlanRenderer
from ehat.sql.render.clickhouse import ClickHouseSqlPlanRenderer
from ehat.sql.render.databricks import DatabricksSqlPlanRenderer
from ehat.sql.render.duckdb_renderer import DuckDbSqlPlanRenderer
from ehat.sql.render.postgres import PostgresSQLSqlPlanRenderer
from ehat.sql.render.redshift import RedshiftSqlPlanRenderer
from ehat.sql.render.snowflake import SnowflakeSqlPlanRenderer
from ehat.sql.render.sql_plan_renderer import DefaultSqlPlanRenderer
from ehat_semantic_interfaces.parsing.dir_to_model import parse_yaml_files_to_validation_ready_semantic_manifest
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from ehat_semantic_interfaces.validations.semantic_manifest_validator import SemanticManifestValidator
from tests_ehat.integration.conftest import IntegrationTestHelpers
from tests_ehat.integration.query_output.test_exists_filters import (
    _DAY_1,
    _DAY_2,
    _DAY_3,
    _check_rows,
    _create_engine,
    _Row,
)

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.duckdb_only

_TABLES: Mapping[str, str] = {
    "md_orders": """(VALUES
        (1, 1, 2, 's1', 10, 'open', TIMESTAMP '2020-01-01'),
        (2, 1, 3, 's1', 20, 'paid', TIMESTAMP '2020-01-02'),
        (3, 2, 1, 's2', 40, 'open', TIMESTAMP '2020-01-02'),
        (4, NULL, 1, 's2', 80, 'open', TIMESTAMP '2020-01-03'),
        (5, 5, NULL, 's3', NULL, 'paid', TIMESTAMP '2020-01-03')
    ) AS t (order_id, customer_id, seller_id, store_id, amount, status, ordered_at)""",
    "md_customers": """(VALUES
        (1, 'eu', 'big'), (2, 'us', 'big'), (3, 'eu', 'small'), (5, 'us', 'small')
    ) AS t (customer_id, region, written_group)""",
    "md_visits": """(VALUES
        (1, 1, 'home', TIMESTAMP '2020-01-01'),
        (2, 1, 'shop', TIMESTAMP '2020-01-02'),
        (3, 3, 'home', TIMESTAMP '2020-01-02'),
        (4, 9, 'home', TIMESTAMP '2020-01-03'),
        (5, NULL, 'shop', TIMESTAMP '2020-01-03')
    ) AS t (visit_id, customer_id, page, visited_at)""",
    # The last one isn't a store.
    "md_locations": """(VALUES ('s1', 'north'), ('s2', 'south'), ('s77', 'west')) AS t (location_id, area)""",
    "md_refunds": """(VALUES (1, 2, 5), (2, 3, 40), (3, 4, 1)) AS t (refund_id, order_id, amount)""",
    "md_notes": """(VALUES (1, 1), (2, 3), (3, 3), (4, NULL)) AS t (note_id, refund_id)""",
    "md_employees": """(VALUES
        (1, NULL, 300), (2, 1, 100), (3, 1, 50), (4, 2, 20), (5, 3, 10)
    ) AS t (employee_id, manager_id, salary)""",
    # The level of customer 1 changes on January 2.
    "md_levels": """(VALUES
        (1, 'basic', TIMESTAMP '2020-01-01', TIMESTAMP '2020-01-02'),
        (1, 'plus', TIMESTAMP '2020-01-02', NULL),
        (2, 'basic', TIMESTAMP '2020-01-01', NULL)
    ) AS t (customer_id, level, valid_from, valid_to)""",
    # Customer 1 sends 5 points to customer 2, and so on.
    "md_transfers": """(VALUES (1, 1, 2, 5), (2, 2, 1, 7), (3, 3, 1, 9), (4, 5, NULL, 2))
        AS t (transfer_id, sender_id, receiver_id, points)""",
}

_MANIFEST_YAML = """
project_configuration:
  time_spines:
    - node_relation: {alias: mf_time_spine, schema_name: $schema}
      primary_column: {name: ds, time_granularity: day}
---
semantic_model:
  name: orders
  node_relation: {schema_name: $schema, alias: md_orders}
  defaults: {agg_time_dimension: ordered_at}
  entities:
    - {name: order, type: primary, expr: order_id}
    - {name: customer, type: foreign, expr: customer_id}
    - {name: customer, role: seller, type: foreign, expr: seller_id}
    - {name: store, type: foreign, expr: store_id}
  measures:
    - {name: orders, expr: "1", agg: sum, create_metric: true}
    - {name: revenue, expr: amount, agg: sum, create_metric: true}
    - {name: average_amount, expr: amount, agg: average, create_metric: true}
  dimensions:
    - {name: ordered_at, type: time, type_params: {time_granularity: day}}
    - {name: status, type: categorical}
---
semantic_model:
  name: customers
  node_relation: {schema_name: $schema, alias: md_customers}
  defaults: {agg_time_dimension: joined_at}
  entities:
    - {name: customer, type: primary, expr: customer_id}
  measures:
    - {name: customers, expr: "1", agg: sum, create_metric: true}
  dimensions:
    - {name: joined_at, type: time, expr: "TIMESTAMP '2020-01-01'", type_params: {time_granularity: day}}
    - {name: region, type: categorical}
    - {name: written_group, type: categorical}
    - {name: tier, type: categorical, expr: "region || ' tier'"}
---
semantic_model:
  name: levels
  node_relation: {schema_name: $schema, alias: md_levels}
  primary_entity: customer_level
  entities:
    - {name: customer, type: natural, expr: customer_id}
  dimensions:
    - {name: level, type: categorical}
    - {name: valid_from, type: time, type_params: {time_granularity: day, validity_params: {is_start: true}}}
    - {name: valid_to, type: time, type_params: {time_granularity: day, validity_params: {is_end: true}}}
---
semantic_model:
  name: visits
  node_relation: {schema_name: $schema, alias: md_visits}
  defaults: {agg_time_dimension: visited_at}
  entities:
    - {name: visit, type: primary, expr: visit_id}
    - {name: customer, type: foreign, expr: customer_id}
  measures:
    - {name: visits, expr: "1", agg: sum, create_metric: true}
  dimensions:
    - {name: visited_at, type: time, type_params: {time_granularity: day}}
    - {name: page, type: categorical}
---
semantic_model:
  name: refunds
  node_relation: {schema_name: $schema, alias: md_refunds}
  defaults: {agg_time_dimension: refunded_at}
  entities:
    - {name: refund, type: primary, expr: refund_id}
    - {name: order, type: foreign, expr: order_id}
  measures:
    - {name: refunded, expr: amount, agg: sum, create_metric: true}
  dimensions:
    - {name: refunded_at, type: time, expr: "TIMESTAMP '2020-01-04'", type_params: {time_granularity: day}}
---
semantic_model:
  name: notes
  node_relation: {schema_name: $schema, alias: md_notes}
  defaults: {agg_time_dimension: noted_at}
  entities:
    - {name: note, type: primary, expr: note_id}
    - {name: refund, type: foreign, expr: refund_id}
  measures:
    - {name: notes, expr: "1", agg: sum, create_metric: true}
  dimensions:
    - {name: noted_at, type: time, expr: "TIMESTAMP '2020-01-05'", type_params: {time_granularity: day}}
---
# It has no customer, only two roles of one. `received` uses the default of the semantic model, and `sent` has its own.
semantic_model:
  name: transfers
  node_relation: {schema_name: $schema, alias: md_transfers}
  defaults: {agg_time_dimension: transferred_at}
  entities:
    - {name: transfer, type: primary, expr: transfer_id}
    - {name: customer, role: sender, type: foreign, expr: sender_id}
    - {name: customer, role: receiver, type: foreign, expr: receiver_id, default_path_to: [customer]}
  measures:
    - {name: points, agg: sum}
  dimensions:
    - {name: transferred_at, type: time, expr: "TIMESTAMP '2020-01-06'", type_params: {time_granularity: day}}
---
semantic_model:
  name: employees
  node_relation: {schema_name: $schema, alias: md_employees}
  defaults: {agg_time_dimension: hired_at}
  entities:
    - {name: employee, type: primary, expr: employee_id}
    - {name: employee, role: manager, type: foreign, expr: manager_id}
  measures:
    - {name: pay, expr: salary, agg: sum, create_metric: true}
  dimensions:
    - {name: hired_at, type: time, expr: "TIMESTAMP '2020-01-01'", type_params: {time_granularity: day}}
---
# The customers have a dimension with this name too, which is another value.
metric:
  name: tier
  type: simple
  type_params: {measure: revenue}
---
metric:
  name: paid_revenue
  type: simple
  type_params: {measure: revenue}
  filter: "{{ Dimension('order__status') }} = 'paid'"
---
metric:
  name: revenue_or_7
  type: simple
  type_params: {measure: {name: revenue, fill_nulls_with: 7}}
---
metric:
  name: refunded_or_0
  type: simple
  type_params: {measure: {name: refunded, fill_nulls_with: 0}}
---
metric:
  name: revenue_per_order
  type: ratio
  type_params: {numerator: {name: revenue}, denominator: {name: orders}}
---
metric:
  name: net_revenue
  type: derived
  type_params: {expr: revenue - refunded, metrics: [{name: revenue}, {name: refunded}]}
---
metric:
  name: net_revenue_or_0
  type: derived
  type_params: {expr: "COALESCE(revenue - refunded_or_0, 0)", metrics: [{name: revenue}, {name: refunded_or_0}]}
---
metric:
  name: double_revenue
  type: derived
  type_params: {expr: 2 * revenue, metrics: [{name: revenue}], fill_nulls_with: 5}
---
metric:
  name: received
  type: simple
  type_params: {measure: points}
---
metric:
  name: sent
  type: simple
  type_params: {measure: points}
  default_paths: {customer: sender}
---
metric:
  name: balance
  type: derived
  type_params: {expr: received - sent, metrics: [{name: received}, {name: sent}]}
---
metric:
  name: visits_of_big
  type: simple
  type_params: {measure: visits}
  filter: "{{ Metric('revenue', ['customer']) }} >= 30"
---
metric:
  name: revenue_of_big
  type: simple
  type_params: {measure: revenue}
  filter: "{{ Dimension('customer__customer_group') }} = 'big'"
---
metric:
  name: revenue_last_2_days
  type: cumulative
  type_params: {measure: revenue, cumulative_type_params: {window: 2 days}}
---
metric:
  name: orders_last_2_days
  type: cumulative
  type_params:
    cumulative_type_params: {metric: {name: orders, filter: "{{ Dimension('order__status') }} <> 'new'"}, window: 2 days}
---
metric:
  name: revenue_to_date
  type: cumulative
  type_params: {measure: revenue}
---
metric:
  name: revenue_day_before
  type: derived
  type_params: {expr: before, metrics: [{name: revenue, offset_window: 1 day, alias: before}]}
---
metric:
  name: revenue_growth
  type: derived
  type_params:
    expr: revenue - COALESCE(before, 0)
    metrics: [{name: revenue}, {name: revenue, offset_window: 1 day, alias: before}]
---
metric:
  name: revenue_on_every_day
  type: simple
  type_params: {measure: {name: revenue, join_to_timespine: true, fill_nulls_with: 0}}
---
metric:
  name: buyers_with_a_visit
  type: conversion
  type_params:
    conversion_type_params: {base_measure: orders, conversion_measure: visits, entity: customer, calculation: conversions}
---
dimension:
  name: customer_group
  entity: customer
  type: categorical
  metrics: [revenue]
  expr: "CASE WHEN revenue >= 30 THEN 'big' ELSE 'small' END"
---
dimension:
  name: region_group
  entity: customer
  type: categorical
  dimensions: [region]
  metrics: [revenue]
  expr: "CASE WHEN revenue >= 30 AND region = 'eu' THEN 'big eu' ELSE 'other' END"
---
dimension:
  name: level_group
  entity: customer
  type: categorical
  dimensions: [level]
  metrics: [revenue]
  expr: "level || CASE WHEN revenue >= 40 THEN ' big' ELSE ' small' END"
---
dimension:
  name: store_size
  entity: store
  type: categorical
  metrics: [revenue, orders]
  expr: "CASE WHEN revenue / orders >= 50 THEN 'large' ELSE 'small' END"
---
dimension:
  name: pay_group
  entity: employee
  type: categorical
  metrics: [pay]
  expr: "CASE WHEN pay >= 100 THEN 'high' ELSE 'low' END"
---
# Each name in the `expr` is also the name of something else, in the query or in the customers.
dimension:
  name: tier_text
  entity: customer
  type: categorical
  dimensions: [region]
  metrics: [tier]
  expr: "region || CASE WHEN tier >= 30 THEN ' big' ELSE ' small' END"
"""

# The value of each metric for customers 1, 2, 3 and 5.
_METRIC_TO_VALUES: Mapping[str, Sequence[object]] = {
    "revenue": (30, 40, 0, None),
    "orders": (2, 1, 0, 1),
    "average_amount": (15, 40, None, None),
    # Its definition has a filter. Customers 2 and 3 have no paid order.
    "paid_revenue": (20, 0, 0, None),
    "revenue_or_7": (30, 40, 7, 7),
    "revenue_per_order": (15, 40, None, None),
    # It's NULL for customer 3, who isn't in the result of either input.
    "net_revenue": (25, 0, None, None),
    "net_revenue_or_0": (25, 0, None, 0),
    "double_revenue": (60, 80, 5, None),
    # These are from tables that the customers aren't in. A refund only has an order.
    "visits": (2, 0, 1, 0),
    "refunded": (5, 40, 0, 0),
    "received": (16, 5, 0, 0),
    "sent": (5, 7, 9, 2),
    "balance": (11, -2, None, None),
    # The filters of these have a metric, and a dimension that is calculated from one.
    "visits_of_big": (2, 0, 0, 0),
    "revenue_of_big": (30, 40, 0, 0),
}
_CUSTOMERS = (1, 2, 3, 5)
# e.g. `copy_revenue` has the value of `revenue`.
_COPIES_YAML = "".join(
    f"""---
dimension:
  name: copy_{metric_name}
  entity: customer
  type: categorical
  metrics: [{metric_name}]
  expr: {metric_name}
"""
    for metric_name in _METRIC_TO_VALUES
)

_GROUP = "customer__customer_group"
_IS_BIG = "{{ Dimension('customer__customer_group') }} = 'big'"
_BEFORE_JANUARY_4 = "{{ TimeDimension('metric_time', 'day') }} < '2020-01-04'"


@pytest.fixture
def engine(it_helpers: IntegrationTestHelpers) -> Iterator[EhatEngine]:
    """An engine for the tables in the description of this file."""
    schema = it_helpers.source_schema
    for name, rows in _TABLES.items():
        it_helpers.sql_client.execute(f"DROP TABLE IF EXISTS {schema}.{name}")
        it_helpers.sql_client.execute(f"CREATE TABLE {schema}.{name} AS SELECT * FROM {textwrap.dedent(rows)}")
    # The SQL for PostgreSQL uses this function, and DuckDB doesn't have it.
    it_helpers.sql_client.execute("CREATE OR REPLACE MACRO make_interval(days := 0) AS to_days(CAST(days AS INTEGER))")
    yield _create_engine(it_helpers, _MANIFEST_YAML + _COPIES_YAML)
    it_helpers.sql_client.execute("DROP MACRO make_interval")
    for name in _TABLES:
        it_helpers.sql_client.execute(f"DROP TABLE {schema}.{name}")


def test_manifest_is_valid() -> None:
    """The other tests are for definitions that the validation accepts."""
    manifest = parse_yaml_files_to_validation_ready_semantic_manifest(
        [YamlConfigFile(filepath="shop.yaml", contents=(_MANIFEST_YAML + _COPIES_YAML).replace("$schema", "shop"))]
    ).semantic_manifest
    errors = SemanticManifestValidator().validate_semantic_manifest(manifest).errors  # type: ignore[var-annotated]
    if errors:
        pytest.fail(f"Got {errors}")


@pytest.mark.parametrize("metric_name", _METRIC_TO_VALUES)
def test_value_for_each_customer(engine: EhatEngine, it_helpers: IntegrationTestHelpers, metric_name: str) -> None:
    """The dimension has the value of the metric's own query, and a value for a customer that isn't in the result of that."""
    values = _METRIC_TO_VALUES[metric_name]
    rows = tuple(zip(_CUSTOMERS, values, strict=True))
    name = f"customer__copy_{metric_name}"
    _check_rows(engine, it_helpers.sql_client, (), (), rows, group_by_names=("customer", name))

    # A filter with the metric finds the same customers as one with the dimension. It needs a single path to the customer.
    items = [f"Dimension('{name}')"]
    if metric_name not in ("net_revenue", "net_revenue_or_0", "received", "sent", "balance"):
        items.append(f"Metric('{metric_name}', ['customer'])")
    for condition, count in (
        ("IS NULL", values.count(None)),
        ("= 0", values.count(0)),
        ("<> 0", len(values) - values.count(None) - values.count(0)),
    ):
        for item in items:
            where = (f"{{{{ {item} }}}} {condition}",)
            _check_rows(engine, it_helpers.sql_client, ("customers",), where, ((count or None,),))


@pytest.mark.parametrize(
    "metric_names, group_by_names, where, expected_rows",
    (
        # The groups add up to 150. Order 4 has no customer, so the group is NULL and not `small`.
        (("revenue",), (_GROUP,), (), (("big", 70), ("small", None), (None, 80))),
        (("revenue",), ("customer__region_group",), (), (("big eu", 30), ("other", 40), (None, 80))),
        # The customers are the sellers here. The group is still about what they bought.
        (("revenue",), ("seller__customer_group",), (), (("big", 130), ("small", 20), (None, None))),
        (
            ("revenue",),
            (_GROUP, "seller__customer_group"),
            (),
            (("big", "big", 50), ("big", "small", 20), (None, "big", 80), ("small", None, None)),
        ),
        # Customer 9 isn't in the customers, and has no orders.
        (("revenue", "visits"), (_GROUP,), (), (("big", 70, 2), ("small", None, 2), (None, 80, 1))),
        (("customers",), (_GROUP,), (), (("big", 2), ("small", 2))),
        (("received",), ("sender__customer_group",), (), (("big", 12), ("small", 11))),
        (("received", "sent"), (_GROUP,), (), (("big", 21, 12), ("small", None, 11), (None, 2, None))),
        # The pay of an employee's own manager.
        (("pay",), ("manager__pay_group",), (), (("high", 170), ("low", 10), (None, 300))),
        # These need other tables to get to the key.
        (("refunded",), (_GROUP,), (), (("big", 45), (None, 1))),
        (("refunded",), ("order__seller__customer_group",), (), (("big", 41), ("small", 5))),
        # There are no stores to join, only their keys.
        (("orders",), ("store__store_size",), (), (("large", 2), ("small", 3))),
        (("refunded",), ("order__store__store_size",), (), (("large", 41), ("small", 5))),
        (("notes",), ("refund__order__store__store_size",), (), (("large", 2), ("small", 1), (None, 1))),
        # A date or a filter in the query doesn't change the group. On January 1, customer 1 only has 10.
        (
            ("revenue",),
            ("metric_time__day", _GROUP),
            (),
            ((_DAY_1, "big", 10), (_DAY_2, "big", 60), (_DAY_3, "small", None), (_DAY_3, None, 80)),
        ),
        (("revenue",), (_GROUP,), ("{{ TimeDimension('metric_time', 'day') }} = '2020-01-01'",), (("big", 10),)),
        # The level is the one on the day in the result, and the revenue is still over all time. Customer 5 has no level.
        (
            ("orders_last_2_days",),
            ("metric_time__day", "customer__level_group"),
            (_BEFORE_JANUARY_4, "{{ Dimension('customer__level_group') }} IS NOT NULL"),
            (
                (_DAY_1, "basic small", 1),
                (_DAY_2, "plus small", 2),
                (_DAY_2, "basic big", 1),
                (_DAY_3, "plus small", 1),
                (_DAY_3, "basic big", 1),
            ),
        ),
        # The size of the store only needs the key, which has to be there on each day that an order counts for.
        (
            ("orders_last_2_days",),
            ("metric_time__day", "customer__level", "store__store_size"),
            (_BEFORE_JANUARY_4, "{{ Dimension('customer__level') }} IS NOT NULL"),
            (
                (_DAY_1, "basic", "small", 1),
                (_DAY_2, "plus", "small", 2),
                (_DAY_2, "basic", "large", 1),
                (_DAY_3, "plus", "small", 1),
                (_DAY_3, "basic", "large", 1),
            ),
        ),
        (("revenue",), (_GROUP,), ("{{ Dimension('order__status') }} = 'paid'",), (("big", 20), ("small", None))),
        (("revenue",), (), (_IS_BIG,), ((70,),)),
        (("revenue",), (), (f"{_IS_BIG} AND {{{{ Dimension('seller__customer_group') }}}} = 'small'",), ((20,),)),
        (("revenue",), (), ("{{ Dimension('customer__customer_group') }} IS NULL",), ((80,),)),
        (("revenue", "orders"), (_GROUP,), ("{{ Dimension('customer__copy_revenue') }} >= 40",), (("big", 40, 1),)),
        # The filter is in the definition of one of the metrics.
        (("revenue_of_big", "revenue"), (), (), ((70, 150),)),
        (("visits_of_big", "visits"), (_GROUP,), (), (("big", 2, 2), ("small", None, 2), (None, None, 1))),
        (("visits",), (_GROUP,), ("{{ Metric('revenue', ['customer']) }} = 0",), (("small", 2),)),
        # Customers 1 and 3 have visited the home page. Customer 1 has also visited the shop.
        (("revenue",), (_GROUP,), ("EXISTS(customer__visits WHERE page = 'home')",), (("big", 30),)),
        (
            ("customers",),
            ("EACH(customer__visits.page)", _GROUP),
            (),
            (("home", "big", 1), ("shop", "big", 1), ("home", "small", 1), (None, "big", 1), (None, "small", 1)),
        ),
        # `tier` is a metric in the query, a dimension in the query, and an input.
        (
            ("visits", "tier"),
            ("customer__tier", "customer__tier_text"),
            (),
            (
                ("eu tier", "eu big", 2, 30),
                ("eu tier", "eu small", 1, None),
                ("us tier", "us big", None, 40),
                ("us tier", "us small", None, None),
                (None, None, 2, 80),
            ),
        ),
        # Here, the rows are the customers, which have a column with the name of each input.
        (
            ("customers",),
            ("customer__tier", "customer__tier_text"),
            (),
            (
                ("eu tier", "eu big", 1),
                ("eu tier", "eu small", 1),
                ("us tier", "us big", 1),
                ("us tier", "us small", 1),
            ),
        ),
        # Without a metric, the customers are the ones to list.
        ((), (_GROUP,), (), (("big",), ("small",))),
        ((), ("seller__customer_group",), (), (("big",), ("small",))),
        ((), ("customer",), (_IS_BIG,), ((1,), (2,))),
        (
            (),
            ("order", _GROUP),
            (),
            ((1, "big"), (2, "big"), (3, "big"), (4, None), (5, "small"), (None, "small")),
        ),
    ),
)
def test_results(  # noqa: D103
    engine: EhatEngine,
    it_helpers: IntegrationTestHelpers,
    metric_names: Sequence[str],
    group_by_names: Sequence[str],
    where: Sequence[str],
    expected_rows: Sequence[_Row],
) -> None:
    _check_rows(engine, it_helpers.sql_client, metric_names, where, expected_rows, group_by_names=group_by_names)


def test_time_range(engine: EhatEngine, it_helpers: IntegrationTestHelpers) -> None:
    """The start and end of a query don't change the group either."""
    _check_rows(
        engine, it_helpers.sql_client, ("revenue",), (), (("big", 10),), group_by_names=(_GROUP,), last_day=_DAY_1
    )


@pytest.mark.parametrize(
    "metric_name",
    (
        "revenue",
        "revenue_per_order",
        "net_revenue",
        "revenue_last_2_days",
        "revenue_to_date",
        "revenue_day_before",
        "revenue_growth",
        "revenue_on_every_day",
        "buyers_with_a_visit",
    ),
)
@pytest.mark.parametrize(
    "group_by_names, where",
    (
        (("metric_time__day", "$group"), ()),
        (("metric_time__month", "$group"), ("{{ TimeDimension('metric_time', 'day') }} <> '2020-01-02'",)),
        (("metric_time__day",), ("{{ Dimension('$group') }} = 'big'",)),
        (("metric_time__day",), ("{{ Dimension('$group') }} IS NULL",)),
    ),
)
def test_same_as_written_group(
    engine: EhatEngine,
    it_helpers: IntegrationTestHelpers,
    metric_name: str,
    group_by_names: Sequence[str],
    where: Sequence[str],
) -> None:
    """Every kind of metric gives the same rows as with a normal dimension that has the groups in a column."""
    (written_names, written_filters), (names, filters) = (
        tuple(tuple(text.replace("$group", group) for text in texts) for texts in (group_by_names, where))
        for group in ("customer__written_group", _GROUP)
    )
    sql = engine.explain(
        EhatQueryRequest.create(
            metric_names=(metric_name,),
            group_by_names=written_names,
            where_constraints=written_filters,
            sql_optimization_level=SqlOptimizationLevel.O0,
        )
    ).sql_statement.sql
    expected_rows = it_helpers.sql_client.query(sql).rows
    if len(expected_rows) == 0 and (metric_name, where) != ("net_revenue", group_by_names):
        pytest.fail(f"There is nothing to compare from\n{sql}")
    _check_rows(engine, it_helpers.sql_client, (metric_name,), filters, expected_rows, group_by_names=names)


def test_listed_names(engine: EhatEngine) -> None:
    """The dimension is listed where a query accepts it, which only needs the key if there are no input dimensions."""
    for metric_names, name, is_available in (
        (["revenue"], _GROUP, True),
        (["revenue"], "seller__customer_group", True),
        (["revenue"], "store__store_size", True),
        # It's the same key as `customer`, and other dimensions don't have this name either.
        (["revenue"], "order__customer__customer_group", False),
        (["revenue"], "order__customer__region_group", False),
        (["refunded"], "order__customer__customer_group", True),
        (["refunded"], "order__customer__region_group", True),
        (["notes"], "refund__order__customer__customer_group", True),
        # There can't be as many joins as from a note to the region of a customer.
        (["notes"], "refund__order__customer__region_group", False),
        (["revenue", "visits"], _GROUP, True),
        (["revenue", "visits"], "store__store_size", False),
        (["pay"], "manager__pay_group", True),
        (["pay"], "manager__employee__pay_group", False),
        (["visits"], "store__store_size", False),
    ):
        names = {dimension.dunder_name for dimension in engine.list_dimensions(metric_names)}
        if (name in names) is not is_available:
            pytest.fail(f"Expected {name} to be listed for {metric_names}: {is_available}. Got {sorted(names)}")
        query = EhatQueryRequest.create(metric_names=metric_names, group_by_names=(name,))
        if is_available:
            engine.explain(query)
        else:
            with pytest.raises(InvalidQueryException):
                engine.explain(query)

    # It isn't a value in the orders, so it's left out with the other joined ones.
    local_names = {
        dimension.dunder_name
        for dimension in engine.simple_dimensions_for_metrics(
            ["revenue"], without_any_property=(GroupByItemProperty.JOINED,)
        )
    }
    if "order__status" not in local_names or _GROUP in local_names:
        pytest.fail(f"Got {sorted(local_names)}")

    names_without_metrics = {dimension.dunder_name for dimension in engine.list_dimensions()}
    for name in (_GROUP, "seller__customer_group", "store__store_size", "manager__pay_group"):
        if name not in names_without_metrics:
            pytest.fail(f"Expected {name} in {sorted(names_without_metrics)}")


def _create_valid_engine(it_helpers: IntegrationTestHelpers, yaml: str) -> EhatEngine:
    """Return an engine, and check the manifest as well, as an engine doesn't do that."""
    manifest = parse_yaml_files_to_validation_ready_semantic_manifest(
        [YamlConfigFile(filepath="shop.yaml", contents=yaml.replace("$schema", it_helpers.source_schema))]
    ).semantic_manifest
    errors = SemanticManifestValidator().validate_semantic_manifest(manifest).errors  # type: ignore[var-annotated]
    if errors:
        pytest.fail(f"Got {errors}")
    return _create_engine(it_helpers, yaml)


def test_dimension_with_the_name_of_a_metric(engine: EhatEngine, it_helpers: IntegrationTestHelpers) -> None:
    """The metric in the filter isn't the dimension with the same name, which uses the metric that has this filter."""
    other_engine = _create_valid_engine(
        it_helpers,
        _MANIFEST_YAML
        + """---
metric:
  name: check_rev
  type: simple
  type_params: {measure: revenue}
  filter: "{{ Metric('revenue', ['customer']) }} > 0"
---
dimension:
  name: revenue
  entity: customer
  type: categorical
  metrics: [check_rev]
  expr: "CASE WHEN check_rev >= 40 THEN 'high' ELSE 'low' END"
""",
    )
    for metric_names, group_by_names, expected_rows in (
        (("check_rev",), ("customer",), ((1, 30), (2, 40))),
        (("visits",), ("customer__revenue",), (("low", 4), (None, 1))),
        (("revenue",), ("customer__revenue",), (("low", 30), ("high", 40), (None, 80))),
    ):
        _check_rows(other_engine, it_helpers.sql_client, metric_names, (), expected_rows, group_by_names)


def test_role_without_semantic_model(engine: EhatEngine, it_helpers: IntegrationTestHelpers) -> None:
    """A store can have a role, also if no semantic model has a row for each store. Order 1 is picked up at store s2."""
    store = "    - {name: store, type: foreign, expr: store_id}\n"
    pickup_store = (
        "    - {name: store, role: pickup_store, type: foreign, "
        "expr: \"CASE WHEN order_id = 1 THEN 's2' ELSE store_id END\"}\n"
    )
    other_engine = _create_valid_engine(it_helpers, _MANIFEST_YAML.replace(store, f"{store}{pickup_store}"))
    for name, expected_rows in (
        ("store__store_size", (("large", 2), ("small", 3))),
        ("pickup_store__store_size", (("large", 3), ("small", 2))),
    ):
        _check_rows(other_engine, it_helpers.sql_client, ("orders",), (), expected_rows, (name,))


_DEFAULT_PICKUP_STORE = (
    "    - {name: store, role: pickup_store, type: foreign, expr: store_id, default_path_to: [store]}\n"
)


def test_default_role_without_entity(engine: EhatEngine, it_helpers: IntegrationTestHelpers) -> None:
    """`store` is another name for the `pickup_store`, which is the only store of an order. There is no plain `store`."""
    store = "    - {name: store, type: foreign, expr: store_id}\n"
    other_engine = _create_valid_engine(it_helpers, _MANIFEST_YAML.replace(store, _DEFAULT_PICKUP_STORE))
    is_large = "{{ Dimension('store__store_size') }} = 'large'"
    for metric_name, name, where, expected_rows in (
        ("orders", "pickup_store__store_size", (), (("large", 2), ("small", 3))),
        ("orders", "store__store_size", (), (("large", 2), ("small", 3))),
        ("orders", "store", (is_large,), (("s2", 2),)),
        ("refunded", "order__pickup_store__store_size", (), (("large", 41), ("small", 5))),
        ("refunded", "store__store_size", (), (("large", 41), ("small", 5))),
    ):
        _check_rows(other_engine, it_helpers.sql_client, (metric_name,), where, expected_rows, (name,))

    # The lists have the names of the entities in the semantic models.
    names = {dimension.dunder_name for dimension in other_engine.list_dimensions()}
    if "pickup_store__store_size" not in names or "store__store_size" in names:
        pytest.fail(f"Got {sorted(names)}")


def test_role_with_the_name_of_another_entity(engine: EhatEngine, it_helpers: IntegrationTestHelpers) -> None:
    """For a visit, `store` is a location, and that one doesn't have the size of a store.

    There is one visit at location s1, two at s2, one at s77, and one without a location.
    """
    store = "    - {name: store, type: foreign, expr: store_id}\n"
    visit = "    - {name: visit, type: primary, expr: visit_id}\n"
    location_expr = "CASE visit_id WHEN 1 THEN 's1' WHEN 2 THEN 's2' WHEN 3 THEN 's2' WHEN 4 THEN 's77' END"
    locations_yaml = """---
semantic_model:
  name: locations
  node_relation: {schema_name: $schema, alias: md_locations}
  entities:
    - {name: location, type: primary, expr: location_id}
  dimensions:
    - {name: area, type: categorical}
"""
    other_engine = _create_valid_engine(
        it_helpers,
        _MANIFEST_YAML.replace(store, _DEFAULT_PICKUP_STORE).replace(
            visit, f'{visit}    - {{name: location, role: store, type: foreign, expr: "{location_expr}"}}\n'
        )
        + locations_yaml,
    )
    is_large = "{{ Dimension('$name') }} = 'large'"
    for metric_name, name, where, expected_rows in (
        ("visits", "store__area", (), (("north", 1), ("south", 2), ("west", 1), (None, 1))),
        ("orders", "pickup_store__store_size", (), (("large", 2), ("small", 3))),
        ("orders", "pickup_store", (is_large.replace("$name", "pickup_store__store_size"),), (("s2", 2),)),
        ("refunded", "order__pickup_store__store_size", (), (("large", 41), ("small", 5))),
    ):
        _check_rows(other_engine, it_helpers.sql_client, (metric_name,), where, expected_rows, (name,))

    # For an order, `store` still is the `pickup_store`. But the name can mean two things now, so the dimension needs the role.
    for metric_name in ("visits", "orders", "refunded"):
        for group_by_names, where in (
            (("store__store_size",), ()),
            ((), (is_large.replace("$name", "store__store_size"),)),
        ):
            with pytest.raises((InvalidQueryException, UnableToSatisfyQueryError)):
                other_engine.explain(
                    EhatQueryRequest.create(
                        metric_names=(metric_name,), group_by_names=group_by_names, where_constraints=where
                    )
                )


def test_other_paths() -> None:
    """The other ways to get to a store are found, also if no semantic model has a row for each store."""
    yaml = _MANIFEST_YAML.replace("$schema", "shop")
    for old, new in (
        (
            "    - {name: order, type: foreign, expr: order_id}\n",
            "    - {name: order, type: foreign, expr: order_id, default_path_to: [store, customer]}\n"
            "    - {name: visit, type: foreign, expr: visit_id}\n",
        ),
        (
            "    - {name: visit, type: primary, expr: visit_id}\n",
            "    - {name: visit, type: primary, expr: visit_id}\n    - {name: store, type: foreign, expr: page}\n",
        ),
    ):
        yaml = yaml.replace(old, new)
    manifest = parse_yaml_files_to_validation_ready_semantic_manifest(
        [YamlConfigFile(filepath="shop.yaml", contents=yaml)]
    ).semantic_manifest
    compiler = EhatCompiler(manifest, SqlEngine.DUCKDB)
    # From the notes, no joins are left after the order and the visit. The store only needs a key from those.
    for metric_name, start in (("refunded", ""), ("notes", "refund__")):
        (paths,) = compiler.compile((metric_name,), ("store__store_size",)).other_paths
        expected_names = (f"{start}order__store__store_size", (f"{start}visit__store__store_size",))
        if (paths.full_name, paths.other_full_names) != expected_names:
            pytest.fail(f"Got {paths}")


def test_without_list_of_stores(engine: EhatEngine) -> None:
    """A query without a metric can't say which stores it means."""
    with pytest.raises(UnableToSatisfyQueryError) as exception_info:
        engine.explain(EhatQueryRequest.create(metric_names=(), group_by_names=("store__store_size",)))
    for text in ("store__store_size", "there is none", "Add a metric"):
        if text not in str(exception_info.value):
            pytest.fail(f"Expected {text} in: {exception_info.value}")


@pytest.mark.parametrize(
    "metric_names, group_by_names, where, expected_models",
    (
        (("visits",), (_GROUP,), (), {"visits", "orders"}),
        (("visits",), (), (_IS_BIG,), {"visits", "orders"}),
        (("visits",), ("customer__region_group",), (), {"visits", "orders", "customers"}),
        (("pay",), ("manager__pay_group",), (), {"employees"}),
        # The path of the refunds to the customer is through the order.
        (("visits",), ("customer__copy_net_revenue",), (), {"visits", "orders", "refunds"}),
        # The definition of the metric has a filter with such a dimension.
        (("visits",), ("customer__copy_revenue_of_big",), (), {"visits", "orders"}),
        (("visits",), ("visit",), (), {"visits"}),
    ),
)
def test_read_models(
    engine: EhatEngine,
    metric_names: Sequence[str],
    group_by_names: Sequence[str],
    where: Sequence[str],
    expected_models: set[str],
) -> None:
    """The plan has the models that the metrics are calculated from."""
    models = engine.explain(
        EhatQueryRequest.create(metric_names=metric_names, group_by_names=group_by_names, where_constraints=where)
    ).dataflow_plan.source_semantic_models
    if {model.semantic_model_name for model in models} != expected_models:
        pytest.fail(f"Expected {expected_models}, got {models}")


_SAVED_QUERIES_YAML = """
---
saved_query:
  name: $name
  query_params: {metrics: [$metric], group_by: ["TimeDimension('metric_time', 'day')", "Dimension('$group')"]}
"""


@pytest.mark.parametrize(
    "metric_name, group_name, relation, time_column, reason",
    (
        # A new visit only changes the day of the visit, and a new order can change the group of every visit.
        ("visits", _GROUP, "md_visits", "visited_at", None),
        ("visits", _GROUP, "md_orders", "ordered_at", "dimension_or_unknown_relation_changed:shop.md_orders"),
        # The orders have both the revenue that is asked for, and the one that the group is from.
        ("revenue", _GROUP, "md_orders", "ordered_at", "dimension_or_unknown_relation_changed:shop.md_orders"),
        (
            "visits",
            "customer__copy_net_revenue",
            "md_refunds",
            "TIMESTAMP '2020-01-04'",
            "dimension_or_unknown_relation_changed:shop.md_refunds",
        ),
        # The dimension is from the visits, and only the filter in the definition of that metric reads the orders.
        (
            "revenue",
            "customer__copy_visits_of_big",
            "md_orders",
            "ordered_at",
            "dimension_or_unknown_relation_changed:shop.md_orders",
        ),
        (
            "revenue_of_big",
            "order__status",
            "md_orders",
            "ordered_at",
            "dimension_or_unknown_relation_changed:shop.md_orders",
        ),
        ("revenue", "order__status", "md_orders", "ordered_at", None),
        # It's the visits of this query that are added up by day, and not the ones that the group is from.
        (
            "visits",
            "customer__copy_visits",
            "md_visits",
            "visited_at",
            "dimension_or_unknown_relation_changed:shop.md_visits",
        ),
    ),
)
def test_changed_rows(metric_name: str, group_name: str, relation: str, time_column: str, reason: str | None) -> None:
    """A change in a table that a metric of the dimension reads can affect every day."""
    yaml = _MANIFEST_YAML + _COPIES_YAML + _SAVED_QUERIES_YAML
    for old, new in (("$schema", "shop"), ("$name", "by_day"), ("$metric", metric_name), ("$group", group_name)):
        yaml = yaml.replace(old, new)
    manifest = parse_yaml_files_to_validation_ready_semantic_manifest(
        [YamlConfigFile(filepath="shop.yaml", contents=yaml)]
    ).semantic_manifest
    compiler = EhatCompiler(manifest, SqlEngine.DUCKDB)
    result = compiler.map_affected_buckets("by_day", (ChangedDates(f"shop.{relation}", time_column, ("2020-01-02",)),))
    if result.reason != reason or result.full_rebuild_required is (reason is None):
        pytest.fail(f"Expected {reason}, got {result}")
    if reason is None and result.ranges != (DateRange("2020-01-02", "2020-01-03"),):
        pytest.fail(f"Got {result.ranges}")
    relation_to_kind = {
        relation.relation: relation.kind for relation in compiler.compile(saved_query="by_day").referenced_relations
    }
    fact_table = {"visits": "md_visits"}.get(metric_name, "md_orders")
    for name, kind in relation_to_kind.items():
        if (kind == "fact") is not (name == f"shop.{fact_table}"):
            pytest.fail(f"Only the rows of {fact_table} have a day of the result. Got {relation_to_kind}")
    if f"shop.{relation}" not in relation_to_kind:
        pytest.fail(f"Expected {relation} in {relation_to_kind}")


@pytest.mark.parametrize(
    "renderer",
    (
        BigQuerySqlPlanRenderer(),
        ClickHouseSqlPlanRenderer(),
        DatabricksSqlPlanRenderer(),
        DuckDbSqlPlanRenderer(),
        PostgresSQLSqlPlanRenderer(),
        RedshiftSqlPlanRenderer(),
        SnowflakeSqlPlanRenderer(),
    ),
    ids=lambda renderer: renderer.__class__.__name__,
)
@pytest.mark.parametrize("level", (SqlOptimizationLevel.O0, SqlOptimizationLevel.O5))
def test_rendered_join(engine: EhatEngine, renderer: DefaultSqlPlanRenderer, level: SqlOptimizationLevel) -> None:
    """The revenue is joined by the customer, and the `expr` goes to the warehouse as it is."""
    sql_plan = engine.explain(
        EhatQueryRequest.create(metric_names=("visits",), group_by_names=(_GROUP,), sql_optimization_level=level)
    ).convert_to_sql_plan_result.sql_plan
    sql = re.sub(r"\s+", " ", renderer.render_sql_plan(sql_plan).sql)
    for text in (
        "CASE WHEN revenue >= 30 THEN 'big' ELSE 'small' END",
        "WHEN customer IS NULL THEN NULL",
        "LEFT OUTER JOIN",
        "GROUP BY",
    ):
        if text not in re.sub(r"\b\w+\.customer IS", "customer IS", sql):
            pytest.fail(f"Expected {text} in\n{sql}")
    if re.search(r"ON \w+\.customer(_id)? = \w+\.customer\b", sql) is None:
        pytest.fail(f"Expected a join by the customer in\n{sql}")


@pytest.mark.parametrize(
    "metric_names, group_by_names",
    (
        (("orders",), ("current_date__dated_revenue",)),
        # Here, the query has the key itself as well.
        (("orders",), ("current_date", "current_date__dated_revenue")),
    ),
)
def test_entity_with_the_name_of_a_function(
    engine: EhatEngine, it_helpers: IntegrationTestHelpers, metric_names: Sequence[str], group_by_names: Sequence[str]
) -> None:
    """`CURRENT_DATE` is the date of today, also if that's the name of the key that the metric is joined by."""
    sql_client = it_helpers.sql_client
    if sql_client.sql_engine_type is SqlEngine.CLICKHOUSE:
        pytest.skip("It needs parentheses there, so it can't be a column.")
    store = "    - {name: store, type: foreign, expr: store_id}\n"
    dimension_yaml = """---
dimension:
  name: dated_revenue
  entity: current_date
  type: categorical
  metrics: [orders]
  expr: "CONCAT(CAST(orders AS VARCHAR), ' ', CAST(CURRENT_DATE AS VARCHAR))"
"""
    other_engine = _create_engine(
        it_helpers,
        _MANIFEST_YAML.replace(store, f"{store}    - {{name: current_date, type: foreign, expr: store_id}}\n")
        + dimension_yaml,
    )
    ((today,),) = sql_client.query("SELECT CAST(CURRENT_DATE AS VARCHAR)").rows
    store_rows = (("s1", f"2 {today}", 2), ("s2", f"2 {today}", 2), ("s3", f"1 {today}", 1))
    expected_rows = store_rows if "current_date" in group_by_names else ((f"2 {today}", 4), (f"1 {today}", 1))
    _check_rows(other_engine, sql_client, metric_names, (), expected_rows, group_by_names)
