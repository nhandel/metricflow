"""Run data checks on small tables with one problem each, and compare them with the numbers that change."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from datetime import date, datetime
from typing import Any, NamedTuple, TypeAlias

import duckdb
import pytest
import sqlglot
from _pytest.fixtures import FixtureRequest
from ehat_semantics.test_helpers.config_helpers import EhatTestConfiguration

from ehat import EhatCompiler, EhatQueryError
from ehat.protocols.sql_client import SqlEngine
from ehat.validation.data_checks import CheckedColumn, DataCheck, DataCheckKind, DataCheckLevel, data_checks
from ehat_semantic_interfaces.parsing.dir_to_model import parse_yaml_files_to_validation_ready_semantic_manifest
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from tests_ehat import TESTS_EHAT_DIRECTORY_ANCHOR
from tests_ehat.snapshot_utils import assert_str_snapshot_equal

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.duckdb_only

_Rows: TypeAlias = Sequence[tuple[Any, ...]]  # type: ignore[misc]

_CALENDAR = """
project_configuration:
  time_spines:
    - node_relation: {schema_name: main, alias: days}
      primary_column: {name: day, time_granularity: day}
      custom_granularities: [{name: fiscal_month}]
"""

_ORDERS = """
semantic_model:
  name: orders
  node_relation: {schema_name: main, alias: orders}
  defaults: {agg_time_dimension: ordered_at}
  entities:
    - {name: order, type: primary, expr: order_id}
    - {name: customer, type: foreign, expr: customer_id}
  dimensions:
    - {name: ordered_at, type: time, type_params: {time_granularity: day}}
    - {name: status, type: categorical}
---
metric:
  name: revenue
  type: simple
  type_params: {expr: amount, metric_aggregation_params: {semantic_model: orders, agg: sum}}
"""

_CUSTOMERS = """
semantic_model:
  name: customers
  node_relation: {schema_name: main, alias: customers}
  entities: [{name: customer, type: primary, expr: customer_id}]
  dimensions: [{name: country, type: categorical}]
"""

_CUSTOMERS_WITH_DATE = """
semantic_model:
  name: customers
  node_relation: {schema_name: main, alias: customers}
  defaults: {agg_time_dimension: joined_at}
  entities:
    - {name: customer_row, type: primary, expr: id}
    - {name: customer, type: KEY_TYPE, expr: customer_id}
  dimensions:
    - {name: country, type: categorical}
    - {name: joined_at, type: time, type_params: {time_granularity: day}}
---
metric:
  name: seats
  type: simple
  type_params: {expr: seats, metric_aggregation_params: {semantic_model: customers, agg: sum}}
"""

_CUSTOMER_GROUP = """
dimension:
  name: customer_group
  entity: customer
  type: categorical
  dimensions: [country]
  metrics: [revenue]
  expr: "CASE WHEN revenue > 100 THEN 'big' ELSE country END"
"""

_TIERS = """
semantic_model:
  name: tiers
  node_relation: {schema_name: main, alias: tiers}
  primary_entity: tier_row
  entities: [{name: customer, type: natural, expr: customer_id}]
  dimensions:
    - {name: tier, type: categorical}
    - {name: valid_from, type: time, type_params: {time_granularity: day, validity_params: {is_start: true}}}
    - {name: valid_to, type: time, type_params: {time_granularity: day, validity_params: {is_end: true}}}
"""

_CREATE_TABLES = """
CREATE TABLE days AS
    SELECT CAST(day AS DATE) AS day, IF(day < DATE '2026-01-26', 'FM1', 'FM2') AS fiscal_month
    FROM range(DATE '2026-01-01', DATE '2026-03-01', INTERVAL 1 DAY) AS days(day);
CREATE TABLE orders(order_id INT, customer_id INT, amount INT, ordered_at DATE, status TEXT);
INSERT INTO orders VALUES
    (1, 1, 100, '2026-01-05', 'paid'), (2, 1, 50, '2026-01-20', 'open'), (3, 2, 30, '2026-02-03', 'paid');
CREATE TABLE customers(id INT, customer_id INT, country TEXT, joined_at DATE, seats INT);
INSERT INTO customers VALUES (10, 1, 'US', '2026-01-01', 3), (11, 2, 'DE', '2026-01-02', 4);
CREATE TABLE tiers(customer_id INT, tier TEXT, valid_from DATE, valid_to DATE);
INSERT INTO tiers VALUES
    (1, 'silver', '2026-01-01', '2026-01-10'), (1, 'gold', '2026-01-10', NULL), (2, 'gold', '2026-01-01', NULL);
"""


def _compiler(*documents: str, sql_engine: SqlEngine = SqlEngine.DUCKDB) -> EhatCompiler:
    contents = "---".join((_CALENDAR, *documents))
    result = parse_yaml_files_to_validation_ready_semantic_manifest(
        [YamlConfigFile(filepath="shop.yaml", contents=contents)], apply_transformations=False
    )
    return EhatCompiler(result.semantic_manifest, sql_engine)


def _database(*statements: str) -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect()
    connection.execute("".join((_CREATE_TABLES, *(f"{statement};" for statement in statements))))
    return connection


class _Found(NamedTuple):
    """A check that returned rows."""

    kind: DataCheckKind
    level: DataCheckLevel
    columns: Sequence[tuple[str | None, str]]
    rows: _Rows


def _run(compiler: EhatCompiler, connection: duckdb.DuckDBPyConnection) -> Sequence[_Found]:
    """Run all checks, and return those that find something."""
    return [
        _Found(check.kind, check.level, list(check.checked_columns), rows)
        for check in data_checks(compiler)
        if (rows := sorted(connection.execute(check.sql).fetchall(), key=str))
    ]


def _query(
    compiler: EhatCompiler,
    connection: duckdb.DuckDBPyConnection,
    metrics: Sequence[str],
    group_by: Sequence[str] = (),
    where: Sequence[str] = (),
) -> _Rows:
    return sorted(connection.execute(compiler.compile(metrics, group_by, where).sql).fetchall(), key=str)


def _find(checks: Sequence[DataCheck], kind: DataCheckKind, semantic_model_name: str, name: str) -> Sequence[DataCheck]:
    return [
        check
        for check in checks
        if check.kind is kind and CheckedColumn(semantic_model_name, name) in check.checked_columns
    ]


def test_good_rows() -> None:
    """Nothing is found, also in a table where a row starts on the day that the one before it ends."""
    assert _run(_compiler(_ORDERS, _CUSTOMERS, _TIERS), _database()) == []


def test_duplicate_primary_key() -> None:
    """Customer 1 is in two rows, so the 150 of their orders count twice."""
    compiler = _compiler(_ORDERS, _CUSTOMERS)
    connection = _database("INSERT INTO customers VALUES (12, 1, 'US', '2026-01-03', 5)")
    assert _query(compiler, connection, ["revenue"], ["customer__country"]) == [("DE", 30), ("US", 300)]
    assert _run(compiler, connection) == [
        _Found(DataCheckKind.DUPLICATE_KEY, DataCheckLevel.FAIL, [("customers", "customer")], [(1, 2)])
    ]


@pytest.mark.parametrize("key_type", ("unique", "primary"))
def test_null_keys_never_change_other_numbers(key_type: str) -> None:
    """Two customers without an ID don't match the two orders without a customer, or each other.

    So only a metric about the customers themselves adds them up, in the group without a customer.
    """
    customers = _CUSTOMERS_WITH_DATE.replace("KEY_TYPE", key_type)
    if key_type == "primary":
        customers = customers.replace("    - {name: customer_row, type: primary, expr: id}\n", "")
    compiler = _compiler(
        _ORDERS.replace("expr: customer_id}", "expr: customer_id, related_name: orders}").replace(
            "  dimensions:\n",
            "  measures: [{name: order_count, agg: count}]\n"
            "  dimensions:\n"
            "    - {name: number_of_orders, type: categorical, measure: order_count, entity: customer}\n",
        ),
        customers,
        _CUSTOMER_GROUP,
    )
    orders = "INSERT INTO orders VALUES (4, NULL, 7, '2026-01-06', 'paid'), (5, NULL, 8, '2026-01-07', 'paid')"
    null_customers = (
        "INSERT INTO customers VALUES (12, NULL, 'XX', '2026-01-03', 100), (13, NULL, 'XX', '2026-01-04', 1000)"
    )
    before, after = _database(orders), _database(orders, null_customers)

    exists = "EXISTS(customer__orders WHERE status = 'paid')"
    cases: Sequence[tuple[Sequence[str], Sequence[str], Sequence[str], _Rows]] = (
        (["revenue"], ["customer__country"], [], [("DE", 30), ("US", 150), (None, 15)]),
        (["revenue"], ["customer"], [], [(1, 150), (2, 30), (None, 15)]),
        (["revenue"], [], ["{{ Dimension('customer__country') }} IS NULL"], [(15,)]),
        (["revenue"], [], ["{{ Metric('seats', ['customer']) }} > 0"], [(180,)]),
        (["seats"], [], ["{{ Metric('revenue', ['customer']) }} > 5"], [(7,)]),
        (["revenue"], ["customer__number_of_orders"], [], [(1, 30), (2, 150), (None, 15)]),
        (["revenue"], ["customer__customer_group"], [], [("DE", 30), ("big", 150), (None, 15)]),
        (["seats"], [], [exists], [(7,)]),
        (["seats"], ["customer"], [exists], [(1, 3), (2, 4)]),
    )
    for metrics, group_by, where, expected_rows in cases:
        assert _query(compiler, before, metrics, group_by, where) == expected_rows
        assert _query(compiler, after, metrics, group_by, where) == expected_rows

    both = ["revenue", "seats"]
    assert _query(compiler, before, both, ["customer"]) == [(1, 150, 3), (2, 30, 4), (None, 15, None)]
    assert _query(compiler, after, both, ["customer"]) == [(1, 150, 3), (2, 30, 4), (None, 15, 1100)]
    # The orders without a customer aren't orders of the customers without an ID.
    assert _query(compiler, before, ["seats"], [], [f"NOT {exists}"]) == [(None,)]
    assert _query(compiler, after, ["seats"], [], [f"NOT {exists}"]) == [(1100,)]

    assert _run(compiler, after) == [
        _Found(
            DataCheckKind.NULL_KEY,
            DataCheckLevel.FAIL if key_type == "primary" else DataCheckLevel.REPORT,
            [("customers", "customer")],
            [(None, 2)],
        )
    ]


def test_overlapping_validity() -> None:
    """Customer 1 has two tiers on January 20, so that order counts twice."""
    compiler = _compiler(_ORDERS, _TIERS)
    connection = _database("INSERT INTO tiers VALUES (1, 'bronze', '2026-01-15', NULL)")
    # The sum is 180 without this.
    assert sum(row[1] for row in _query(compiler, connection, ["revenue"], ["customer__tier"])) == 230
    assert _run(compiler, connection) == [
        _Found(
            DataCheckKind.OVERLAPPING_VALIDITY,
            DataCheckLevel.FAIL,
            [("tiers", "customer")],
            [(1, date(2026, 1, 10), None, date(2026, 1, 15))],
        )
    ]


def test_no_valid_row_at_the_date_of_the_metric() -> None:
    """The customer has a tier, but not when they ordered."""
    compiler = _compiler(_ORDERS, _TIERS)
    connection = _database("UPDATE tiers SET valid_from = '2026-02-20' WHERE customer_id = 2")
    assert (None, 30) in _query(compiler, connection, ["revenue"], ["customer__tier"])
    unmatched = _Found(DataCheckKind.UNMATCHED_FOREIGN_KEY, DataCheckLevel.REPORT, [("orders", "customer")], [(2, 1)])
    assert _run(compiler, connection) == [unmatched]

    # With another metric that uses the date of the payment, there's a check for each date.
    orders_with_payments = _ORDERS.replace(
        "    - {name: status,",
        "    - {name: paid_at, type: time, type_params: {time_granularity: day}}\n    - {name: status,",
    )
    payments = _ORDERS.split("---")[1].replace("name: revenue", "name: payments")
    payments = payments.replace("agg: sum", "agg: sum, agg_time_dimension: paid_at")
    connection.execute("ALTER TABLE orders ADD COLUMN paid_at DATE DEFAULT '2026-02-25'")
    compiler = _compiler(orders_with_payments, payments, _TIERS)
    assert _run(compiler, connection) == [unmatched]
    connection.execute("UPDATE orders SET paid_at = '2026-01-02', ordered_at = '2026-02-25' WHERE order_id = 3")
    assert _run(compiler, connection) == [unmatched]


def test_repeated_day_in_calendar() -> None:
    """January 5 is in the calendar twice, so its 100 count twice by custom month."""
    compiler = _compiler(_ORDERS)
    connection = _database("INSERT INTO days VALUES ('2026-01-05', 'FM1')")
    assert _query(compiler, connection, ["revenue"], ["metric_time__fiscal_month"]) == [("FM1", 250), ("FM2", 30)]
    assert _run(compiler, connection) == [
        _Found(DataCheckKind.DUPLICATE_KEY, DataCheckLevel.FAIL, [(None, "day")], [(date(2026, 1, 5), 2)])
    ]


_REVENUE_WITH_MEASURE = (
    _ORDERS.split("---")[0]
    + """  measures: [{name: amount_sum, agg: sum, expr: amount, agg_time_dimension: ordered_at}]
---
metric:
  name: revenue
  type: simple
  type_params: {measure: {name: amount_sum}}
"""
)


@pytest.mark.parametrize("orders", (_ORDERS, _REVENUE_WITH_MEASURE), ids=("metric", "metric_with_measure"))
def test_dates_of_metrics(orders: str) -> None:
    """Order 4 has no date, and the calendar ends before order 5."""
    compiler = _compiler(orders, _CUSTOMERS)
    connection = _database(
        "INSERT INTO orders VALUES (4, 1, 7, NULL, 'paid'), (5, 1, 11, '2026-03-05', 'paid')",
    )
    columns = [("orders", "ordered_at")]
    assert _run(compiler, connection) == [
        _Found(DataCheckKind.NULL_DATE, DataCheckLevel.REPORT, columns, [(None, 1)]),
        _Found(DataCheckKind.DATE_NOT_IN_CALENDAR, DataCheckLevel.REPORT, columns, [(datetime(2026, 3, 5, 0, 0), 1)]),
    ]


def test_date_that_no_metric_uses_can_be_null() -> None:
    """For example, an order that isn't shipped yet."""
    orders = _ORDERS.replace(
        "    - {name: status,",
        "    - {name: shipped_at, type: time, type_params: {time_granularity: day}}\n    - {name: status,",
    )
    connection = _database("ALTER TABLE orders ADD COLUMN shipped_at DATE")
    assert _run(_compiler(orders), connection) == []


def test_monthly_date_is_not_looked_up_in_a_daily_calendar() -> None:  # noqa: D103
    checks = data_checks(_compiler(_ORDERS.replace("{time_granularity: day}", "{time_granularity: month}")))
    assert _find(checks, DataCheckKind.DATE_NOT_IN_CALENDAR, "orders", "ordered_at") == []


_SHIPMENTS = """
semantic_model:
  name: shipments
  node_relation: {schema_name: main, alias: shipments}
  defaults: {agg_time_dimension: shipped_at}
  primary_entity: shipment_row
  entities:
    - {name: shipment, type: unique, expr: shipment_id}
    - {name: customer, type: foreign, expr: customer_id}
  measures: [MEASURES]
  dimensions: [{name: shipped_at, type: time, type_params: {time_granularity: day}}]
"""
_SENT_SHIPMENTS = "{name: sent_shipments, agg: count, where: status = 'sent', create_metric: true}"
_ALL_SHIPMENTS = "{name: all_shipments, agg: count, create_metric: true}"
_LAST_STATUS = "{name: last_status, agg: max_by, expr: status, agg_params: {order_by: shipped_at}, create_metric: true}"


def test_metric_with_where() -> None:
    """Shipment 2 isn't sent yet, so it has no date. That only matters if a metric counts it."""
    create_shipments = """
        CREATE TABLE shipments(shipment_id INT, customer_id INT, status TEXT, shipped_at DATE);
        INSERT INTO shipments VALUES (1, 1, 'sent', '2026-01-05'), (2, 1, 'open', NULL)
    """
    sent_shipments = _compiler(_SHIPMENTS.replace("MEASURES", _SENT_SHIPMENTS), _TIERS)
    connection = _database(create_shipments)
    assert _query(sent_shipments, connection, ["sent_shipments"], ["metric_time"]) == [(datetime(2026, 1, 5), 1)]
    assert _run(sent_shipments, connection) == []

    all_shipments = _compiler(_SHIPMENTS.replace("MEASURES", f"{_SENT_SHIPMENTS}, {_ALL_SHIPMENTS}"), _TIERS)
    assert (None, 1) in _query(all_shipments, connection, ["all_shipments"], ["metric_time"])
    # It also includes the rows for the other metric.
    assert len(_find(data_checks(all_shipments), DataCheckKind.NULL_DATE, "shipments", "shipped_at")) == 1
    report = DataCheckLevel.REPORT
    customer, date_column = CheckedColumn("shipments", "customer"), CheckedColumn("shipments", "shipped_at")
    assert _run(all_shipments, connection) == [
        _Found(DataCheckKind.UNMATCHED_FOREIGN_KEY, report, [customer], [(1, 1)]),
        _Found(DataCheckKind.NULL_DATE, report, [date_column], [(None, 1)]),
    ]

    # Shipment 3 is sent, and has no date. Shipment 4 is from before the customer had a tier.
    connection = _database(
        create_shipments,
        "INSERT INTO shipments VALUES (3, 2, 'sent', NULL), (4, 2, 'sent', '2026-01-01')",
        "UPDATE tiers SET valid_from = '2026-01-02' WHERE customer_id = 2",
    )
    assert _run(sent_shipments, connection) == [
        _Found(DataCheckKind.UNMATCHED_FOREIGN_KEY, report, [customer], [(2, 2)]),
        _Found(DataCheckKind.NULL_DATE, report, [date_column], [(None, 1)]),
    ]
    descriptions = [check.description for check in data_checks(sent_shipments)]
    assert "`shipped_at` in the rows of main.shipments with `status = 'sent'` is never NULL." in descriptions
    assert (
        "Each `customer_id` in the rows of main.shipments with `status = 'sent'` is the `customer_id` of a row in "
        "main.tiers that is valid at `shipped_at`."
    ) in descriptions


_LAST_STATUS_METRIC = """
metric:
  name: last_status
  type: simple
  type_params:
    expr: status
    metric_aggregation_params: {semantic_model: shipments, agg: max_by, agg_params: {order_by: shipped_at}}
"""
# It's in a semantic model of its own, which has the same table.
_LAST_STATUS_DIMENSION = """
semantic_model:
  name: shipment_rows
  node_relation: {schema_name: main, alias: shipments}
  primary_entity: shipment_row
  entities:
    - {name: shipment_key, type: unique, expr: shipment_id}
    - {name: customer, type: foreign, expr: customer_id}
  measures: [{name: latest, agg: max_by, expr: status, agg_params: {order_by: shipped_at}}]
  dimensions: [{name: latest_status, type: categorical, measure: latest, entity: customer}]
"""


@pytest.mark.parametrize(
    "measures, documents, level",
    (
        (_ALL_SHIPMENTS, (), DataCheckLevel.REPORT),
        (f"{_ALL_SHIPMENTS}, {_LAST_STATUS}", (), DataCheckLevel.FAIL),
        # Nothing uses the measure.
        (f"{_ALL_SHIPMENTS}, {_LAST_STATUS.replace(', create_metric: true', '')}", (), DataCheckLevel.REPORT),
        (_ALL_SHIPMENTS, (_LAST_STATUS_METRIC,), DataCheckLevel.FAIL),
        (_ALL_SHIPMENTS, (_LAST_STATUS_DIMENSION,), DataCheckLevel.FAIL),
    ),
    ids=("no_choice", "measure", "unused_measure", "metric", "dimension"),
)
def test_unique_key_that_chooses_a_row(measures: str, documents: Sequence[str], level: DataCheckLevel) -> None:
    """Without a shipment ID, nothing says which of two shipments on the same day is the last one."""
    shipments = _SHIPMENTS.replace("MEASURES", measures).replace(
        "    - {name: customer,", "    - {name: label, type: unique, expr: label_id}\n    - {name: customer,"
    )
    checks = data_checks(_compiler(shipments, *documents))
    (check,) = _find(checks, DataCheckKind.NULL_KEY, "shipments", "shipment")
    assert check.level is level
    # This only uses the first unique key.
    (check,) = _find(checks, DataCheckKind.NULL_KEY, "shipments", "label")
    assert check.level is DataCheckLevel.REPORT


def test_top_level_dimension() -> None:
    """It has the values of its inputs, so the checks are the ones for the joins to them."""
    compiler = _compiler(_ORDERS, _CUSTOMERS, _CUSTOMER_GROUP)
    assert data_checks(compiler) == data_checks(_compiler(_ORDERS, _CUSTOMERS))
    group_by = ["customer__customer_group"]
    assert _query(compiler, _database(), ["revenue"], group_by) == [("DE", 30), ("big", 150)]
    connection = _database("INSERT INTO customers VALUES (12, 1, 'US', '2026-01-03', 5)")
    assert _query(compiler, connection, ["revenue"], group_by) == [("DE", 30), ("big", 300)]
    assert [found.kind for found in _run(compiler, connection)] == [DataCheckKind.DUPLICATE_KEY]


_SNAPSHOTS = """
semantic_model:
  name: snapshots
  node_relation: {schema_name: main, alias: snapshots}
  entities: [{name: customer, type: primary, expr: customer_id}]
  dimensions:
    - {name: ds, type: time, is_partition: true, expr: snapshot_day, type_params: {time_granularity: day}}
    - {name: plan, type: categorical}
"""

_VISITS = """
semantic_model:
  name: visits
  node_relation: {schema_name: main, alias: visits}
  defaults: {agg_time_dimension: ds}
  entities:
    - {name: visit, type: primary, expr: visit_id}
    - {name: customer, type: foreign, expr: customer_id}
  dimensions: [{name: ds, type: time, is_partition: true, type_params: {time_granularity: day}}]
---
metric:
  name: visits
  type: simple
  type_params: {expr: visit_id, metric_aggregation_params: {semantic_model: visits, agg: count}}
"""

_CREATE_SNAPSHOTS = """
CREATE TABLE snapshots(customer_id INT, snapshot_day DATE, plan TEXT);
INSERT INTO snapshots VALUES (1, '2026-01-05', 'a'), (1, '2026-01-06', 'b'), (2, '2026-01-05', 'a');
CREATE TABLE visits(visit_id INT, customer_id INT, ds DATE);
INSERT INTO visits VALUES (1, 1, '2026-01-05'), (2, 1, '2026-01-06'), (3, 2, '2026-01-06')
"""


def test_partitions() -> None:
    """The key has to be unique by the partitions that the join uses, which depends on the other table."""
    duplicate_rule = "No two rows of main.snapshots have the same `customer_id`"
    connection = _database(_CREATE_SNAPSHOTS)

    # Visits have the partition as well, so each of them has one snapshot, or none for visit 3.
    compiler = _compiler(_VISITS, _SNAPSHOTS)
    checks = data_checks(compiler)
    assert [check.description for check in _find(checks, DataCheckKind.DUPLICATE_KEY, "snapshots", "customer")] == [
        f"{duplicate_rule} and the same `snapshot_day`."
    ]
    assert _query(compiler, connection, ["visits"], ["customer__plan"]) == [("a", 1), ("b", 1), (None, 1)]
    unmatched = _Found(DataCheckKind.UNMATCHED_FOREIGN_KEY, DataCheckLevel.REPORT, [("visits", "customer")], [(2, 1)])
    assert _run(compiler, connection) == [unmatched]

    # Orders don't have it, so each order of customer 1 counts for both snapshots.
    compiler = _compiler(_ORDERS, _VISITS, _SNAPSHOTS)
    checks = data_checks(compiler)
    assert [check.description for check in _find(checks, DataCheckKind.DUPLICATE_KEY, "snapshots", "customer")] == [
        f"{duplicate_rule}."
    ]
    assert _query(compiler, connection, ["revenue"], ["customer__plan"]) == [("a", 180), ("b", 150)]
    duplicate = _Found(DataCheckKind.DUPLICATE_KEY, DataCheckLevel.FAIL, [("snapshots", "customer")], [(1, 2)])
    assert _run(compiler, connection) == [duplicate, unmatched]

    # Nothing is joined to it.
    checks = data_checks(_compiler(_ORDERS.replace("name: customer,", "name: buyer,"), _SNAPSHOTS))
    assert [check.description for check in _find(checks, DataCheckKind.DUPLICATE_KEY, "snapshots", "customer")] == [
        f"{duplicate_rule} and the same `snapshot_day`."
    ]


_ACCOUNTS = """
semantic_model:
  name: accounts
  node_relation: {schema_name: main, alias: accounts}
  defaults: {agg_time_dimension: opened_at}
  entities:
    - {name: account, type: primary, expr: account_id}
    - {name: customer, type: foreign, expr: customer_id}
  dimensions: [{name: opened_at, type: time, type_params: {time_granularity: day}}]
"""
_ACCOUNT_COUNT = """
metric:
  name: account_count
  type: simple
  type_params: {expr: account_id, metric_aggregation_params: {semantic_model: accounts, agg: count}}
"""


def test_partitions_through_another_table() -> None:
    """The accounts have no partition, but each visit has one snapshot, as the day of the visit is compared as well."""
    visits = _VISITS.replace("name: customer, type: foreign, expr: customer_id", "name: account, type: foreign")
    connection = _database(
        """
        CREATE TABLE snapshots(customer_id INT, snapshot_day DATE, plan TEXT);
        INSERT INTO snapshots VALUES (1, '2026-01-05', 'a'), (1, '2026-01-06', 'b');
        CREATE TABLE accounts(account_id INT, customer_id INT, opened_at DATE);
        INSERT INTO accounts VALUES (7, 1, '2026-01-01');
        CREATE TABLE visits(visit_id INT, account INT, ds DATE);
        INSERT INTO visits VALUES (1, 7, '2026-01-05'), (2, 7, '2026-01-06')
        """
    )
    compiler = _compiler(visits, _ACCOUNTS, _SNAPSHOTS)
    assert _query(compiler, connection, ["visits"], ["account__customer__plan"]) == [("a", 1), ("b", 1)]
    assert _run(compiler, connection) == []

    # A metric about the accounts counts the account for both snapshots.
    duplicate = _Found(
        DataCheckKind.DUPLICATE_KEY, DataCheckLevel.FAIL, [CheckedColumn("snapshots", "customer")], [(1, 2)]
    )
    compiler = _compiler(visits, _ACCOUNTS, _ACCOUNT_COUNT, _SNAPSHOTS)
    assert _query(compiler, connection, ["account_count"], ["customer__plan"]) == [("a", 1), ("b", 1)]
    assert _run(compiler, connection) == [duplicate]

    # And so does a metric about visits if their day isn't a partition.
    visits = visits.replace("dimension: ds", "dimension: visited_at")
    visits = visits.replace("name: ds, type: time, is_partition: true,", "name: visited_at, expr: ds, type: time,")
    compiler = _compiler(visits, _ACCOUNTS, _SNAPSHOTS)
    assert _query(compiler, connection, ["visits"], ["account__customer__plan"]) == [("a", 2), ("b", 2)]
    assert _run(compiler, connection) == [duplicate]

    # But the accounts can have the partition.
    accounts = _ACCOUNTS.replace("name: opened_at,", "name: ds, expr: opened_at, is_partition: true,")
    accounts = accounts.replace("dimension: opened_at", "dimension: ds")
    compiler = _compiler(visits, accounts, _SNAPSHOTS)
    connection.execute("UPDATE accounts SET opened_at = '2026-01-06'")
    assert _query(compiler, connection, ["visits"], ["account__customer__plan"]) == [("b", 2)]
    assert _run(compiler, connection) == []


def test_partition_from_another_column_of_the_same_table() -> None:
    """The customer of each row is in the table, but the day of the visit isn't the day of a snapshot."""
    compiler = _compiler(_VISITS, _SNAPSHOTS.replace("alias: snapshots", "alias: visits"))
    create_visits = """
        CREATE TABLE visits(visit_id INT, customer_id INT, ds DATE, snapshot_day DATE, plan TEXT);
        INSERT INTO visits VALUES (1, 1, '2026-01-05', '2026-01-05', 'a')
    """
    connection = _database(create_visits)
    assert _query(compiler, connection, ["visits"], ["customer__plan"]) == [("a", 1)]
    assert _run(compiler, connection) == []
    (check,) = _find(data_checks(compiler), DataCheckKind.UNMATCHED_FOREIGN_KEY, "visits", "customer")
    assert check.description == (
        "Each `customer_id` in main.visits is the `customer_id` of a row in main.visits, and its `snapshot_day` is the `ds`."
    )
    connection = _database(create_visits, "UPDATE visits SET snapshot_day = '2026-01-06'")
    assert _query(compiler, connection, ["visits"], ["customer__plan"]) == [(None, 1)]
    assert _run(compiler, connection) == [
        _Found(
            DataCheckKind.UNMATCHED_FOREIGN_KEY, DataCheckLevel.REPORT, [CheckedColumn("visits", "customer")], [(1, 1)]
        )
    ]


def test_partitions_without_a_date() -> None:
    """The region is a partition of the orders, of the customers and of the tiers."""
    region = "dimensions:\n    - {name: region, type: categorical, is_partition: true}\n"
    add_regions = """
        ALTER TABLE orders ADD COLUMN region TEXT DEFAULT 'eu';
        ALTER TABLE customers ADD COLUMN region TEXT DEFAULT 'eu';
        ALTER TABLE tiers ADD COLUMN region TEXT DEFAULT 'eu'
    """
    orders, tiers = (document.replace("dimensions:\n", region) for document in (_ORDERS, _TIERS))
    customers = _CUSTOMERS.replace(
        "dimensions: [", "dimensions: [{name: region, type: categorical, is_partition: true}, "
    )

    # The same customer can be in several regions, with a tier in each.
    connection = _database(
        add_regions,
        "INSERT INTO customers VALUES (12, 1, 'US', '2026-01-03', 5, 'us')",
        "INSERT INTO tiers VALUES (1, 'bronze', '2026-01-01', NULL, 'us')",
    )
    with_customers, with_tiers = _compiler(orders, customers), _compiler(orders, tiers)
    assert _query(with_customers, connection, ["revenue"], ["customer__country"]) == [("DE", 30), ("US", 150)]
    assert sum(row[1] for row in _query(with_tiers, connection, ["revenue"], ["customer__tier"])) == 180
    assert _run(with_customers, connection) == []
    assert _run(with_tiers, connection) == []

    # Order 3 is in a region that its customer isn't in.
    connection = _database(
        add_regions,
        "UPDATE orders SET region = 'us' WHERE order_id = 3",
        "INSERT INTO tiers VALUES (1, 'bronze', '2026-01-15', NULL, 'eu')",
        # These are never joined.
        "INSERT INTO tiers VALUES (1, 'bronze', '2026-01-15', NULL, NULL), (1, 'gold', '2026-01-15', NULL, NULL)",
    )
    unmatched = DataCheckKind.UNMATCHED_FOREIGN_KEY, DataCheckLevel.REPORT, [CheckedColumn("orders", "customer")]
    assert _query(with_customers, connection, ["revenue"], ["customer__country"]) == [("US", 150), (None, 30)]
    assert _run(with_customers, connection) == [_Found(*unmatched, [(2, 1)])]
    assert _run(with_tiers, connection) == [
        _Found(
            DataCheckKind.OVERLAPPING_VALIDITY,
            DataCheckLevel.FAIL,
            [CheckedColumn("tiers", "customer")],
            [(1, "eu", date(2026, 1, 10), None, date(2026, 1, 15))],
        ),
        _Found(*unmatched, [(2, 1)]),
    ]


def test_rows_without_a_partition() -> None:
    """No visit is joined to them, so they can have the same customer."""
    compiler = _compiler(_VISITS, _SNAPSHOTS)
    good_rows = "INSERT INTO snapshots VALUES (2, '2026-01-06', 'b')"
    connection = _database(_CREATE_SNAPSHOTS, good_rows, "INSERT INTO snapshots VALUES (1, NULL, 'c'), (1, NULL, 'd')")
    assert _query(compiler, connection, ["visits"], ["customer__plan"]) == [("a", 1), ("b", 2)]
    assert _run(compiler, connection) == []


@pytest.mark.parametrize("name", ("row_count", "key_value", "joined_value", "partition_value_1", "compared_value_2"))
def test_names_that_the_checks_use(name: str) -> None:
    """A key or a partition in the manifest can have the same name as a column of a check."""
    connection = _database(_CREATE_SNAPSHOTS, "INSERT INTO snapshots VALUES (1, '2026-01-05', 'c')")
    compiler = _compiler(*(document.replace("name: customer,", f"name: {name},") for document in (_VISITS, _SNAPSHOTS)))
    assert [(found.kind, found.rows) for found in _run(compiler, connection)] == [
        (DataCheckKind.DUPLICATE_KEY, [(1, datetime(2026, 1, 5), 2)]),
        (DataCheckKind.UNMATCHED_FOREIGN_KEY, [(2, 1)]),
    ]

    partition = f"{{name: {name}, type: categorical, expr: region, is_partition: true}}"
    orders = _ORDERS.replace("dimensions:\n", f"dimensions:\n    - {partition}\n")
    customers = _CUSTOMERS.replace("dimensions: [", f"dimensions: [{partition}, ")
    connection = _database(
        "ALTER TABLE orders ADD COLUMN region TEXT DEFAULT 'eu'",
        "ALTER TABLE customers ADD COLUMN region TEXT DEFAULT 'eu'",
        "INSERT INTO customers VALUES (12, 1, 'US', '2026-01-03', 5, 'eu'), (13, 4, 'FR', '2026-01-03', 5, 'eu')",
        "UPDATE orders SET customer_id = 5 WHERE order_id = 3",
    )
    assert [(found.kind, found.rows) for found in _run(_compiler(orders, customers), connection)] == [
        (DataCheckKind.DUPLICATE_KEY, [(1, "eu", 2)]),
        (DataCheckKind.UNMATCHED_FOREIGN_KEY, [(5, 1)]),
    ]


def test_models_with_other_names_for_a_partition() -> None:
    """The check is the same, so it runs once."""
    same_table = (
        _SNAPSHOTS.replace("name: snapshots", "name: daily_snapshots")
        .replace("name: ds,", "name: snapshot_date,")
        .replace("name: plan,", "name: daily_plan, expr: plan,")
    )
    checks = data_checks(_compiler(_ORDERS.replace("name: customer,", "name: buyer,"), _SNAPSHOTS, same_table))
    (check,) = _find(checks, DataCheckKind.DUPLICATE_KEY, "snapshots", "customer")
    assert CheckedColumn("daily_snapshots", "customer") in check.checked_columns


def test_levels_of_other_keys() -> None:
    """A unique key has to be unique, and a natural key can be NULL."""
    customers = _CUSTOMERS.replace(
        "[{name: customer, type: primary, expr: customer_id}]",
        "[{name: customer_row, type: primary, expr: id}, {name: customer, type: unique, expr: customer_id}]",
    )
    connection = _database(
        "INSERT INTO customers VALUES (12, 1, 'US', '2026-01-03', 5)",
        "INSERT INTO tiers VALUES (NULL, 'gold', '2026-01-01', NULL), (NULL, 'silver', '2026-01-01', NULL)",
    )
    customer = CheckedColumn("customers", "customer")
    assert _run(_compiler(_ORDERS, customers), connection) == [
        _Found(DataCheckKind.DUPLICATE_KEY, DataCheckLevel.FAIL, [customer], [(1, 2)])
    ]
    assert _run(_compiler(_ORDERS, _TIERS), connection) == [
        _Found(DataCheckKind.NULL_KEY, DataCheckLevel.REPORT, [CheckedColumn("tiers", "customer")], [(None, 2)])
    ]


def test_roles_and_self_join() -> None:
    """Each role is a key of its own, also if it leads to the same table."""
    employees = """
semantic_model:
  name: employees
  node_relation: {schema_name: main, alias: employees}
  entities:
    - {name: employee, type: primary, expr: id}
    - {name: employee, role: manager, type: foreign, expr: manager_id}
  dimensions: [{name: full_name, type: categorical}]
"""
    sales = """
semantic_model:
  name: sales
  node_relation: {schema_name: main, alias: sales}
  entities:
    - {name: sale, type: primary, expr: id}
    - {name: employee, role: seller, type: foreign, expr: seller_id}
    - {name: employee, role: approver, type: foreign, expr: approver_id}
  dimensions: [{name: channel, type: categorical}]
"""
    connection = _database(
        """
        CREATE TABLE employees(id INT, manager_id INT, full_name TEXT);
        INSERT INTO employees VALUES (1, NULL, 'Ada'), (2, 1, 'Ben'), (3, 8, 'Cy');
        CREATE TABLE sales(id INT, seller_id INT, approver_id INT, channel TEXT);
        INSERT INTO sales VALUES (1, 2, 1, 'web'), (2, 3, 9, 'web')
        """
    )
    unmatched, report = DataCheckKind.UNMATCHED_FOREIGN_KEY, DataCheckLevel.REPORT
    assert _run(_compiler(_ORDERS, employees, sales), connection) == [
        _Found(unmatched, report, [("employees", "manager")], [(8, 1)]),
        _Found(unmatched, report, [("sales", "approver")], [(9, 1)]),
    ]


def test_models_with_the_same_table() -> None:
    """A check for a key that two models share runs once, and a key always matches itself."""
    refunds = """
semantic_model:
  name: refunds
  node_relation: {schema_name: main, alias: orders}
  primary_entity: refund_row
  entities:
    - {name: refund, type: unique, expr: order_id}
    - {name: order, type: foreign, expr: order_id}
  dimensions: [{name: refund_status, type: categorical, expr: status}]
"""
    checks = data_checks(_compiler(_ORDERS, refunds))
    (check,) = _find(checks, DataCheckKind.DUPLICATE_KEY, "orders", "order")
    assert check.checked_columns == (CheckedColumn("orders", "order"), CheckedColumn("refunds", "refund"))
    assert _find(checks, DataCheckKind.UNMATCHED_FOREIGN_KEY, "refunds", "order") == []
    # NULL is fine for a unique key, but not for the primary key of the other model.
    (null_check,) = _find(checks, DataCheckKind.NULL_KEY, "refunds", "refund")
    assert null_check.level is DataCheckLevel.FAIL


def test_key_with_expression() -> None:
    """The SQL for a key stays as it's written, also if its operators bind less tightly than `IS NULL`."""
    expression = "customer_id = 1 OR customer_id = 7"
    customers = _CUSTOMERS.replace("expr: customer_id", f'expr: "{expression}"')
    orders = _ORDERS.replace("expr: customer_id", f'expr: "{expression}"')
    compiler = _compiler(orders, customers)
    connection = _database(
        "INSERT INTO customers VALUES (12, 7, 'FR', '2026-01-03', 5), (13, NULL, 'XX', '2026-01-03', 5)",
        "DELETE FROM customers WHERE customer_id = 2",
    )
    assert all(
        expression in check.sql
        for check in _find(data_checks(compiler), DataCheckKind.NULL_KEY, "customers", "customer")
    )
    assert _run(compiler, connection) == [
        _Found(DataCheckKind.DUPLICATE_KEY, DataCheckLevel.FAIL, [("customers", "customer")], [(True, 2)]),
        _Found(DataCheckKind.NULL_KEY, DataCheckLevel.FAIL, [("customers", "customer")], [(None, 1)]),
        _Found(DataCheckKind.UNMATCHED_FOREIGN_KEY, DataCheckLevel.REPORT, [("orders", "customer")], [(False, 1)]),
    ]


def test_primary_entity_without_a_column() -> None:
    """`tier_row` is only a name, so there's nothing to check."""
    assert not any(
        column.name == "tier_row"
        for check in data_checks(_compiler(_ORDERS, _TIERS))
        for column in check.checked_columns
    )


def test_invalid_manifest() -> None:  # noqa: D103
    with pytest.raises(EhatQueryError) as exception_info:
        data_checks(EhatCompiler.from_manifest_json("{", "duckdb"))
    assert exception_info.value.code == "INVALID_MANIFEST"


def test_sql_for_each_engine(request: FixtureRequest, ehat_test_configuration: EhatTestConfiguration) -> None:
    """Show the SQL of one check of each kind. It's the same each time."""
    sent_shipments = _SHIPMENTS.replace("MEASURES", _SENT_SHIPMENTS)
    sections = []
    for sql_engine in SqlEngine:
        compiler = _compiler(_ORDERS, _CUSTOMERS, _TIERS, sent_shipments, sql_engine=sql_engine)
        checks = data_checks(compiler)
        assert data_checks(compiler) == checks
        for check in checks:
            sqlglot.parse_one(check.sql, read=sql_engine.value.lower())
        kind_to_check = {check.kind: check for check in checks}
        assert set(kind_to_check) == set(DataCheckKind)
        for kind, check in kind_to_check.items():
            sections.append(
                f"{sql_engine.value}: {kind.value}, {check.level.value}\n{check.description}\n\n{check.sql}"
            )
    assert_str_snapshot_equal(request, ehat_test_configuration, "\n\n\n".join(sections))


def test_readme_example() -> None:
    """Run the Python code in the README, which prints the customer that is in the table twice."""
    readme = (TESTS_EHAT_DIRECTORY_ANCHOR.directory.parent / "README.md").read_text()
    (section,) = re.findall(r"## Check the keys\n(.*?)\n## ", readme, flags=re.DOTALL)
    (code,) = re.findall(r"```python\n(.*?)```", section, flags=re.DOTALL)
    printed: list[str] = []
    names = {
        "compiler": _compiler(_ORDERS, _CUSTOMERS),
        "connection": _database("INSERT INTO customers VALUES (12, 1, 'US', '2026-01-03', 5)"),
        "print": lambda *items: printed.append(" ".join(str(item) for item in items)),
    }
    exec(code, names)
    assert printed == ["fail No two rows of main.customers have the same `customer_id`. [(1, 2)]"]
    assert "\n".join(printed) in section
