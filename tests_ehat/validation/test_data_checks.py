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
    compiler = _compiler(_ORDERS.replace("expr: customer_id}", "expr: customer_id, related_name: orders}"), customers)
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
    assert _run(compiler, connection) == [
        _Found(DataCheckKind.UNMATCHED_FOREIGN_KEY, DataCheckLevel.REPORT, [("orders", "customer")], [(2, 1)])
    ]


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
    sections = []
    for sql_engine in SqlEngine:
        compiler = _compiler(_ORDERS, _CUSTOMERS, _TIERS, sql_engine=sql_engine)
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
