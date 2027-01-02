"""All-time totals by group, which are added up with window functions before the days are joined."""

from __future__ import annotations

import datetime
import logging
from collections.abc import Iterator, Sequence
from typing import Optional

import pytest
from ehat_semantics.sql.sql_table import SqlTable
from ehat_semantics.test_helpers.config_helpers import EhatTestConfiguration

from ehat.data_table.ehat_table import EhatDataTable
from ehat.dataflow.optimizer.dataflow_optimizer_factory import DataflowPlanOptimization
from ehat.engine.ehat_engine import EhatEngine, EhatQueryRequest
from ehat.protocols.sql_client import SqlEngine
from ehat.sql.optimizer.optimization_levels import SqlOptimizationLevel
from ehat_semantic_interfaces.parsing.dir_to_model import parse_yaml_files_to_validation_ready_semantic_manifest
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from tests_ehat.fixtures.manifest_fixtures import EhatEngineTestFixture
from tests_ehat.fixtures.sql_clients.ddl_sql_client import SqlClientWithDDLMethods

logger = logging.getLogger(__name__)

_ORDERS_TABLE = "eh_test_all_time_orders"
_SEGMENTS_TABLE = "eh_test_all_time_segments"

# The shop 'north' has two orders on a day, and days without orders in between. Some orders have no shop, amount or time.
_ORDER_ROWS = (
    (1, "north", "big", 10, datetime.datetime(2020, 1, 2, 8)),
    (2, "north", "small", 5, datetime.datetime(2020, 1, 2, 9)),
    (3, "north", "big", 1, datetime.datetime(2020, 1, 5, 10)),
    (4, "north", "small", None, datetime.datetime(2020, 1, 6, 10)),
    (5, "south", "big", None, datetime.datetime(2020, 1, 3, 10)),
    (6, "south", "big", 7, datetime.datetime(2020, 1, 4, 10)),
    (7, None, "small", 3, datetime.datetime(2020, 1, 3, 10)),
    (8, None, "big", 4, datetime.datetime(2020, 1, 6, 10)),
    (9, "north", "big", 1000, None),
    (10, None, "small", 2000, None),
    (11, "south", "big", None, datetime.datetime(2020, 2, 5, 10)),
)
# The customer 'big' moves to the segment 'later' on a day without orders from 'big'.
_SEGMENT_ROWS = (
    ("big", "early", datetime.datetime(2019, 1, 1), datetime.datetime(2020, 1, 7)),
    ("big", "later", datetime.datetime(2020, 1, 7), None),
    ("small", "early", datetime.datetime(2019, 1, 1), None),
)

_MANIFEST_YAML = """
project_configuration:
  time_spines:
    - node_relation: {schema_name: $schema, alias: mf_time_spine}
      primary_column: {name: ds, time_granularity: day}
---
semantic_model:
  name: orders
  node_relation: {schema_name: $schema, alias: $orders}
  defaults: {agg_time_dimension: ordered_at}
  entities:
    - {name: order, type: primary, expr: order_id}
    - {name: customer, type: foreign, expr: customer_id}
  dimensions:
    - {name: ordered_at, type: time, type_params: {time_granularity: day}}
    - {name: ordered_week, type: time, expr: ordered_at, type_params: {time_granularity: week}}
    - {name: shop, type: categorical}
---
semantic_model:
  name: segments
  node_relation: {schema_name: $schema, alias: $segments}
  primary_entity: segment_row
  entities:
    - {name: customer, type: natural, expr: customer_id}
  dimensions:
    - {name: segment, type: categorical}
    - {name: valid_from, type: time, type_params: {time_granularity: day, validity_params: {is_start: true}}}
    - {name: valid_to, type: time, type_params: {time_granularity: day, validity_params: {is_end: true}}}
---
metric:
  name: revenue
  type: simple
  type_params: {expr: amount, metric_aggregation_params: {semantic_model: orders, agg: sum}}
---
metric:
  name: largest_order
  type: simple
  type_params: {expr: amount, metric_aggregation_params: {semantic_model: orders, agg: max}}
---
metric:
  name: smallest_order
  type: simple
  type_params: {expr: amount, metric_aggregation_params: {semantic_model: orders, agg: min}}
---
metric:
  name: orders_placed
  type: simple
  type_params: {expr: order_id, metric_aggregation_params: {semantic_model: orders, agg: count}}
---
metric:
  name: revenue_by_week
  type: simple
  type_params:
    expr: amount
    metric_aggregation_params: {semantic_model: orders, agg: sum, agg_time_dimension: ordered_week}
---
metric:
  name: revenue_by_week_so_far
  type: cumulative
  type_params: {cumulative_type_params: {metric: {name: revenue_by_week}}}
---
metric: {name: revenue_so_far, type: cumulative, type_params: {cumulative_type_params: {metric: {name: revenue}}}}
---
metric:
  name: largest_order_so_far
  type: cumulative
  type_params: {cumulative_type_params: {metric: {name: largest_order}}}
---
metric:
  name: smallest_order_so_far
  type: cumulative
  type_params: {cumulative_type_params: {metric: {name: smallest_order}}}
---
metric: {name: orders_so_far, type: cumulative, type_params: {cumulative_type_params: {metric: {name: orders_placed}}}}
---
metric:
  name: revenue_month_to_date
  type: cumulative
  type_params: {cumulative_type_params: {metric: {name: revenue}, grain_to_date: month}}
---
metric:
  name: revenue_month_to_date_on_last_day
  type: cumulative
  type_params: {cumulative_type_params: {metric: {name: revenue}, grain_to_date: month, period_agg: last}}
"""

_BOUNDS = ("2020-01-01", "2020-01-08")
_SHOP = "order__shop"
_SEGMENT = "customer__segment"


@pytest.fixture(scope="module")
def engine(
    ddl_sql_client: SqlClientWithDDLMethods,
    create_source_tables: None,
    ehat_test_configuration: EhatTestConfiguration,
) -> Iterator[EhatEngine]:
    """An engine for the manifest above, with its own tables."""
    schema = ehat_test_configuration.ehat_source_schema
    tables = {
        SqlTable(schema, _ORDERS_TABLE): EhatDataTable.create_from_rows(
            ("order_id", "shop", "customer_id", "amount", "ordered_at"), _ORDER_ROWS
        ),
        SqlTable(schema, _SEGMENTS_TABLE): EhatDataTable.create_from_rows(
            ("customer_id", "segment", "valid_from", "valid_to"), _SEGMENT_ROWS
        ),
    }
    for table, data in tables.items():
        ddl_sql_client.execute(f"DROP TABLE IF EXISTS {table.sql}")
        ddl_sql_client.create_table_from_data_table(table, data)
    # Some engines order NULL first. DuckDB doesn't by default, but it can.
    is_duckdb = ddl_sql_client.sql_engine_type is SqlEngine.DUCKDB
    if is_duckdb:
        ddl_sql_client.execute("SET default_null_order = 'nulls_first'")

    contents = (
        _MANIFEST_YAML.replace("$schema", schema)
        .replace("$orders", _ORDERS_TABLE)
        .replace("$segments", _SEGMENTS_TABLE)
    )
    manifest = parse_yaml_files_to_validation_ready_semantic_manifest(
        [YamlConfigFile(filepath="orders.yaml", contents=contents)]
    ).semantic_manifest
    yield EhatEngineTestFixture.from_parameters(ddl_sql_client, manifest).ehat_engine

    if is_duckdb:
        ddl_sql_client.execute("RESET default_null_order")
    for table in tables:
        ddl_sql_client.execute(f"DROP TABLE {table.sql}")


def _query(
    engine: EhatEngine,
    metric_names: Sequence[str],
    group_by_names: Sequence[str],
    where_constraints: Sequence[str] = (),
    bounds: Optional[tuple[str, str]] = _BOUNDS,
    is_optimized: bool = True,
) -> tuple[list[tuple[object, ...]], str]:
    """Return the sorted rows and the SQL."""
    request = EhatQueryRequest.create(
        metric_names=metric_names,
        group_by_names=group_by_names,
        where_constraints=where_constraints,
        time_constraint_start=datetime.datetime.fromisoformat(bounds[0]) if bounds else None,
        time_constraint_end=datetime.datetime.fromisoformat(bounds[1]) if bounds else None,
        sql_optimization_level=SqlOptimizationLevel.O5 if is_optimized else SqlOptimizationLevel.O0,
        dataflow_plan_optimizations=DataflowPlanOptimization.all_optimizations() if is_optimized else frozenset(),
    )
    table = engine.query(request).result_df
    if table is None or not table.rows:
        pytest.fail("No rows")
    return sorted((tuple(row) for row in table.rows), key=str), engine.explain(request).sql_statement.sql


def test_total_by_shop(engine: EhatEngine) -> None:
    """A total stays the same on days without orders, and doesn't include the orders without a time."""
    rows, sql = _query(engine, ("revenue_so_far",), ("metric_time__day", _SHOP))
    # Some databases return 15.0 and others 15.
    totals_by_day = [f"{str(day)[8:10]} {shop} {str(total).removesuffix('.0')}" for day, shop, total in rows]
    expected = [
        "02 north 15",
        *("03 None 3", "03 north 15", "03 south None"),
        *("04 None 3", "04 north 15", "04 south 7"),
        *("05 None 3", "05 north 16", "05 south 7"),
        *("06 None 7", "06 north 16", "06 south 7"),
        *("07 None 7", "07 north 16", "07 south 7"),
        *("08 None 7", "08 north 16", "08 south 7"),
    ]
    if sorted(totals_by_day) != expected:
        pytest.fail(f"Expected {expected}, got {totals_by_day} from:\n{sql}")


@pytest.mark.parametrize("is_optimized", (True, False))
def test_first_and_last_value_of_a_period(engine: EhatEngine, is_optimized: bool) -> None:
    """If the first or last day has an empty value, the period has it too, and not the value of another day.

    The first order of the shop 'south' has no amount, and neither has its only order in February.
    """
    rows, sql = _query(
        engine,
        ("revenue_so_far", "revenue_month_to_date", "revenue_month_to_date_on_last_day"),
        ("metric_time__quarter", _SHOP),
        bounds=("2020-01-01", "2020-02-29"),
        is_optimized=is_optimized,
    )
    # Some databases return 15.0 and others 15.
    values = [" ".join(str(value).removesuffix(".0") for value in row[1:]) for row in rows]
    if sorted(values) != ["None 3 3 7", "north 15 15 16", "south None None None"]:
        pytest.fail(f"Expected no values for 'south', got {values} from:\n{sql}")


@pytest.mark.parametrize(
    "metric_names, group_by_names, where_constraints, bounds, has_running_totals",
    [
        pytest.param(
            ("revenue_so_far", "largest_order_so_far", "smallest_order_so_far", "orders_so_far"),
            ("metric_time__day", _SHOP),
            (),
            _BOUNDS,
            True,
            id="all_functions",
        ),
        pytest.param(("revenue_so_far",), ("metric_time__month", _SHOP), (), None, True, id="month"),
        pytest.param(("revenue_by_week_so_far",), ("metric_time__week", _SHOP), (), None, True, id="week"),
        # The customer is part of the group until the days are joined.
        pytest.param(("revenue_so_far",), ("metric_time__day", _SEGMENT), (), _BOUNDS, True, id="segment_on_that_day"),
        pytest.param(
            ("revenue_so_far",),
            ("metric_time__day",),
            ("{{ Dimension('order__shop') }} = 'north' OR {{ TimeDimension('metric_time', 'day') }} >= '2020-01-06'",),
            _BOUNDS,
            True,
            id="filter_on_shop_or_day",
        ),
        # These have at most one row per day, don't include every earlier row, or can have two rows per week.
        pytest.param(("revenue_so_far",), ("metric_time__day",), (), _BOUNDS, False, id="no_group"),
        pytest.param(("revenue_month_to_date",), ("metric_time__day", _SHOP), (), _BOUNDS, False, id="month_to_date"),
        pytest.param(
            ("revenue_by_week_so_far",),
            ("metric_time__week", "metric_time__month", _SHOP),
            (),
            None,
            False,
            id="week_and_month",
        ),
    ],
)
def test_same_rows_as_without_optimization(
    engine: EhatEngine,
    ddl_sql_client: SqlClientWithDDLMethods,
    metric_names: Sequence[str],
    group_by_names: Sequence[str],
    where_constraints: Sequence[str],
    bounds: Optional[tuple[str, str]],
    has_running_totals: bool,
) -> None:
    """The rows are the same as with a join of each day to all earlier orders."""
    expected, _ = _query(engine, metric_names, group_by_names, where_constraints, bounds, is_optimized=False)
    rows, sql = _query(engine, metric_names, group_by_names, where_constraints, bounds)
    if rows != expected:
        pytest.fail(f"Expected {expected}, got {rows} from:\n{sql}")
    # The totals are partitioned by the group, which BigQuery can't do for every type.
    has_running_totals = has_running_totals and ddl_sql_client.sql_engine_type.features.can_partition_by_any_type
    if ("AND CURRENT ROW" in sql) is not has_running_totals:
        pytest.fail(f"Expected {has_running_totals=} in:\n{sql}")
