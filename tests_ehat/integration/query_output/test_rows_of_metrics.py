"""Tests metrics that only use some rows of their table: a measure with a `where`, and `min_by` and `max_by`.

The orders, in `_TABLES`. Orders 1 and 2 have the same times. Customers 1 and 2 are from `eu` and `us`, and the region of
customer 3 isn't known. Order 4 has no price.

    order  customer  status   price  ordered_at  packed_at  tags
    1      1         shipped  10     01-05       01-05 12h  a, a
    2      1         open     20     01-05       01-05 12h  b
    3      2         shipped  40     01-20
    4      2         shipped         01-31       01-31 09h
    5      3         open     5      02-10       02-10 08h  a
    6                open     160    02-12       02-11 08h  b
    7      3                  320    03-01
"""

from __future__ import annotations

import datetime
import logging
import re
from collections.abc import Iterator, Mapping, Sequence
from typing import Optional

import pytest
from ehat_semantics.sql.sql_table import SqlTable
from ehat_semantics.test_helpers.config_helpers import EhatTestConfiguration

from ehat import EhatCompiler
from ehat.data_table.column_types import InputCellValue
from ehat.data_table.ehat_table import EhatDataTable
from ehat.dataflow.optimizer.dataflow_optimizer_factory import DataflowPlanOptimization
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
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.parsing.dir_to_model import parse_yaml_files_to_validation_ready_semantic_manifest
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from ehat_semantic_interfaces.validations.semantic_manifest_validator import SemanticManifestValidator
from tests_ehat.fixtures.manifest_fixtures import EhatEngineTestFixture
from tests_ehat.fixtures.sql_clients.ddl_sql_client import SqlClientWithDDLMethods
from tests_ehat.integration.query_output.test_aggregated_dimensions import fail_if_an_optimizer_fails  # noqa: F401
from tests_ehat.integration.query_output.test_aggregations import _as_text

logger = logging.getLogger(__name__)


def _time(month: int, day: int, hour: int = 0) -> datetime.datetime:
    return datetime.datetime(2020, month, day, hour)


_JAN, _FEB, _MAR, _APR = (_time(month, 1) for month in (1, 2, 3, 4))

# The column names and the rows of each table.
_TABLES: Mapping[str, tuple[Sequence[str], Sequence[tuple[InputCellValue, ...]]]] = {
    "customers": (("customer_id", "region"), ((1, "eu"), (2, "us"), (3, None))),
    "orders": (
        ("order_id", "customer_id", "status", "price", "ordered_at", "packed_at"),
        (
            # Not in the order of the keys.
            (2, 1, "open", 20, _time(1, 5), _time(1, 5, 12)),
            (1, 1, "shipped", 10, _time(1, 5), _time(1, 5, 12)),
            (4, 2, "shipped", None, _time(1, 31), _time(1, 31, 9)),
            (3, 2, "shipped", 40, _time(1, 20), None),
            (5, 3, "open", 5, _time(2, 10), _time(2, 10, 8)),
            (7, 3, None, 320, _time(3, 1), None),
            (6, None, "open", 160, _time(2, 12), _time(2, 11, 8)),
        ),
    ),
    "tags": (
        ("tag_id", "order_id", "tag_name", "tagged_at"),
        tuple(
            (tag_id, order_id, tag_name, _time(4, tag_id))
            for tag_id, order_id, tag_name in ((1, 1, "a"), (2, 1, "a"), (3, 2, "b"), (4, 5, "a"), (5, 6, "b"))
        ),
    ),
    # Customer 1 comes back before the first order.
    "visits": (
        ("visit_id", "customer_id", "source", "visited_at"),
        ((1, 1, "ad", _time(1, 1)), (2, 1, "web", _time(1, 3)), (3, 2, "web", _time(1, 18)), (4, 3, "ad", _time(2, 9))),
    ),
    "days": (("ds",), tuple((_JAN + datetime.timedelta(days=days),) for days in range(121))),
}

_YAML = """
project_configuration:
  time_spines:
    - node_relation: {alias: eh_test_rows_days, schema_name: $schema}
      primary_column: {name: ds, time_granularity: day}
---
semantic_model:
  name: customers
  node_relation: {schema_name: $schema, alias: eh_test_rows_customers}
  entities: [{name: customer, type: primary, expr: customer_id}]
  dimensions: [{name: region, type: categorical}]
---
semantic_model:
  name: tags
  node_relation: {schema_name: $schema, alias: eh_test_rows_tags}
  entities:
    - {name: tag, type: primary, expr: tag_id}
    - {name: order, type: foreign, expr: order_id, related_name: tags}
  measures:
    - {name: b_tags, agg: any, expr: tag_name = 'b'}
    - {name: a_tags, agg: count, where: tag_name = 'a', agg_time_dimension: tagged_at, create_metric: true}
    - name: last_tag
      agg: max_by
      expr: tag_id
      agg_params: {order_by: tagged_at}
      agg_time_dimension: tagged_at
      create_metric: true
  dimensions:
    - {name: tag_name, type: categorical}
    - {name: tagged_at, type: time, type_params: {time_granularity: day}}
    - {name: has_b, type: categorical, measure: b_tags, entity: order}
---
semantic_model:
  name: visits
  node_relation: {schema_name: $schema, alias: eh_test_rows_visits}
  defaults: {agg_time_dimension: visited_at}
  entities:
    - {name: visit, type: primary, expr: visit_id}
    - {name: customer, type: foreign, expr: customer_id}
  measures:
    - {name: visits, agg: count, create_metric: true}
    - {name: ad_visits, agg: count, where: source = 'ad', create_metric: true}
  dimensions:
    - {name: visited_at, type: time, type_params: {time_granularity: day}}
---
semantic_model:
  name: orders
  node_relation: {schema_name: $schema, alias: eh_test_rows_orders}
  defaults: {agg_time_dimension: ordered_at}
  entities:
    - {name: order, type: primary, expr: order_id}
    - {name: customer, type: foreign, expr: customer_id}
  measures:
    - {name: orders, agg: count, create_metric: true}
    - {name: revenue, agg: sum, expr: price, create_metric: true}
    - {name: shipped_orders, agg: count, where: status = 'shipped', create_metric: true}
    # The condition needs parentheses next to a filter.
    - {name: open_or_expensive_orders, agg: count, where: status = 'open' OR price > 200, create_metric: true}
    - {name: open_revenue, agg: sum, expr: price, where: status = 'open', create_metric: true}
    - {name: last_price, agg: max_by, expr: price, agg_params: {order_by: ordered_at}, create_metric: true}
    - {name: first_price, agg: min_by, expr: price, agg_params: {order_by: ordered_at}, create_metric: true}
    - {name: last_packed_price, agg: max_by, expr: price, agg_params: {order_by: packed_at}, create_metric: true}
    - {name: first_packed_price, agg: min_by, expr: price, agg_params: {order_by: packed_at}, create_metric: true}
    # The last one that isn't shipped.
    - name: last_other_price
      agg: max_by
      expr: price + 0
      agg_params: {order_by: CASE WHEN status <> 'shipped' OR price > 200 THEN price ELSE 0 END}
      create_metric: true
    - name: last_shipped_price
      agg: max_by
      expr: price
      where: status = 'shipped'
      agg_params: {order_by: ordered_at}
      create_metric: true
    - name: latest_open_revenue
      agg: sum
      expr: price
      where: status = 'open'
      non_additive_dimension: {name: ordered_at, window_choice: max}
      create_metric: true
  dimensions:
    - {name: ordered_at, type: time, type_params: {time_granularity: day}}
    - {name: status, type: categorical}
    # The same names as columns that metrics use, with another value.
    - {name: packed_at, type: categorical, expr: "'never'"}
    - {name: order_id, type: categorical, expr: "'none'"}
---
metric:
  name: last_open_price
  description: With its own aggregation
  type: simple
  type_params:
    expr: price
    metric_aggregation_params: {semantic_model: orders, agg: max_by, agg_params: {order_by: ordered_at}}
  filter: "{{ Dimension('order__status') }} = 'open'"
---
metric:
  name: daily_shipped_orders
  type: simple
  type_params: {measure: {name: shipped_orders, join_to_timespine: true, fill_nulls_with: 0}}
---
metric:
  name: daily_last_price
  type: simple
  type_params: {measure: {name: last_price, join_to_timespine: true}}
---
metric: {name: last_price_to_date, type: cumulative, type_params: {measure: last_price}}
---
metric: {name: first_price_to_date, type: cumulative, type_params: {measure: first_price}}
---
metric: {name: shipped_orders_to_date, type: cumulative, type_params: {measure: shipped_orders}}
---
metric:
  name: last_price_in_10_days
  type: cumulative
  type_params: {measure: last_price, cumulative_type_params: {window: 10 days}}
---
metric:
  name: last_price_month_to_date
  type: cumulative
  type_params: {measure: last_price, cumulative_type_params: {grain_to_date: month}}
---
metric:
  name: last_open_price_to_date
  type: cumulative
  type_params: {measure: {name: last_price, filter: "{{ Dimension('order__status') }} = 'open'"}}
---
metric:
  name: last_to_first
  type: ratio
  type_params: {numerator: {name: last_price}, denominator: {name: first_price}}
---
metric: {name: shipped_share, type: ratio, type_params: {numerator: {name: shipped_orders}, denominator: {name: orders}}}
---
metric:
  name: price_change
  type: derived
  type_params:
    expr: last_price - previous_price
    metrics: [{name: last_price}, {name: last_price, offset_window: 1 month, alias: previous_price}]
---
metric:
  name: previous_price
  type: derived
  type_params: {expr: previous, metrics: [{name: last_price, offset_window: 1 month, alias: previous}]}
---
metric:
  name: previous_shipped_orders
  type: derived
  type_params: {expr: previous, metrics: [{name: shipped_orders, offset_window: 1 month, alias: previous}]}
---
metric:
  name: price_at_start_of_month
  type: derived
  type_params: {expr: start_price, metrics: [{name: last_price_to_date, offset_to_grain: month, alias: start_price}]}
---
metric:
  name: orders_of_visits
  type: conversion
  type_params: {conversion_type_params: {base_measure: visits, conversion_measure: orders, $conversions}}
---
metric:
  name: shipped_orders_of_visits
  type: conversion
  type_params: {conversion_type_params: {base_measure: visits, conversion_measure: shipped_orders, $conversions}}
---
metric:
  name: orders_of_ad_visits
  type: conversion
  type_params: {conversion_type_params: {base_measure: ad_visits, conversion_measure: orders, $conversions}}
---
metric:
  name: ad_visit_shipping_rate
  type: conversion
  type_params: {conversion_type_params: {base_measure: ad_visits, conversion_measure: shipped_orders, $rate}}
""".replace(
    "$conversions", "$rate, calculation: conversions"
).replace(
    "$rate", "entity: customer, window: 7 days"
)


def _load_manifest(yaml: str, schema: str) -> PydanticSemanticManifest:
    return parse_yaml_files_to_validation_ready_semantic_manifest(
        [YamlConfigFile(filepath="shop.yaml", contents=yaml.replace("$schema", schema))]
    ).semantic_manifest


@pytest.fixture(scope="module")
def engine(
    ddl_sql_client: SqlClientWithDDLMethods, create_source_tables: None, ehat_test_configuration: EhatTestConfiguration
) -> Iterator[EhatEngine]:
    """An engine for the tables and the semantic models above."""
    schema = ehat_test_configuration.ehat_source_schema
    for name, (column_names, rows) in _TABLES.items():
        table = SqlTable(schema, f"eh_test_rows_{name}")
        ddl_sql_client.execute(f"DROP TABLE IF EXISTS {table.sql}")
        ddl_sql_client.create_table_from_data_table(table, EhatDataTable.create_from_rows(column_names, rows))
    is_duckdb = ddl_sql_client.sql_engine_type is SqlEngine.DUCKDB
    if is_duckdb:
        # Some engines order NULL first. DuckDB doesn't by default, but it can.
        ddl_sql_client.execute("SET default_null_order = 'nulls_first'")
        # `_check_rows` runs queries for PostgreSQL, and this is the only function in them that DuckDB doesn't have.
        ddl_sql_client.execute(
            "CREATE OR REPLACE MACRO make_interval(days := 0, months := 0) "
            "AS to_days(CAST(days AS INTEGER)) + to_months(CAST(months AS INTEGER))"
        )
    yield EhatEngineTestFixture.from_parameters(ddl_sql_client, _load_manifest(_YAML, schema)).ehat_engine
    if is_duckdb:
        ddl_sql_client.execute("RESET default_null_order")
        ddl_sql_client.execute("DROP MACRO make_interval")
    for name in _TABLES:
        ddl_sql_client.execute(f"DROP TABLE {schema}.eh_test_rows_{name}")


def _check_rows(
    engine: EhatEngine,
    sql_client: SqlClientWithDDLMethods,
    metric_names: Sequence[str],
    group_by_names: Sequence[str],
    where: Sequence[str],
    expected_rows: Sequence[Sequence[object]],
) -> None:
    """Check the result with and without optimizers. In DuckDB, also check the SQL for PostgreSQL."""
    for level, optimizations in (
        (SqlOptimizationLevel.O0, frozenset[DataflowPlanOptimization]()),
        (SqlOptimizationLevel.O5, frozenset((DataflowPlanOptimization.SOURCE_SCAN,))),
        (SqlOptimizationLevel.O5, DataflowPlanOptimization.all_optimizations()),
    ):
        result = engine.explain(
            EhatQueryRequest.create(
                metric_names=metric_names,
                group_by_names=group_by_names,
                where_constraints=where,
                sql_optimization_level=level,
                dataflow_plan_optimizations=optimizations,
            )
        )
        sql_statements = [result.sql_statement.sql]
        if sql_client.sql_engine_type is SqlEngine.DUCKDB:
            sql_plan = result.convert_to_sql_plan_result.sql_plan
            sql_statements.append(PostgresSQLSqlPlanRenderer().render_sql_plan(sql_plan).sql)
        for sql in sql_statements:
            rows = _as_text(sql_client.query(sql).rows)
            if rows != _as_text(expected_rows):
                pytest.fail(
                    f"With {level} and {optimizations}, expected {_as_text(expected_rows)}, got {rows} from\n{sql}"
                )


_ENGINE_TO_RENDERER: Mapping[SqlEngine, DefaultSqlPlanRenderer] = {
    SqlEngine.BIGQUERY: BigQuerySqlPlanRenderer(),
    SqlEngine.CLICKHOUSE: ClickHouseSqlPlanRenderer(),
    SqlEngine.DATABRICKS: DatabricksSqlPlanRenderer(),
    SqlEngine.DUCKDB: DuckDbSqlPlanRenderer(),
    SqlEngine.POSTGRES: PostgresSQLSqlPlanRenderer(),
    SqlEngine.REDSHIFT: RedshiftSqlPlanRenderer(),
    SqlEngine.SNOWFLAKE: SnowflakeSqlPlanRenderer(),
}

_MONTH = "metric_time__month"
_DAY = "metric_time__day"
_REGION = "customer__region"
_TAG = "EACH(order__tags.tag_name)"
_IS_OPEN = "{{ Dimension('order__status') }} = 'open'"


def _on_days(*days: datetime.datetime) -> str:
    dates = ", ".join(f"'{day.date()}'" for day in days)
    return f"{{{{ TimeDimension('metric_time', 'day') }}}} IN ({dates})"


def _in_months(first: datetime.datetime, last: datetime.datetime) -> str:
    return f"{{{{ TimeDimension('metric_time', 'month') }}}} BETWEEN '{first.date()}' AND '{last.date()}'"


def test_manifest_is_valid(engine: EhatEngine) -> None:  # noqa: D103
    result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(
        _load_manifest(_YAML, "shop")
    )
    assert result.errors == ()


@pytest.mark.parametrize(
    "metric_names, group_by_names, where, expected_rows",
    (
        # `where`. Months and regions without a shipped order only have a row if another metric has one.
        (("shipped_orders",), (), (), ((3,),)),
        (("shipped_orders",), (_MONTH,), (), ((_JAN, 3),)),
        (("shipped_orders", "revenue"), (_MONTH,), (), ((_JAN, 3, 70), (_FEB, None, 165), (_MAR, None, 320))),
        (("shipped_orders",), (_REGION,), (), (("eu", 1), ("us", 2))),
        (("shipped_orders", "orders"), (_REGION,), (), (("eu", 1, 2), ("us", 2, 2), (None, None, 3))),
        (("shipped_orders", "orders"), ("order__status",), (), (("shipped", 3, 3), ("open", None, 3), (None, None, 1))),
        (
            ("daily_shipped_orders", "revenue"),
            (_MONTH,),
            (),
            ((_JAN, 3, 70), (_FEB, 0, 165), (_MAR, 0, 320), (_APR, 0, None)),
        ),
        (("open_or_expensive_orders",), (), (), ((4,),)),
        (("open_or_expensive_orders",), (), (_in_months(_JAN, _FEB),), ((3,),)),
        (
            ("open_or_expensive_orders", "shipped_orders"),
            (_REGION,),
            (f"NOT {_IS_OPEN}",),
            (("eu", None, 1), ("us", None, 2)),
        ),
        # With a filter of the query, which can have no rows in common with the `where`.
        (("shipped_orders", "open_revenue"), (), (_IS_OPEN,), ((None, 185),)),
        (("shipped_orders",), (_MONTH,), (_IS_OPEN,), ()),
        (("shipped_orders",), (_TAG,), (), (("a", 1), (None, 2))),
        (("shipped_orders", "orders"), ("order__has_b",), (), ((True, None, 2), (False, 3, 5))),
        (("latest_open_revenue",), (), (), ((160,),)),
        (("latest_open_revenue", "open_revenue"), (_REGION,), (), (("eu", None, 20), (None, 160, 165))),
        # `min_by` and `max_by`. Orders 1 and 2 have the same times, so the key decides. The last order of January has no price.
        (("last_price", "first_price"), (), (), ((320, 10),)),
        (("last_price", "first_price"), (_MONTH,), (), ((_JAN, None, 10), (_FEB, 160, 5), (_MAR, 320, 320))),
        (("last_price", "first_price"), (_REGION,), (), (("eu", 20, 10), ("us", None, 40), (None, 320, 5))),
        (
            ("last_price", "first_price"),
            (_MONTH, _REGION),
            (),
            ((_JAN, "eu", 20, 10), (_JAN, "us", None, 40), (_FEB, None, 160, 5), (_MAR, None, 320, 320)),
        ),
        # An order without a time is only used if there's no other one.
        (("last_packed_price", "first_packed_price"), (), (), ((160, 10),)),
        (
            ("last_packed_price", "first_packed_price"),
            ("order__status",),
            (),
            (("shipped", None, 10), ("open", 160, 20), (None, 320, 320)),
        ),
        # The dimensions have the names of columns for the metrics, but other values.
        (
            ("last_packed_price", "first_packed_price"),
            ("order__packed_at", "order__status"),
            (),
            (("never", "shipped", None, 10), ("never", "open", 160, 20), ("never", None, 320, 320)),
        ),
        (("last_price", "first_price"), ("order__order_id",), (_on_days(_time(1, 5)),), (("none", 20, 10),)),
        (("last_other_price",), (), (), ((320,),)),
        (("last_other_price", "last_price"), (_MONTH,), (), ((_JAN, 20, None), (_FEB, 160, 160), (_MAR, 320, 320))),
        # Filters come before the choice.
        (("last_price", "first_price"), (), (_IS_OPEN,), ((160, 20),)),
        (("last_price",), (), ("{{ Dimension('customer__region') }} = 'eu'",), ((20,),)),
        (("last_open_price", "last_price"), (_REGION,), (), (("eu", 20, 20), ("us", None, None), (None, 160, 320))),
        # Order 4 without a price isn't among these.
        (("last_price",), (), (_on_days(_time(1, 5), _time(1, 20)),), ((40,),)),
        # An order with several tags is in each of them.
        (("last_price", "first_price"), (_TAG,), (), (("a", 5, 10), ("b", 160, 20), (None, 320, 40))),
        (("last_price", "orders"), ("order__has_b",), (), ((True, 160, 2), (False, 320, 5))),
        # Metrics of both tables have such columns.
        (("a_tags", "last_tag"), ("order__status",), (), (("shipped", 2, 2), ("open", 1, 5))),
        (
            ("a_tags", "shipped_orders", "last_price"),
            ("order__status",),
            (),
            (("shipped", 2, 3, None), ("open", 1, None, 160), (None, None, None, 320)),
        ),
        # As a filter of another metric.
        (("revenue",), (), ("{{ Metric('shipped_orders', ['customer']) }} >= 1",), ((70,),)),
        (("revenue",), (), ("{{ Metric('last_price', ['customer']) }} > 100",), ((325,),)),
        # Each metric has its own rows.
        (
            (
                "shipped_orders",
                "open_revenue",
                "revenue",
                "last_price",
                "first_price",
                "last_packed_price",
                "last_shipped_price",
            ),
            (_REGION,),
            (),
            (
                ("eu", 1, 20, 30, 20, 10, 20, 10),
                ("us", 2, None, 40, None, 40, None, None),
                (None, None, 165, 485, 320, 5, 160, None),
            ),
        ),
        (("last_shipped_price", "last_price", "last_packed_price"), (), (), ((None, 320, 160),)),
        # No rows.
        (("last_price", "shipped_orders", "revenue"), (), (_in_months(_APR, _APR),), ((None, None, None),)),
        (("last_price", "shipped_orders", "revenue"), (_MONTH,), (_in_months(_APR, _APR),), ()),
        (("daily_last_price",), (_MONTH,), (), ((_JAN, None), (_FEB, 160), (_MAR, 320), (_APR, None))),
        # Ratio and derived metrics.
        (("last_to_first", "shipped_share"), (), (), ((32, 3 / 7),)),
        (("last_to_first",), (_MONTH,), (), ((_JAN, None), (_FEB, 32), (_MAR, 1))),
        (("shipped_share",), (_REGION,), (), (("eu", 0.5), ("us", 1), (None, None))),
        (
            ("price_change", "previous_price", "previous_shipped_orders"),
            (_MONTH,),
            (_in_months(_FEB, _APR),),
            ((_FEB, None, None, 3), (_MAR, 160, 160, None), (_APR, None, 320, None)),
        ),
        # By region, the last order of February is the one without a region.
        (("previous_price",), (_MONTH, _REGION), (_in_months(_MAR, _MAR),), ((_MAR, None, 160),)),
        # Cumulative metrics choose the row in each window.
        (("last_price_to_date", "first_price_to_date", "shipped_orders_to_date"), (), (), ((320, 10, 3),)),
        (
            ("last_price_to_date", "first_price_to_date", "shipped_orders_to_date"),
            (_DAY,),
            (_on_days(_time(1, 5), _time(1, 19), _time(1, 20), _time(1, 31), _time(2, 10), _time(2, 29), _time(3, 2)),),
            (
                (_time(1, 5), 20, 10, 1),
                (_time(1, 19), 20, 10, 1),
                (_time(1, 20), 40, 10, 2),
                (_time(1, 31), None, 10, 3),
                (_time(2, 10), 5, 10, 3),
                (_time(2, 29), 160, 10, 3),
                (_time(3, 2), 320, 10, 3),
            ),
        ),
        (
            ("last_price_to_date",),
            (_DAY, _REGION),
            (_on_days(_time(1, 20), _time(2, 10)),),
            (
                (_time(1, 20), "eu", 20),
                (_time(1, 20), "us", 40),
                (_time(2, 10), "eu", 20),
                (_time(2, 10), "us", None),
                (_time(2, 10), None, 5),
            ),
        ),
        # Order 1 and 2 are in the window until the 14th.
        (
            ("last_price_in_10_days", "last_price_month_to_date", "last_open_price_to_date"),
            (_DAY,),
            (_on_days(_time(1, 14), _time(1, 15), _time(1, 29), _time(2, 1), _time(2, 11), _time(3, 1)),),
            (
                (_time(1, 14), 20, 20, 20),
                (_time(1, 15), None, 20, 20),
                (_time(1, 29), 40, 40, 20),
                (_time(2, 1), None, None, 20),
                (_time(2, 11), 5, 5, 5),
                (_time(3, 1), 320, 320, 160),
            ),
        ),
        (
            ("price_at_start_of_month",),
            (_DAY,),
            (_on_days(_time(2, 12), _time(3, 1), _time(3, 31), _time(4, 2)),),
            (
                (_time(2, 12), None),
                (_time(3, 1), 320),
                (_time(3, 31), 320),
                (_time(4, 2), 320),
            ),
        ),
        # The ad visit of customer 1 isn't the last one before the orders, but the other one isn't an ad visit.
        (("orders_of_visits", "shipped_orders_of_visits", "orders_of_ad_visits"), (), (), ((4, 2, 3),)),
        (("ad_visit_shipping_rate",), (), (), ((0.5,),)),
        (
            ("shipped_orders_of_visits", "orders_of_ad_visits"),
            ("customer",),
            (),
            ((1, 1, 2), (2, 1, None), (3, None, 1)),
        ),
    ),
)
def test_rows(
    engine: EhatEngine,
    ddl_sql_client: SqlClientWithDDLMethods,
    metric_names: Sequence[str],
    group_by_names: Sequence[str],
    where: Sequence[str],
    expected_rows: Sequence[Sequence[object]],
) -> None:
    """The expected rows are worked out by hand from the table in the description of this file."""
    _check_rows(engine, ddl_sql_client, metric_names, group_by_names, where, expected_rows)


@pytest.mark.parametrize(
    "metric_names, expected_reads",
    (
        # The same `where` or `order_by` uses the same rows.
        (("shipped_orders", "last_shipped_price"), 1),
        (("last_price", "first_price", "revenue"), 1),
        (("shipped_orders", "orders"), 2),
        (("shipped_orders", "open_revenue"), 2),
        (("last_price", "last_packed_price"), 2),
        (("last_price", "last_shipped_price"), 2),
        # The filter of a metric can still be a `CASE` in the aggregation.
        (("revenue", "filtered_revenue"), 1),
        (("open_revenue", "filtered_open_revenue"), 1),
        (("open_revenue", "filtered_revenue"), 2),
    ),
)
@pytest.mark.duckdb_only
def test_shared_reads(metric_names: Sequence[str], expected_reads: int) -> None:
    """Metrics that use other rows, or choose them by another `order_by`, are never calculated in one step."""
    yaml = _YAML + "".join(
        f"---\nmetric:\n  name: filtered_{name}\n  type: simple\n  type_params: {{measure: {name}}}\n"
        "  filter: \"{{ Dimension('order__packed_at') }} = 'never'\"\n"
        for name in ("revenue", "open_revenue")
    )
    sql = EhatCompiler(_load_manifest(yaml, "shop"), SqlEngine.DUCKDB).compile(metric_names, (_MONTH,)).sql
    if sql.count("FROM shop.eh_test_rows_orders") != expected_reads:
        pytest.fail(f"Expected {expected_reads} reads in\n{sql}")
    if (sql.count("GROUP BY") == 1) != (expected_reads == 1):
        pytest.fail(f"Expected one aggregation if there's one read, and otherwise one for each in\n{sql}")


@pytest.mark.parametrize("engine_type", tuple(SqlEngine))
@pytest.mark.parametrize("level", (SqlOptimizationLevel.O0, SqlOptimizationLevel.O5))
@pytest.mark.duckdb_only
def test_rendered_sql(engine: EhatEngine, engine_type: SqlEngine, level: SqlOptimizationLevel) -> None:
    """Checks the text for the engines that the tests don't run on."""
    sql_plan = engine.explain(
        EhatQueryRequest.create(
            metric_names=("last_shipped_price", "revenue"), group_by_names=(_REGION,), sql_optimization_level=level
        )
    ).convert_to_sql_plan_result.sql_plan
    sql = re.sub(r"\s+", " ", _ENGINE_TO_RENDERER[engine_type].render_sql_plan(sql_plan).sql)
    # ClickHouse leaves out NULL without this.
    nulls = " RESPECT NULLS" if engine_type is SqlEngine.CLICKHOUSE else ""
    column = r"[\w.`\"]+"
    for pattern in (
        rf"FIRST_VALUE\({column}\){nulls} OVER \( PARTITION BY {column} ORDER BY "
        rf"CASE WHEN {column} IS NULL THEN 1 ELSE 0 END ASC , {column} DESC , {column} DESC "
        r"ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING \) AS ehat__first_value_0",
        r"MAX\([\w.`\"]*ehat__first_value_0\) AS",
        r"WHERE (_where_1|\(status = 'shipped'\))",
    ):
        if len(re.findall(pattern, sql)) != 1:
            pytest.fail(f"Expected one {pattern} in\n{sql}")
