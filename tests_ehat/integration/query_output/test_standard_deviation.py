"""Tests `agg: stddev`, the sample standard deviation, in metrics and in dimensions that are calculated from many rows.

The orders, in `_TABLES`. Customer 1 is from `eu` and customer 2 from `us`. The region of customer 3 isn't known, and customer 4
has no orders. All eight prices together are the usual example for a standard deviation of 2.138.

    order  customer  price  ordered_at  tags
    1      1         2      01-05       a
    2      1         4      01-05       a, a
    3      1         4      01-20       b
    4      2         4      01-31
    5      2         5      02-10
    6      2         5      02-10
    7      3         7      02-20
    8                9      03-01       a
    9      3                03-02
"""

from __future__ import annotations

import datetime
import logging
import math
import re
from collections.abc import Iterator, Mapping, Sequence

import pytest
from ehat_semantics.sql.sql_table import SqlTable
from ehat_semantics.test_helpers.config_helpers import EhatTestConfiguration

from ehat import EhatCompiler
from ehat.data_table.column_types import InputCellValue
from ehat.data_table.ehat_table import EhatDataTable
from ehat.engine.ehat_engine import EhatEngine, EhatQueryRequest
from ehat.protocols.sql_client import SqlEngine
from ehat.sql.optimizer.optimization_levels import SqlOptimizationLevel
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.validations.semantic_manifest_validator import SemanticManifestValidator
from tests_ehat.fixtures.manifest_fixtures import EhatEngineTestFixture
from tests_ehat.fixtures.sql_clients.ddl_sql_client import SqlClientWithDDLMethods
from tests_ehat.integration.query_output.test_aggregated_dimensions import fail_if_an_optimizer_fails  # noqa: F401
from tests_ehat.integration.query_output.test_rows_of_metrics import (
    _ENGINE_TO_RENDERER,
    _check_rows,
    _in_months,
    _load_manifest,
    _on_days,
    _time,
)

logger = logging.getLogger(__name__)

_JAN, _FEB, _MAR, _APR = (_time(month, 1) for month in (1, 2, 3, 4))

# The column names and the rows of each table.
_TABLES: Mapping[str, tuple[Sequence[str], Sequence[tuple[InputCellValue, ...]]]] = {
    "customers": (("customer_id", "region"), ((1, "eu"), (2, "us"), (3, None), (4, "us"))),
    "orders": (
        ("order_id", "customer_id", "price", "ordered_at"),
        (
            (1, 1, 2, _time(1, 5)),
            (2, 1, 4, _time(1, 5)),
            (3, 1, 4, _time(1, 20)),
            (4, 2, 4, _time(1, 31)),
            (5, 2, 5, _time(2, 10)),
            (6, 2, 5, _time(2, 10)),
            (7, 3, 7, _time(2, 20)),
            (8, None, 9, _time(3, 1)),
            (9, 3, None, _time(3, 2)),
        ),
    ),
    "tags": (("tag_id", "order_id", "tag_name"), ((1, 1, "a"), (2, 2, "a"), (3, 2, "a"), (4, 3, "b"), (5, 8, "a"))),
    "days": (("ds",), tuple((_JAN + datetime.timedelta(days=days),) for days in range(121))),
}

_YAML = """
project_configuration:
  time_spines:
    - node_relation: {alias: eh_test_stddev_days, schema_name: $schema}
      primary_column: {name: ds, time_granularity: day}
---
semantic_model:
  name: customers
  node_relation: {schema_name: $schema, alias: eh_test_stddev_customers}
  entities: [{name: customer, type: primary, expr: customer_id}]
  dimensions: [{name: region, type: categorical}]
---
semantic_model:
  name: tags
  node_relation: {schema_name: $schema, alias: eh_test_stddev_tags}
  entities:
    - {name: tag, type: primary, expr: tag_id}
    - {name: order, type: foreign, expr: order_id, related_name: tags}
  dimensions: [{name: tag_name, type: categorical}]
---
semantic_model:
  name: orders
  node_relation: {schema_name: $schema, alias: eh_test_stddev_orders}
  defaults: {agg_time_dimension: ordered_at}
  entities:
    - {name: order, type: primary, expr: order_id}
    - {name: customer, type: foreign, expr: customer_id}
  measures:
    - {name: orders, agg: count, create_metric: true}
    - {name: revenue, agg: sum, expr: price, create_metric: true}
    - {name: average_price, agg: average, expr: price, create_metric: true}
    - {name: median_price, agg: median, expr: price, create_metric: true}
    - {name: price_spread, agg: stddev, expr: price, create_metric: true}
    - {name: decimal_spread, agg: stddev, expr: "price * CAST(1 AS DECIMAL(10, 2))", create_metric: true}
    - {name: large_number_spread, agg: stddev, expr: 1000000000 + price, create_metric: true}
    - {name: spread_above_2, agg: stddev, expr: price, where: price > 2, create_metric: true}
    - name: spread_on_first_day
      agg: stddev
      expr: price
      non_additive_dimension: {name: ordered_at, window_choice: min}
      create_metric: true
  dimensions:
    - {name: ordered_at, type: time, type_params: {time_granularity: day}}
    - {name: spread_of_customer, type: categorical, measure: price_spread, entity: customer}
---
metric:
  name: eu_spread
  description: With its own aggregation
  type: simple
  type_params:
    expr: price
    metric_aggregation_params: {semantic_model: orders, agg: stddev}
  filter: "{{ Dimension('customer__region') }} = 'eu'"
---
metric:
  name: monthly_spread
  type: simple
  type_params: {measure: {name: price_spread, join_to_timespine: true}}
---
metric: {name: spread_to_date, type: cumulative, type_params: {measure: price_spread}}
---
metric:
  name: spread_to_last_day
  type: cumulative
  type_params: {measure: price_spread, cumulative_type_params: {period_agg: last}}
---
metric:
  name: spread_in_10_days
  type: cumulative
  type_params: {measure: price_spread, cumulative_type_params: {window: 10 days}}
---
metric:
  name: spread_month_to_date
  type: cumulative
  type_params: {measure: price_spread, cumulative_type_params: {grain_to_date: month}}
---
metric:
  name: relative_spread
  type: ratio
  type_params: {numerator: {name: price_spread}, denominator: {name: average_price}}
---
metric:
  name: previous_spread
  type: derived
  type_params: {expr: previous, metrics: [{name: price_spread, offset_window: 1 month, alias: previous}]}
---
metric:
  name: two_spreads_above_average
  type: derived
  type_params: {expr: average_price + 2 * price_spread, metrics: [{name: average_price}, {name: price_spread}]}
"""


@pytest.fixture(scope="module")
def engine(
    ddl_sql_client: SqlClientWithDDLMethods, create_source_tables: None, ehat_test_configuration: EhatTestConfiguration
) -> Iterator[EhatEngine]:
    """An engine for the tables and the semantic models above."""
    schema = ehat_test_configuration.ehat_source_schema
    for name, (column_names, rows) in _TABLES.items():
        table = SqlTable(schema, f"eh_test_stddev_{name}")
        ddl_sql_client.execute(f"DROP TABLE IF EXISTS {table.sql}")
        ddl_sql_client.create_table_from_data_table(table, EhatDataTable.create_from_rows(column_names, rows))
    is_duckdb = ddl_sql_client.sql_engine_type is SqlEngine.DUCKDB
    if is_duckdb:
        # `_check_rows` runs queries for PostgreSQL, and this is the only function in them that DuckDB doesn't have.
        ddl_sql_client.execute(
            "CREATE OR REPLACE MACRO make_interval(days := 0, months := 0) "
            "AS to_days(CAST(days AS INTEGER)) + to_months(CAST(months AS INTEGER))"
        )
    yield EhatEngineTestFixture.from_parameters(ddl_sql_client, _load_manifest(_YAML, schema)).ehat_engine
    if is_duckdb:
        ddl_sql_client.execute("DROP MACRO make_interval")
    for name in _TABLES:
        ddl_sql_client.execute(f"DROP TABLE {schema}.eh_test_stddev_{name}")


_MONTH = "metric_time__month"
_DAY = "metric_time__day"
_REGION = "customer__region"
_SPREAD_OF_CUSTOMER = "customer__spread_of_customer"

# The squared distances from the average add up to 32 for all eight prices, which are 5 on average.
_ALL = math.sqrt(32 / 7)
# 2, 4 and 4, which are also the prices of customer 1. It's the same for 5, 5 and 7.
_EU = _FEBRUARY = math.sqrt((8 / 3) / 2)
# 4, 5 and 5, which are also the prices of customer 2.
_US = math.sqrt((2 / 3) / 2)
# 2, 4, 4 and 4 are 3.5 on average, so it's the square root of (2.25 + 3 * 0.25) / 3.
_JANUARY = 1


def test_manifest_is_valid(engine: EhatEngine) -> None:  # noqa: D103
    result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(
        _load_manifest(_YAML, "shop")
    )
    assert result.errors == ()


@pytest.mark.parametrize(
    "metric_names, group_by_names, where, expected_rows",
    (
        (("price_spread",), (), (), ((_ALL,),)),
        (("price_spread", "decimal_spread", "large_number_spread"), (), (), ((_ALL, _ALL, _ALL),)),
        # March has the price 9 and an order without a price.
        (("price_spread",), (_MONTH,), (), ((_JAN, _JANUARY), (_FEB, _FEBRUARY), (_MAR, None))),
        (("price_spread",), (_REGION,), (), (("eu", _EU), ("us", _US), (None, math.sqrt(2)))),
        # Two equal prices have a standard deviation of 0, and one price has none.
        (
            ("price_spread", "orders"),
            (_DAY,),
            (),
            (
                (_time(1, 5), math.sqrt(2), 2),
                (_time(1, 20), None, 1),
                (_time(1, 31), None, 1),
                (_time(2, 10), 0, 2),
                (_time(2, 20), None, 1),
                (_time(3, 1), None, 1),
                (_time(3, 2), None, 1),
            ),
        ),
        # One value, only NULL, and no rows.
        (("price_spread", "revenue"), (), (_on_days(_time(3, 1)),), ((None, 9),)),
        (("price_spread", "revenue"), (), (_on_days(_time(3, 2)),), ((None, None),)),
        (("price_spread", "revenue"), (), (_in_months(_APR, _APR),), ((None, None),)),
        (("price_spread", "revenue"), (_MONTH,), (_in_months(_APR, _APR),), ()),
        # Next to other metrics, also with other rows.
        (
            ("price_spread", "revenue", "average_price", "median_price", "orders"),
            (_MONTH,),
            (),
            (
                (_JAN, _JANUARY, 14, 3.5, 4, 4),
                (_FEB, _FEBRUARY, 17, 17 / 3, 5, 3),
                (_MAR, None, 9, 9, 9, 2),
            ),
        ),
        # Without the price 2, the others are 38 / 7 on average.
        (("spread_above_2", "price_spread"), (), (), ((math.sqrt((228 - 38**2 / 7) / 6), _ALL),)),
        (
            ("spread_above_2", "price_spread"),
            (_MONTH,),
            (),
            ((_JAN, 0, _JANUARY), (_FEB, _FEBRUARY, _FEBRUARY), (_MAR, None, None)),
        ),
        (("eu_spread", "price_spread", "revenue"), (), (), ((_EU, _ALL, 40),)),
        (
            ("eu_spread", "price_spread"),
            (_REGION,),
            (),
            (("eu", _EU, _EU), ("us", None, _US), (None, None, math.sqrt(2))),
        ),
        (("price_spread",), (), ("{{ Dimension('customer__region') }} = 'us'",), ((_US,),)),
        # Order 2 has the same tag twice, and counts once.
        (
            ("price_spread", "orders"),
            ("EACH(order__tags.tag_name)",),
            (),
            (("a", math.sqrt(13), 3), ("b", None, 1), (None, math.sqrt(4.75 / 3), 5)),
        ),
        (("spread_on_first_day",), (_MONTH,), (), ((_JAN, math.sqrt(2)), (_FEB, 0), (_MAR, None))),
        # A month without orders has no value either.
        (("monthly_spread",), (_MONTH,), (), ((_JAN, _JANUARY), (_FEB, _FEBRUARY), (_MAR, None), (_APR, None))),
        # As a filter of another metric.
        (("orders",), (), ("{{ Metric('price_spread', ['customer']) }} > 1",), ((3,),)),
        (("orders",), (), ("{{ Metric('price_spread', ['customer']) }} IS NULL",), ((3,),)),
        # Ratio and derived metrics.
        (("relative_spread", "two_spreads_above_average"), (), (), ((_ALL / 5, 5 + 2 * _ALL),)),
        (
            ("relative_spread", "two_spreads_above_average"),
            (_MONTH,),
            (),
            ((_JAN, 1 / 3.5, 5.5), (_FEB, _FEBRUARY * 3 / 17, 17 / 3 + 2 * _FEBRUARY), (_MAR, None, None)),
        ),
        (
            ("previous_spread", "price_spread"),
            (_MONTH,),
            (_in_months(_FEB, _APR),),
            ((_FEB, _JANUARY, _FEBRUARY), (_MAR, _FEBRUARY, None), (_APR, None, None)),
        ),
        # Cumulative metrics use the prices of all days in the window, and not the standard deviation of each day. January 4 is
        # before the first order, so it has no row.
        (("spread_to_date",), (), (), ((_ALL,),)),
        (
            ("spread_to_date", "spread_in_10_days", "spread_month_to_date"),
            (_DAY,),
            (
                _on_days(
                    *(_time(1, day) for day in (4, 5, 14, 15, 20, 31)),
                    *(_time(2, day) for day in (1, 10, 19, 20)),
                    _time(3, 2),
                ),
            ),
            (
                (_time(1, 5), math.sqrt(2), math.sqrt(2), math.sqrt(2)),
                (_time(1, 14), math.sqrt(2), math.sqrt(2), math.sqrt(2)),
                (_time(1, 15), math.sqrt(2), None, math.sqrt(2)),
                (_time(1, 20), _EU, None, _EU),
                (_time(1, 31), _JANUARY, None, _JANUARY),
                (_time(2, 1), _JANUARY, None, None),
                # 2, 4, 4, 4, 5 and 5 are 4 on average.
                (_time(2, 10), math.sqrt(6 / 5), 0, 0),
                (_time(2, 19), math.sqrt(6 / 5), 0, 0),
                (_time(2, 20), math.sqrt((151 - 31**2 / 7) / 6), None, _FEBRUARY),
                (_time(3, 2), _ALL, None, None),
            ),
        ),
        (
            ("spread_to_date",),
            (_DAY, _REGION),
            (_on_days(_time(2, 20), _time(3, 2)),),
            (
                (_time(2, 20), "eu", _EU),
                (_time(2, 20), "us", _US),
                (_time(2, 20), None, None),
                (_time(3, 2), "eu", _EU),
                (_time(3, 2), "us", _US),
                (_time(3, 2), None, math.sqrt(2)),
            ),
        ),
        # The value on the first or last day of each month.
        (
            ("spread_to_date", "spread_to_last_day"),
            (_MONTH,),
            (_in_months(_FEB, _MAR),),
            ((_FEB, _JANUARY, math.sqrt((151 - 31**2 / 7) / 6)), (_MAR, _ALL, _ALL)),
        ),
        # The dimension of a customer, which has the prices of all months.
        (
            ("orders", "price_spread"),
            (_SPREAD_OF_CUSTOMER,),
            (),
            ((_EU, 3, _EU), (_US, 3, _US), (None, 3, math.sqrt(2))),
        ),
        (("orders",), (_SPREAD_OF_CUSTOMER,), (_in_months(_JAN, _JAN),), ((_EU, 3), (_US, 1))),
        (("revenue",), (), (f"{{{{ Dimension('{_SPREAD_OF_CUSTOMER}') }}}} > 1",), ((10,),)),
        # Customer 3 has one price, and customer 4 has no orders.
        ((), ("customer", _SPREAD_OF_CUSTOMER), (), ((1, _EU), (2, _US), (3, None), (4, None))),
    ),
)
def test_standard_deviation(
    engine: EhatEngine,
    ddl_sql_client: SqlClientWithDDLMethods,
    metric_names: Sequence[str],
    group_by_names: Sequence[str],
    where: Sequence[str],
    expected_rows: Sequence[Sequence[object]],
) -> None:
    """The expected rows are worked out by hand from the table in the description of this file."""
    _check_rows(engine, ddl_sql_client, metric_names, group_by_names, where, expected_rows)


def test_floating_point_number(engine: EhatEngine, ddl_sql_client: SqlClientWithDDLMethods) -> None:
    """PostgreSQL returns a DECIMAL for whole numbers and for decimals without a cast."""
    request = EhatQueryRequest.create(metric_names=("price_spread", "decimal_spread"))
    sql = engine.explain(request).sql_statement.sql
    (row,) = ddl_sql_client.query(sql).rows
    assert [type(value) for value in row] == [float, float]
    dimension_request = EhatQueryRequest.create(group_by_names=("customer", _SPREAD_OF_CUSTOMER))
    dimension_sql = engine.explain(dimension_request).sql_statement.sql
    assert {type(value) for _, value in ddl_sql_client.query(dimension_sql).rows} == {float, type(None)}


@pytest.mark.parametrize(
    "metric_names, group_by_name, expected_reads, expected_calculations",
    (
        # The same rows are only read once.
        (("price_spread", "revenue"), _MONTH, 1, 1),
        # The calculation isn't repeated for the ratio, as for any other aggregation.
        (("price_spread", "relative_spread"), _MONTH, 1, 1),
        # Other rows are another step, without a `CASE` in the aggregation.
        (("price_spread", "eu_spread"), _MONTH, 2, 2),
        (("price_spread", "eu_spread"), _REGION, 1, 2),
    ),
)
@pytest.mark.duckdb_only
def test_shared_reads(  # noqa: D103
    metric_names: Sequence[str], group_by_name: str, expected_reads: int, expected_calculations: int
) -> None:
    sql = EhatCompiler(_load_manifest(_YAML, "shop"), SqlEngine.DUCKDB).compile(metric_names, (group_by_name,)).sql
    for text, expected_count in (
        ("FROM shop.eh_test_stddev_orders", expected_reads),
        ("STDDEV_SAMP(", expected_calculations),
        ("CASE", 0),
    ):
        if sql.count(text) != expected_count:
            pytest.fail(f"Expected {expected_count} {text} in\n{sql}")


@pytest.mark.parametrize("engine_type", tuple(SqlEngine))
@pytest.mark.parametrize("level", (SqlOptimizationLevel.O0, SqlOptimizationLevel.O5))
@pytest.mark.duckdb_only
def test_rendered_sql(engine: EhatEngine, engine_type: SqlEngine, level: SqlOptimizationLevel) -> None:
    """Checks the text for the engines that the tests don't run on, for a metric and a dimension."""
    sql_plan = engine.explain(
        EhatQueryRequest.create(
            metric_names=("price_spread",), group_by_names=(_SPREAD_OF_CUSTOMER,), sql_optimization_level=level
        )
    ).convert_to_sql_plan_result.sql_plan
    sql = re.sub(r"\s+", " ", _ENGINE_TO_RENDERER[engine_type].render_sql_plan(sql_plan).sql)
    double_type = {
        SqlEngine.BIGQUERY: "FLOAT64",
        SqlEngine.CLICKHOUSE: "Nullable(Float64)",
        SqlEngine.POSTGRES: "DOUBLE PRECISION",
        SqlEngine.REDSHIFT: "DOUBLE PRECISION",
    }.get(engine_type, "DOUBLE")
    value = rf"CAST\([\w.`\"]+ AS {re.escape(double_type)}\)"
    pattern = (
        rf"CASE WHEN COUNT\({value}\) > 1 THEN stddevSampStable\({value}\) END AS"
        if engine_type is SqlEngine.CLICKHOUSE
        else rf"STDDEV_SAMP\({value}\) AS"
    )
    if len(re.findall(pattern, sql)) != 2 or sql.lower().count("stddev") - sql.count("eh_test_stddev") != 2:
        pytest.fail(f"Expected two of {pattern} in\n{sql}")
