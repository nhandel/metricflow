"""Tests the exact median and percentile of metrics, which each SQL engine needs to be written in its own way.

The amounts are decimal numbers without decimals, and the expected values are worked out by hand from `_TABLES`.
"""

from __future__ import annotations

import datetime
import logging
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import pytest
from ehat_semantics.model.semantic_manifest_lookup import SemanticManifestLookup
from ehat_semantics.sql.sql_table import SqlTable
from ehat_semantics.test_helpers.config_helpers import EhatTestConfiguration
from sqlalchemy import create_engine

from ehat.data_table.column_types import InputCellValue
from ehat.data_table.ehat_table import EhatDataTable
from ehat.dataflow.optimizer.dataflow_optimizer_factory import DataflowPlanOptimization
from ehat.engine.ehat_engine import EhatEngine, EhatQueryRequest
from ehat.protocols.sql_client import SqlEngine
from ehat.sql.optimizer.optimization_levels import SqlOptimizationLevel
from ehat.sql.render.big_query import BigQuerySqlPlanRenderer
from ehat.sql.render.redshift import RedshiftSqlPlanRenderer
from ehat.sql.render.sql_plan_renderer import SqlPlanRenderer
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.parsing.dir_to_model import parse_yaml_files_to_validation_ready_semantic_manifest
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from tests_ehat.fixtures.manifest_fixtures import EhatEngineTestFixture
from tests_ehat.fixtures.sql_clients.ddl_sql_client import SqlClientWithDDLMethods
from tests_ehat.fixtures.sql_clients.sqlalchemy_client import SqlAlchemyBasedSqlClient
from tests_ehat.integration.query_output.test_aggregated_dimensions import fail_if_an_optimizer_fails  # noqa: F401

logger = logging.getLogger(__name__)


def _day(month: int, day: int) -> datetime.datetime:
    return datetime.datetime(2020, month, day)


# The column names and the rows of each table.
_TABLES: Mapping[str, tuple[Sequence[str], Sequence[tuple[InputCellValue, ...]]]] = {
    "customers": (("customer_id", "region"), ((1, "eu"), (2, "us"))),
    # The amount of order 3 and the tax of order 5 are unknown. Order 4 has no customer, and two orders have no status.
    "orders": (
        ("order_id", "status", "customer_id", "amount", "tax", "ordered_at"),
        (
            (1, "open", 1, 1, 10, _day(1, 5)),
            (2, "open", 1, 2, 13, _day(1, 6)),
            (3, "paid", 2, None, 20, _day(1, 6)),
            (4, "paid", None, 80, 40, _day(1, 7)),
            (5, None, 2, 5, None, _day(1, 8)),
            (6, None, 2, 8, 50, _day(2, 3)),
        ),
    ),
    "days": (("ds",), tuple((_day(1, day),) for day in range(4, 10))),
}


def _create_metric_yaml(name: str, expr: str, aggregation: str, other_settings: str = "") -> str:
    return f"""
---
metric:
  name: {name}
  type: simple
  type_params:
    expr: {expr}
    metric_aggregation_params: {{semantic_model: orders, {aggregation}}}
  {other_settings}
"""


# The decimal type depends on the engine.
_AMOUNT = "CAST(amount AS $decimal)"
_TAX = "CAST(tax AS $decimal)"
_YAML = (
    """
project_configuration:
  time_spines:
    - node_relation: {schema_name: $schema, alias: eh_test_percentile_days}
      primary_column: {name: ds, time_granularity: day}
---
semantic_model:
  name: orders
  node_relation: {schema_name: $schema, alias: eh_test_percentile_orders}
  defaults: {agg_time_dimension: ordered_at}
  entities:
    - {name: order, type: primary, expr: order_id}
    - {name: customer, type: foreign, expr: customer_id}
  dimensions:
    - {name: ordered_at, type: time, type_params: {time_granularity: day}}
    - {name: status, type: categorical}
---
semantic_model:
  name: customers
  node_relation: {schema_name: $schema, alias: eh_test_percentile_customers}
  entities: [{name: customer, type: primary, expr: customer_id}]
  dimensions: [{name: region, type: categorical}]
---
semantic_model:
  name: orders_of_ehat
  node_relation: {schema_name: $schema, alias: eh_test_percentile_orders}
  defaults: {agg_time_dimension: ordered_at}
  entities: [{name: ehat, type: primary, expr: order_id}]
  dimensions:
    - {name: ordered_at, type: time, type_params: {time_granularity: day}}
    - {name: percentile_0, type: categorical, expr: status}
---
metric:
  name: number_of_customers
  type: simple
  type_params: {expr: customer_id, metric_aggregation_params: {semantic_model: orders, agg: count_distinct}}
---
metric:
  name: orders
  type: simple
  type_params: {expr: order_id, metric_aggregation_params: {semantic_model: orders, agg: count}}
---
metric:
  name: median_amount_or_0
  type: simple
  type_params:
    expr: CAST(amount AS $decimal)
    fill_nulls_with: 0
    metric_aggregation_params: {semantic_model: orders, agg: median}
---
metric:
  name: median_amount_in_2_days
  type: cumulative
  type_params: {cumulative_type_params: {metric: {name: median_amount}, window: 2 days}}
---
metric:
  name: median_amount_to_date
  type: cumulative
  type_params: {cumulative_type_params: {metric: {name: median_amount}}}
---
metric:
  name: median_gap
  type: derived
  type_params: {expr: median_tax - median_amount, metrics: [{name: median_tax}, {name: median_amount}]}
"""
    + _create_metric_yaml("median_order", "order_id", "agg: median")
    + _create_metric_yaml("median_customer", "customer_id", "agg: median")
    + _create_metric_yaml("p90_customer", "customer_id", "agg: percentile, agg_params: {percentile: 0.9}")
    + _create_metric_yaml(
        "total_of_paid_order_ids", "order_id", "agg: sum", "filter: \"{{ Dimension('order__status') }} = 'paid'\""
    )
    + _create_metric_yaml("total_amount", _AMOUNT, "agg: sum")
    + _create_metric_yaml("median_amount", _AMOUNT, "agg: median")
    + _create_metric_yaml("median_amount_of_ehat", _AMOUNT, "agg: median").replace(
        "semantic_model: orders", "semantic_model: orders_of_ehat"
    )
    + _create_metric_yaml("median_tax", _TAX, "agg: median")
    + _create_metric_yaml("p90_amount", _AMOUNT, "agg: percentile, agg_params: {percentile: 0.9}")
    + _create_metric_yaml(
        "median_open_amount", _AMOUNT, "agg: median", "filter: \"{{ Dimension('order__status') }} = 'open'\""
    )
    + _create_metric_yaml(
        "total_paid_amount", _AMOUNT, "agg: sum", "filter: \"{{ Dimension('order__status') }} = 'paid'\""
    )
    + _create_metric_yaml(
        "discrete_median", _AMOUNT, "agg: percentile, agg_params: {percentile: 0.5, use_discrete_percentile: true}"
    )
    + _create_metric_yaml(
        "approximate_median",
        _AMOUNT,
        "agg: percentile, agg_params: {percentile: 0.5, use_approximate_percentile: true}",
    )
)


@dataclass(frozen=True)
class _Query:
    """A query, and the rows that it has to return."""

    name: str
    metric_names: tuple[str, ...]
    group_by_names: tuple[str, ...]
    where: tuple[str, ...]
    # Each row has the values of the group-by items first.
    rows: tuple[tuple[object, ...], ...]


_IS_PAID = "{{ Dimension('order__status') }} = 'paid'"
_IS_MISSING = "{{ Dimension('order__status') }} = 'missing'"
_QUERIES = (
    _Query("total", ("median_amount",), (), (), ((5,),)),
    _Query("group", ("median_amount",), ("order__status",), (), (("open", 1.5), ("paid", 80), (None, 6.5))),
    _Query("filter", ("median_amount",), (), ("{{ Dimension('order__status') }} = 'open'",), ((1.5,),)),
    _Query(
        "several_metrics",
        ("orders", "median_amount", "median_tax", "p90_amount", "median_open_amount", "total_amount"),
        ("order__status",),
        (),
        (
            ("open", 2, 1.5, 11.5, 1.9, 1.5, 3),
            ("paid", 2, 80, 30, 80, None, 80),
            (None, 2, 6.5, 50, 7.7, None, 13),
        ),
    ),
    _Query(
        "several_metrics_without_group",
        ("orders", "median_amount", "median_tax", "p90_amount", "median_open_amount", "total_amount"),
        (),
        (),
        ((6, 5, 20, 51.2, 1.5, 96),),
    ),
    _Query(
        "joined_dimension",
        ("median_amount", "orders"),
        ("customer__region",),
        (),
        (("eu", 1.5, 2), ("us", 6.5, 3), (None, 80, 1)),
    ),
    _Query("month", ("median_amount",), ("metric_time__month",), (), ((_day(1, 1), 3.5), (_day(2, 1), 8))),
    # The other days have orders, but none of them are open or paid.
    _Query(
        "different_filters",
        ("median_open_amount", "total_paid_amount"),
        ("metric_time__day",),
        (),
        ((_day(1, 5), 1, None), (_day(1, 6), 2, None), (_day(1, 7), None, 80)),
    ),
    # Both metrics are calculated in one step, as they are of columns. The customers are 1, 1, 2 and NULL.
    _Query(
        "shared_filter",
        ("median_customer", "total_of_paid_order_ids"),
        (),
        ("{{ Dimension('order__status') }} IS NOT NULL",),
        ((1, 7),),
    ),
    # Without rows, there is one row with NULL in the result if there are no groups.
    _Query("no_rows", ("median_amount",), (), (_IS_MISSING,), ((None,),)),
    _Query("no_rows_with_0", ("median_amount_or_0", "median_tax"), (), (_IS_MISSING,), ((0, None),)),
    _Query("no_groups", ("median_amount",), ("order__status",), (_IS_MISSING,), ()),
    _Query(
        "fill_nulls_with",
        ("median_amount", "median_amount_or_0"),
        ("customer",),
        (_IS_PAID,),
        ((2, None, 0), (None, 80, 80)),
    ),
    _Query(
        "window",
        ("median_amount_in_2_days",),
        ("metric_time__day",),
        (),
        ((_day(1, 5), 1), (_day(1, 6), 1.5), (_day(1, 7), 41), (_day(1, 8), 42.5), (_day(1, 9), 5)),
    ),
    _Query(
        "window_and_other_metric",
        ("median_amount_in_2_days", "median_tax"),
        ("metric_time__day",),
        ("{{ TimeDimension('metric_time', 'day') }} = '2020-01-06'",),
        ((_day(1, 6), 1.5, 16.5),),
    ),
    _Query("to_date", ("median_amount_to_date",), (), (), ((5,),)),
    _Query("derived", ("median_gap",), ("order__status",), (), (("open", 10), ("paid", -50), (None, 43.5))),
    # The median is 1.5 for customer 1 and 6.5 for customer 2.
    _Query("metric_filter", ("orders",), (), ("{{ Metric('median_amount', ['customer']) }} > 6",), ((3,),)),
    # For BigQuery, the median is in a column that would have the same name as this dimension.
    _Query(
        "name_of_dimension",
        ("median_amount_of_ehat",),
        ("ehat__percentile_0",),
        (),
        (("open", 1.5), ("paid", 80), (None, 6.5)),
    ),
    # Both are in one SELECT, also in Redshift.
    _Query(
        "distinct_count",
        ("median_order", "number_of_customers"),
        ("order__status",),
        (),
        (("open", 1.5, 1), ("paid", 3.5, 1), (None, 5.5, 1)),
    ),
)
# Some engines don't have this.
_DISCRETE_QUERIES = (
    _Query("discrete_total", ("discrete_median",), (), (), ((5,),)),
    _Query(
        "discrete_group",
        ("discrete_median", "median_amount"),
        ("order__status",),
        (),
        (("open", 1, 1.5), ("paid", 80, 80), (None, 5, 6.5)),
    ),
)


def _load_manifest(configuration: EhatTestConfiguration, sql_engine: SqlEngine) -> PydanticSemanticManifest:
    # In ClickHouse, other types can't have NULL.
    decimal_type = "Nullable(DECIMAL(18, 0))" if sql_engine is SqlEngine.CLICKHOUSE else "DECIMAL(18, 0)"
    yaml = _YAML.replace("$schema", configuration.ehat_source_schema).replace("$decimal", decimal_type)
    return parse_yaml_files_to_validation_ready_semantic_manifest(
        [YamlConfigFile(filepath="percentiles.yaml", contents=yaml)]
    ).semantic_manifest


@pytest.fixture(scope="module")
def engine(
    ddl_sql_client: SqlClientWithDDLMethods, create_source_tables: None, ehat_test_configuration: EhatTestConfiguration
) -> Iterator[EhatEngine]:
    """An engine for the tables and the metrics above."""
    tables = {
        SqlTable(ehat_test_configuration.ehat_source_schema, f"eh_test_percentile_{name}"): data
        for name, data in _TABLES.items()
    }
    for table, (column_names, rows) in tables.items():
        ddl_sql_client.execute(f"DROP TABLE IF EXISTS {table.sql}")
        ddl_sql_client.create_table_from_data_table(table, EhatDataTable.create_from_rows(column_names, rows))
    manifest = _load_manifest(ehat_test_configuration, ddl_sql_client.sql_engine_type)
    yield EhatEngineTestFixture.from_parameters(ddl_sql_client, manifest).ehat_engine
    for table in tables:
        ddl_sql_client.execute(f"DROP TABLE {table.sql}")


def _create_sql(engine: EhatEngine, query: _Query) -> Sequence[str]:
    """Return the SQL without and with optimizers."""
    return tuple(
        engine.explain(
            EhatQueryRequest.create(
                metric_names=query.metric_names,
                group_by_names=query.group_by_names,
                where_constraints=query.where,
                sql_optimization_level=level,
                dataflow_plan_optimizations=optimizations,
            )
        ).sql_statement.sql
        for level, optimizations in (
            (SqlOptimizationLevel.O0, frozenset[DataflowPlanOptimization]()),
            (SqlOptimizationLevel.O5, DataflowPlanOptimization.all_optimizations()),
        )
    )


def _as_text(rows: Sequence[Sequence[object]]) -> Sequence[Sequence[str]]:
    """Engines return different types for the same number, and floating-point numbers that aren't exactly the same."""
    return sorted([_cell_as_text(cell) for cell in row] for row in rows)


def _cell_as_text(cell: object) -> str:
    # e.g. 51.2, `51.20000000000001` and `Decimal('51.200')`
    text = str(cell)
    return f"{float(text):.6f}" if re.fullmatch(r"-?\d+(\.\d+)?", text) else text


def _check_rows(sql_client: SqlClientWithDDLMethods, sql: str, query: _Query) -> None:
    rows = sql_client.query(sql).rows
    if _as_text(rows) != _as_text(query.rows):
        pytest.fail(f"Expected {query.rows}, got {rows} from\n{sql}")


@pytest.mark.parametrize("query", _QUERIES, ids=lambda query: query.name)
def test_result(ddl_sql_client: SqlClientWithDDLMethods, engine: EhatEngine, query: _Query) -> None:  # noqa: D103
    for sql in _create_sql(engine, query):
        _check_rows(ddl_sql_client, sql, query)


def _create_engine_for_sql_only(
    configuration: EhatTestConfiguration, sql_engine: SqlEngine, renderer: SqlPlanRenderer
) -> EhatEngine:
    # Nothing is run with this connection.
    connection = create_engine("duckdb://")
    sql_client = SqlAlchemyBasedSqlClient(
        engine=connection, sql_engine_type=sql_engine, sql_plan_renderer=renderer, dry_run_engine=connection
    )
    return EhatEngine(
        semantic_manifest_lookup=SemanticManifestLookup(_load_manifest(configuration, sql_engine)),
        sql_client=sql_client,
    )


def _convert_to_duckdb_sql(sql: str) -> str:
    """DuckDB has the functions of BigQuery and Redshift, but with other names."""
    for pattern, replacement in (
        (r"PERCENTILE_(CONT|DISC)\((?!\d)", r"QUANTILE_\1("),
        ("FLOAT64", "DOUBLE"),
        (r"EXTRACT\(isoweek", "EXTRACT(week"),
        (r"EXTRACT\(dayofyear", "EXTRACT(doy"),
        ("`", ""),
        # e.g. TIMESTAMP_TRUNC(src.ds, month)
        (r"TIMESTAMP_TRUNC\(([\w.]+), (iso)?(\w+)\)", r"DATE_TRUNC('\3', \1)"),
        # e.g. DATE_SUB(CAST(src.ds AS DATETIME), INTERVAL 2 day)
        (r"DATE_SUB\((CAST\([\w.]+ AS DATETIME\)), (INTERVAL \d+ \w+)\)", r"(\1 - \2)"),
        # e.g. DATEADD(day, -2, src.ds)
        (r"DATEADD\((\w+), (-\d+), ([\w.]+)\)", r"(\3 + INTERVAL (\2) \1)"),
    ):
        sql = re.sub(pattern, replacement, sql)
    return sql


@pytest.mark.duckdb_only
@pytest.mark.parametrize("query", (*_QUERIES, *_DISCRETE_QUERIES), ids=lambda query: query.name)
def test_bigquery(
    ddl_sql_client: SqlClientWithDDLMethods,
    engine: EhatEngine,
    ehat_test_configuration: EhatTestConfiguration,
    query: _Query,
) -> None:
    """BigQuery only has the exact percentile as a window function. `engine` is here because it creates the tables."""
    bigquery = _create_engine_for_sql_only(ehat_test_configuration, SqlEngine.BIGQUERY, BigQuerySqlPlanRenderer())
    for sql in _create_sql(bigquery, query):
        if "OVER (" not in sql or "WITHIN GROUP" in sql or "APPROX_QUANTILES" in sql:
            pytest.fail(f"Expected only window functions in {sql}")
        if "-- Calculate Percentiles" not in sql:
            pytest.fail(f"Expected the comment for SQL that only calculates percentiles in {sql}")
        # A name in the GROUP BY is the selected column. In DuckDB, it can also be a column of a table.
        sql = re.sub(r"GROUP BY\s+\w+(\s+, \w+)*", "GROUP BY ALL", sql)
        _check_rows(ddl_sql_client, _convert_to_duckdb_sql(sql), query)


@pytest.mark.duckdb_only
def test_approximate_percentile_in_bigquery(ehat_test_configuration: EhatTestConfiguration) -> None:
    """An approximate percentile works with GROUP BY, so it needs no window function, also next to an exact one."""
    bigquery = _create_engine_for_sql_only(ehat_test_configuration, SqlEngine.BIGQUERY, BigQuerySqlPlanRenderer())
    for sql in _create_sql(bigquery, _Query("", ("approximate_median",), ("order__status",), (), ())):
        assert (sql.count("APPROX_QUANTILES("), sql.count("OVER (")) == (1, 0)
    for sql in _create_sql(bigquery, _Query("", ("approximate_median", "median_amount"), (), (), ())):
        assert (sql.count("APPROX_QUANTILES("), sql.count("OVER (")) == (1, 1)


@pytest.mark.duckdb_only
@pytest.mark.parametrize("query", _QUERIES, ids=lambda query: query.name)
def test_redshift(
    ddl_sql_client: SqlClientWithDDLMethods,
    engine: EhatEngine,
    ehat_test_configuration: EhatTestConfiguration,
    query: _Query,
) -> None:
    """In Redshift, all percentiles in a SELECT have to be for the same values. DuckDB can run the same SQL."""
    redshift = _create_engine_for_sql_only(ehat_test_configuration, SqlEngine.REDSHIFT, RedshiftSqlPlanRenderer())
    for sql in _create_sql(redshift, query):
        for select in sql.split("SELECT"):
            if len(set(re.findall(r"ORDER BY CAST\((.*?) AS DOUBLE PRECISION\)", select))) > 1:
                pytest.fail(f"A SELECT has percentiles of different values in {sql}")
        _check_rows(ddl_sql_client, _convert_to_duckdb_sql(sql), query)


@pytest.mark.duckdb_only
def test_number_of_steps(engine: EhatEngine, ehat_test_configuration: EhatTestConfiguration) -> None:
    """Only Redshift needs another step for the percentile of another column, and not for one of the same column."""
    query = _Query("", ("orders", "median_customer", "p90_customer", "median_order"), (), (), ())
    redshift = _create_engine_for_sql_only(ehat_test_configuration, SqlEngine.REDSHIFT, RedshiftSqlPlanRenderer())
    bigquery = _create_engine_for_sql_only(ehat_test_configuration, SqlEngine.BIGQUERY, BigQuerySqlPlanRenderer())
    numbers_of_percentiles = [
        [select.count("PERCENTILE_CONT(") for select in _create_sql(some_engine, query)[-1].split("SELECT")]
        for some_engine in (engine, redshift, bigquery)
    ]
    assert [[number for number in numbers if number] for numbers in numbers_of_percentiles] == [[3], [2, 1], [3]]
