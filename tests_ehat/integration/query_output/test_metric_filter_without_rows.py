"""Tests metric filters for entities that the metric has no rows for.

The tables in `_TABLES_SQL`. Order 4 has no tags, and order 5 has no customer. Customer `c2` has no
reviews, and customer `c3` has neither orders nor reviews. There is also a tag without an order.

    order  customer  amount  ordered_at  tags (name, weight, tagged_at)
    1      c1        10      2020-01-01  (gift, 1, 01-05) (gift, 3, 02-05) (gift, 5, 02-06)
    2      c1        20      2020-01-02  (gift, 1, 01-05) (sale, 5, 03-01)
    3      c2        40      2020-01-02  (sale, NULL, 01-06)
    4      c2        80      2020-01-03
    5      NULL      160     2020-01-03  (NULL, 1, 01-07)
"""

from __future__ import annotations

import datetime
import logging
import textwrap
from collections.abc import Iterator, Sequence
from string import Template
from typing import Optional, Tuple

import pytest

from ehat.dataflow.optimizer.dataflow_optimizer_factory import DataflowPlanOptimization
from ehat.engine.ehat_engine import EhatEngine, EhatQueryRequest
from ehat.protocols.sql_client import SqlClient
from ehat.sql.optimizer.optimization_levels import SqlOptimizationLevel
from ehat.sql.render.postgres import PostgresSQLSqlPlanRenderer
from ehat_semantic_interfaces.parsing.dir_to_model import parse_yaml_files_to_validation_ready_semantic_manifest
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from tests_ehat.fixtures.manifest_fixtures import EhatEngineTestFixture
from tests_ehat.integration.conftest import IntegrationTestHelpers

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.duckdb_only

_Row = Tuple[object, ...]

_TABLES_SQL = """
CREATE TABLE $schema.mfw_orders AS SELECT * FROM (VALUES
    (1, 'c1', 10, TIMESTAMP '2020-01-01'),
    (2, 'c1', 20, TIMESTAMP '2020-01-02'),
    (3, 'c2', 40, TIMESTAMP '2020-01-02'),
    (4, 'c2', 80, TIMESTAMP '2020-01-03'),
    (5, NULL, 160, TIMESTAMP '2020-01-03')
) AS t (order_id, customer_id, amount, ordered_at);
CREATE TABLE $schema.mfw_order_tags AS SELECT * FROM (VALUES
    (1, 1, 'gift', 1, TIMESTAMP '2020-01-05'),
    (2, 1, 'gift', 3, TIMESTAMP '2020-02-05'),
    (3, 1, 'gift', 5, TIMESTAMP '2020-02-06'),
    (4, 2, 'gift', 1, TIMESTAMP '2020-01-05'),
    (5, 2, 'sale', 5, TIMESTAMP '2020-03-01'),
    (6, 3, 'sale', NULL, TIMESTAMP '2020-01-06'),
    (7, 5, NULL, 1, TIMESTAMP '2020-01-07'),
    (8, NULL, 'gift', 9, TIMESTAMP '2020-01-05')
) AS t (tag_id, order_id, tag_name, weight, tagged_at);
CREATE TABLE $schema.mfw_customers AS SELECT * FROM (VALUES
    ('c1', TIMESTAMP '2020-01-01'), ('c2', TIMESTAMP '2020-01-01'), ('c3', TIMESTAMP '2020-01-01')
) AS t (customer_id, joined_at);
CREATE TABLE $schema.mfw_reviews AS SELECT * FROM (VALUES
    (1, 'c1', TIMESTAMP '2020-01-04')
) AS t (review_id, customer_id, reviewed_at);
"""

_MANIFEST_YAML = """
project_configuration:
  time_spines:
    - node_relation: {alias: mf_time_spine, schema_name: $schema}
      primary_column: {name: ds, time_granularity: day}
---
semantic_model:
  name: orders
  node_relation: {schema_name: $schema, alias: mfw_orders}
  defaults: {agg_time_dimension: ordered_at}
  entities:
    - {name: order, type: primary, expr: order_id}
    - {name: customer, type: foreign, expr: customer_id}
  measures:
    - {name: orders, expr: "1", agg: sum, create_metric: true}
    - {name: revenue, expr: amount, agg: sum, create_metric: true}
  dimensions:
    - {name: ordered_at, type: time, type_params: {time_granularity: day}}
---
semantic_model:
  name: order_tags
  node_relation: {schema_name: $schema, alias: mfw_order_tags}
  defaults: {agg_time_dimension: tagged_at}
  entities:
    - {name: tag, type: primary, expr: tag_id}
    - {name: order, type: foreign, expr: order_id}
  measures:
    - {name: tag_count, expr: "1", agg: sum, create_metric: true}
    - {name: tag_rows, expr: tag_id, agg: count, create_metric: true}
    - {name: tag_names, expr: tag_name, agg: count_distinct, create_metric: true}
    - {name: gift_tags, expr: "CASE WHEN tag_name = 'gift' THEN 1 ELSE 0 END", agg: sum, create_metric: true}
    - {name: total_weight, expr: weight, agg: sum, create_metric: true}
    - {name: average_weight, expr: weight, agg: average, create_metric: true}
    - {name: lowest_weight, expr: weight, agg: min, create_metric: true}
    - {name: highest_weight, expr: weight, agg: max, create_metric: true}
    - {name: median_weight, expr: weight, agg: median, create_metric: true}
    - {name: weight_deviation, expr: weight, agg: stddev, create_metric: true}
  dimensions:
    - {name: tag_name, type: categorical}
    - {name: tagged_at, type: time, type_params: {time_granularity: day}}
---
semantic_model:
  name: customers
  node_relation: {schema_name: $schema, alias: mfw_customers}
  defaults: {agg_time_dimension: joined_at}
  entities:
    - {name: customer, type: primary, expr: customer_id}
  measures:
    - {name: customers, expr: "1", agg: sum, create_metric: true}
  dimensions:
    - {name: joined_at, type: time, type_params: {time_granularity: day}}
---
semantic_model:
  name: reviews
  node_relation: {schema_name: $schema, alias: mfw_reviews}
  defaults: {agg_time_dimension: reviewed_at}
  entities:
    - {name: review, type: primary, expr: review_id}
    - {name: customer, type: foreign, expr: customer_id}
  measures:
    - {name: reviews, expr: "1", agg: sum, create_metric: true}
  dimensions:
    - {name: reviewed_at, type: time, type_params: {time_granularity: day}}
---
metric:
  name: tag_count_or_5
  type: simple
  type_params: {measure: {name: tag_count, fill_nulls_with: 5}}
---
metric:
  name: average_weight_or_0
  type: simple
  type_params: {measure: {name: average_weight, fill_nulls_with: 0}}
---
metric:
  name: total_weight_or_5
  type: simple
  type_params: {measure: {name: total_weight, fill_nulls_with: 5}}
---
metric:
  name: weight_to_date
  type: cumulative
  type_params: {measure: total_weight}
---
metric:
  name: weight_to_date_or_5
  type: cumulative
  type_params: {measure: {name: total_weight, fill_nulls_with: 5}}
---
metric:
  name: gift_tag_count
  type: simple
  type_params: {measure: tag_count}
  filter: "{{ Dimension('tag__tag_name') }} = 'gift'"
---
metric:
  name: weight_per_tag
  type: ratio
  type_params: {numerator: {name: total_weight}, denominator: {name: tag_count}}
---
metric:
  name: twice_the_tags
  type: derived
  type_params: {expr: 2 * tag_count, metrics: [{name: tag_count}]}
---
metric:
  name: twice_the_weight_or_7
  type: derived
  type_params: {expr: 2 * total_weight, fill_nulls_with: 7, metrics: [{name: total_weight}]}
---
metric:
  name: weight_per_tag_or_7
  type: ratio
  type_params: {numerator: {name: total_weight}, denominator: {name: tag_count}, fill_nulls_with: 7}
---
metric:
  name: tags_to_date
  type: cumulative
  type_params: {measure: tag_count}
---
metric:
  name: tags_to_date_or_5
  type: cumulative
  type_params: {measure: {name: tag_count, fill_nulls_with: 5}}
---
metric:
  name: average_weight_to_date
  type: cumulative
  type_params: {measure: average_weight}
---
metric:
  name: reviewed_orders
  type: conversion
  type_params:
    conversion_type_params:
      {base_measure: orders, conversion_measure: reviews, entity: customer, calculation: conversions, window: 7 days}
---
metric:
  name: review_rate
  type: conversion
  type_params:
    conversion_type_params: {base_measure: orders, conversion_measure: reviews, entity: customer, window: 7 days}
---
metric:
  name: revenue_of_rarely_tagged_orders
  type: simple
  type_params: {measure: revenue}
  filter: "{{ Metric('tag_count', ['order']) }} < 3"
"""


@pytest.fixture
def engine(it_helpers: IntegrationTestHelpers) -> Iterator[EhatEngine]:
    """An engine for the orders and tags in the description of this file."""
    schema = it_helpers.source_schema

    def drop_tables() -> None:
        for table_name in ("orders", "order_tags", "customers", "reviews"):
            it_helpers.sql_client.execute(f"DROP TABLE IF EXISTS {schema}.mfw_{table_name}")

    drop_tables()
    # `_check_rows` runs queries for PostgreSQL, and this is the only function in them that DuckDB doesn't have.
    it_helpers.sql_client.execute("CREATE OR REPLACE MACRO make_interval(days := 0) AS to_days(CAST(days AS INTEGER))")
    for statement in Template(_TABLES_SQL).substitute(schema=schema).strip().split(";")[:-1]:
        it_helpers.sql_client.execute(statement)
    manifest = parse_yaml_files_to_validation_ready_semantic_manifest(
        [
            YamlConfigFile(
                filepath="metric_filter_without_rows.yaml",
                contents=Template(textwrap.dedent(_MANIFEST_YAML)).substitute(schema=schema),
            )
        ]
    ).semantic_manifest
    yield EhatEngineTestFixture.from_parameters(it_helpers.sql_client, manifest).ehat_engine
    drop_tables()
    it_helpers.sql_client.execute("DROP MACRO make_interval")


def _check_rows(
    engine: EhatEngine,
    sql_client: SqlClient,
    metric_names: Sequence[str],
    where: Sequence[str],
    expected_rows: Sequence[_Row],
    group_by_names: Sequence[str] = (),
    day: Optional[datetime.datetime] = None,
) -> None:
    """Check the result with and without optimizers, for DuckDB and for PostgreSQL. DuckDB can run both."""
    for level, optimizations in (
        (SqlOptimizationLevel.O0, frozenset[DataflowPlanOptimization]()),
        (SqlOptimizationLevel.O5, DataflowPlanOptimization.all_optimizations()),
    ):
        result = engine.explain(
            EhatQueryRequest.create(
                metric_names=metric_names,
                group_by_names=group_by_names,
                where_constraints=where,
                time_constraint_start=day,
                time_constraint_end=day,
                sql_optimization_level=level,
                dataflow_plan_optimizations=optimizations,
            )
        )
        sql_plan = result.convert_to_sql_plan_result.sql_plan
        for sql in (result.sql_statement.sql, PostgresSQLSqlPlanRenderer().render_sql_plan(sql_plan).sql):
            rows = sql_client.query(sql).rows
            if sorted(rows, key=str) != sorted(expected_rows, key=str):
                pytest.fail(f"With {level}, expected {expected_rows}, got {rows} from\n{sql}")


@pytest.mark.parametrize(
    "metric_name, comparison, expected_revenue",
    (
        # Order 4 has 0 tags, and order 1 has 3.
        ("tag_count", "< 3", 300),
        ("tag_count", "= 0", 80),
        ("tag_count", ">= 3", 10),
        ("tag_count", "IS NULL", None),
        ("tag_rows", "< 3", 300),
        ("tag_rows", "= 0", 80),
        # The tag of order 5 has no name.
        ("tag_names", "= 0", 240),
        ("gift_tags", "= 0", 280),
        # Orders 3 and 5 have other tags.
        ("gift_tag_count", "< 1", 280),
        ("gift_tag_count", "= 1", 20),
        # Order 3 has a tag, but its weight is unknown, so the total is too.
        ("total_weight", "= 0", 80),
        ("total_weight", "IS NULL", 40),
        ("total_weight", "< 4", 240),
        ("weight_to_date", "= 0", 80),
        ("weight_to_date", "IS NULL", 40),
        # There is no lowest or average weight without tags.
        ("average_weight", "< 2", 160),
        ("average_weight", "IS NULL", 120),
        ("lowest_weight", "IS NULL", 120),
        ("highest_weight", "IS NULL", 120),
        ("median_weight", "IS NULL", 120),
        # Order 5 has one tag with a weight, and the weights of order 1 are 1, 3 and 5.
        ("weight_deviation", "IS NULL", 280),
        ("weight_deviation", "= 2", 10),
        # The value in the definition of the metric.
        ("tag_count_or_5", "= 5", 80),
        ("tag_count_or_5", "< 3", 220),
        ("average_weight_or_0", "= 0", 120),
        ("total_weight_or_5", "= 5", 120),
        ("total_weight_or_5", "IS NULL", None),
        ("weight_to_date_or_5", "= 5", 120),
        # A formula has no value without its inputs.
        ("weight_per_tag", "IS NULL", 120),
        ("twice_the_tags", "IS NULL", 80),
        # The total to date of a count is a count.
        ("tags_to_date", "= 0", 80),
        ("tags_to_date", "< 3", 300),
        ("tags_to_date_or_5", "= 5", 80),
        ("average_weight_to_date", "IS NULL", 120),
    ),
)
def test_order_without_tags(  # noqa: D103
    engine: EhatEngine,
    it_helpers: IntegrationTestHelpers,
    metric_name: str,
    comparison: str,
    expected_revenue: Optional[int],
) -> None:
    where = f"{{{{ Metric('{metric_name}', ['order']) }}}} {comparison}"
    _check_rows(engine, it_helpers.sql_client, ("revenue",), (where,), ((expected_revenue,),))


@pytest.mark.parametrize(
    "where, expected_revenue",
    (
        # Customer `c2` has no reviews. There is no customer to count reviews for in the case of order 5.
        ("{{ Metric('reviews', ['customer']) }} = 0", 120),
        ("{{ Metric('reviews', ['customer']) }} IS NULL", 160),
        ("{{ Metric('orders', ['customer']) }} < 3", 150),
        # The number of orders followed by a review, and their share.
        ("{{ Metric('reviewed_orders', ['customer']) }} = 0", 120),
        ("{{ Metric('review_rate', ['customer']) }} > 0", 30),
        ("{{ Metric('review_rate', ['customer']) }} IS NULL", 280),
        # Customer `c2` has orders, but the weight of the only tag is unknown. Order 5 has no customer.
        ("{{ Metric('total_weight', ['order__customer']) }} IS NULL", 280),
        # Orders 3 and 5 have tags, but no gift tag.
        ("{{ Metric('gift_tag_count', ['order']) }} = 0 AND {{ Metric('tag_count', ['order']) }} >= 1", 200),
        # A metric that is used twice, and two metrics in one formula.
        ("{{ Metric('tag_count', ['order']) }} = 0 OR {{ Metric('tag_count', ['order']) }} >= 3", 90),
        ("{{ Metric('tag_count', ['order']) }} + {{ Metric('reviews', ['customer']) }} = 1", 40),
    ),
)
def test_order_without_customer(  # noqa: D103
    engine: EhatEngine, it_helpers: IntegrationTestHelpers, where: str, expected_revenue: Optional[int]
) -> None:
    _check_rows(engine, it_helpers.sql_client, ("revenue",), (where,), ((expected_revenue,),))


@pytest.mark.parametrize(
    "metric_name, values",
    (
        # The values for the orders 1, 2, 3 and 5, and for the tag without an order. Order 4 has no tags.
        ("twice_the_weight_or_7", (18, 12, None, 2, 18)),
        ("weight_per_tag_or_7", (3, 3, None, 1, 9)),
    ),
)
def test_fill_value_of_formula(
    engine: EhatEngine, it_helpers: IntegrationTestHelpers, metric_name: str, values: Sequence[Optional[int]]
) -> None:
    """A filter sees the same value as a query, and the fill value is for an order without any tags.

    The weight of the tag of order 3 is unknown. A formula doesn't fill the values that its inputs don't have.
    """
    sql_client = it_helpers.sql_client
    rows = tuple(zip((1, 2, 3, 5, None), values))
    _check_rows(engine, sql_client, (metric_name,), (), rows, ("order",))
    for comparison, revenue in (("IS NULL", 40), ("= 7", 80)):
        where = f"{{{{ Metric('{metric_name}', ['order']) }}}} {comparison}"
        _check_rows(engine, sql_client, ("revenue",), (where,), ((revenue,),))


def test_other_queries(engine: EhatEngine, it_helpers: IntegrationTestHelpers) -> None:
    """Tests a filter in a metric's definition, with groups, on one day, with a join in the filter, and without metrics."""
    sql_client = it_helpers.sql_client
    few_tags = "{{ Metric('tag_count', ['order']) }} < 3"
    _check_rows(engine, sql_client, ("revenue_of_rarely_tagged_orders", "revenue"), (), ((300, 310),))
    _check_rows(engine, sql_client, ("revenue",), (few_tags,), (("c1", 20), ("c2", 120), (None, 160)), ("customer",))
    _check_rows(engine, sql_client, ("revenue",), (few_tags,), ((240,),), (), datetime.datetime(2020, 1, 3))
    # Only `c3`. The tags are counted for the customer of each tag's order.
    _check_rows(engine, sql_client, ("customers",), ("{{ Metric('tag_count', ['order__customer']) }} = 0",), ((1,),))
    # Without metrics, the order of a tag is listed as well. One tag has no order, and it's counted in the row without an
    # order, as in any other group-by. That was so before missing rows became 0.
    _check_rows(engine, sql_client, (), (few_tags,), ((2,), (3,), (4,), (5,), (None,)), ("order",))
    # The weight of that tag is 9, and an order that isn't there has no weight of 0.
    for comparison, orders in ((">= 9", (1, None)), ("= 0", (4,)), ("IS NULL", (3,))):
        where = f"{{{{ Metric('total_weight', ['order']) }}}} {comparison}"
        _check_rows(engine, sql_client, (), (where,), tuple((order,) for order in orders), ("order",))
