"""Tests `EhatCompiler.map_affected_buckets()` by changing rows in DuckDB and comparing the results of the query."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import datetime

import duckdb
import pytest

from ehat import AffectedBucketsResult, ChangedDates, DateRange, EhatCompiler
from ehat_semantic_interfaces.parsing.dir_to_model import parse_yaml_files_to_validation_ready_semantic_manifest
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.duckdb_only

_ORDERS = ChangedDates("shop.orders", "ordered_at", ("2024-01-30", "2024-03-05"))
_CHANGE_ORDERS = """
    UPDATE shop.orders SET amount = amount * 2, cost = cost + 1
    WHERE ordered_at IN (TIMESTAMP '2024-01-30', TIMESTAMP '2024-03-05')
"""


_TAG_TABLES = """
    CREATE SCHEMA shop;
    CREATE TABLE shop.days AS
        SELECT ds FROM range(TIMESTAMP '2024-01-01', TIMESTAMP '2024-03-01', INTERVAL 1 DAY) AS days(ds);
    CREATE TABLE shop.orders (order_id INT, buyer_id INT, first_order_id INT, channel TEXT, ordered_at TIMESTAMP, amount INT);
    INSERT INTO shop.orders VALUES
        (1, 1, 1, 'web', TIMESTAMP '2024-01-05', 10), (2, 2, NULL, 'web', TIMESTAMP '2024-01-06', 20);
    CREATE TABLE shop.buyers AS SELECT UNNEST([1, 2, 3]) AS buyer_id, TIMESTAMP '2024-01-05' AS signed_up_at;
    CREATE TABLE shop.tags (tag_id INT, order_id INT, tag_name TEXT, tagged_at TIMESTAMP);
    INSERT INTO shop.tags VALUES (1, 1, 'sale', TIMESTAMP '2024-01-05'), (2, 2, 'gift', TIMESTAMP '2024-01-06');
"""
_IS_GIFT = "EXISTS(order__tags WHERE tag_name = 'gift')"
# All saved queries are by day.
_TAG_YAML = f"""
project_configuration:
  time_spines:
    - node_relation: {{schema_name: shop, alias: days}}
      primary_column: {{name: ds, time_granularity: day}}
---
semantic_model:
  name: orders
  node_relation: {{schema_name: shop, alias: orders}}
  defaults: {{agg_time_dimension: ordered_at}}
  entities:
    - {{name: order, type: primary, expr: order_id}}
    - {{name: buyer, type: foreign, expr: buyer_id}}
    - {{name: order, role: first_order, type: foreign, expr: first_order_id, related_name: later_orders}}
  measures:
    - {{name: first_ordered, agg: min, expr: ordered_at}}
    - {{name: store_orders, agg: any, expr: channel = 'store'}}
    - {{name: latest_channel, agg: max_by, expr: channel, agg_params: {{order_by: ordered_at}}}}
    - {{name: mean_amount, agg: average, expr: amount}}
    - {{name: middle_amount, agg: median, expr: amount}}
  dimensions:
    - {{name: ordered_at, type: time, type_params: {{time_granularity: day}}}}
    - {{name: channel, type: categorical}}
    - name: first_order_at
      type: time
      type_params: {{time_granularity: day}}
      measure: first_ordered
      entity: buyer
    - name: has_store_order
      type: categorical
      measure: store_orders
      entity: buyer
    - name: last_channel
      type: categorical
      measure: latest_channel
      entity: buyer
    - {{name: average_amount, type: categorical, measure: mean_amount, entity: buyer}}
    - {{name: median_amount, type: categorical, measure: middle_amount, entity: buyer}}
---
semantic_model:
  name: tags
  node_relation: {{schema_name: shop, alias: tags}}
  defaults: {{agg_time_dimension: tagged_at}}
  entities:
    - {{name: tag, type: primary, expr: tag_id}}
    - {{name: order, type: foreign, expr: order_id}}
  measures:
    - {{name: gift_tags, agg: any, expr: tag_name = 'gift'}}
  dimensions:
    - {{name: tag_name, type: categorical}}
    - {{name: is_gift, type: categorical, measure: gift_tags, entity: order}}
    - {{name: tagged_at, type: time, type_params: {{time_granularity: day}}}}
---
semantic_model:
  name: buyers
  node_relation: {{schema_name: shop, alias: buyers}}
  defaults: {{agg_time_dimension: signed_up_at}}
  entities: [{{name: buyer, type: primary, expr: buyer_id}}]
  dimensions: [{{name: signed_up_at, type: time, type_params: {{time_granularity: day}}}}]
---
metric:
  name: tag_count
  type: simple
  type_params: {{expr: tag_id, metric_aggregation_params: {{semantic_model: tags, agg: count}}}}
---
metric:
  name: signups
  type: simple
  type_params: {{expr: buyer_id, metric_aggregation_params: {{semantic_model: buyers, agg: count}}}}
---
metric:
  name: revenue
  type: simple
  type_params: {{expr: amount, metric_aggregation_params: {{semantic_model: orders, agg: sum}}}}
---
metric:
  name: gift_revenue
  type: simple
  type_params: {{expr: amount, metric_aggregation_params: {{semantic_model: orders, agg: sum}}}}
  filter: "{_IS_GIFT}"
---
metric:
  name: revenue_of_gift_orders
  type: simple
  type_params: {{expr: amount, metric_aggregation_params: {{semantic_model: orders, agg: sum}}}}
  filter: "{{{{ Dimension('order__is_gift') }}}}"
---
saved_query:
  name: no_gift
  query_params: {{metrics: [revenue, tag_count], group_by: ["TimeDimension('metric_time', 'day')"]}}
---
saved_query:
  name: gift_dimension
  query_params:
    metrics: [revenue, tag_count]
    group_by: ["TimeDimension('metric_time', 'day')", "Dimension('order__is_gift')"]
---
saved_query:
  name: gift_filter
  query_params:
    metrics: [revenue, tag_count]
    group_by: ["TimeDimension('metric_time', 'day')"]
    where: ["{_IS_GIFT}"]
---
saved_query:
  name: gift_dimension_in_filter
  query_params:
    metrics: [revenue, tag_count]
    group_by: ["TimeDimension('metric_time', 'day')"]
    where: ["{{{{ Dimension('order__is_gift') }}}}"]
---
saved_query:
  name: gift_metric
  query_params: {{metrics: [gift_revenue, tag_count], group_by: ["TimeDimension('metric_time', 'day')"]}}
---
saved_query:
  name: gift_dimension_in_metric
  query_params:
    metrics: [revenue_of_gift_orders, tag_count]
    group_by: ["TimeDimension('metric_time', 'day')"]
---
saved_query:
  name: first_order_day
  query_params:
    metrics: [revenue]
    group_by: ["TimeDimension('metric_time', 'day')", "TimeDimension('buyer__first_order_at', 'day')"]
---
saved_query:
  name: signups_by_first_order_month
  query_params:
    metrics: [revenue, signups]
    group_by: ["TimeDimension('metric_time', 'day')", "TimeDimension('buyer__first_order_at', 'month')"]
---
saved_query:
  name: store_order_dimension
  query_params:
    metrics: [revenue]
    group_by: ["TimeDimension('metric_time', 'day')", "Dimension('buyer__has_store_order')"]
---
saved_query:
  name: last_channel
  query_params:
    metrics: [revenue]
    group_by: ["TimeDimension('metric_time', 'day')", "Dimension('buyer__last_channel')"]
---
saved_query:
  name: average_amount
  query_params:
    metrics: [revenue]
    group_by: ["TimeDimension('metric_time', 'day')", "Dimension('buyer__average_amount')"]
---
saved_query:
  name: median_amount
  query_params:
    metrics: [revenue]
    group_by: ["TimeDimension('metric_time', 'day')", "Dimension('buyer__median_amount')"]
---
saved_query:
  name: each_later_order
  query_params:
    metrics: [revenue]
    group_by: ["TimeDimension('metric_time', 'day')", "EACH(order__later_orders.channel)"]
---
saved_query:
  name: gift_of_each_later_order
  query_params:
    metrics: [revenue, tag_count]
    group_by: ["TimeDimension('metric_time', 'day')", "EACH(order__later_orders.is_gift)"]
"""


def _changed_days(database: duckdb.DuckDBPyConnection, sql: str, change_sql: str) -> tuple[str, ...]:
    """Run a change and return the days with different results."""
    before = set(database.execute(sql).fetchall())
    database.execute(change_sql)
    changed_rows = before.symmetric_difference(database.execute(sql).fetchall())
    days: set[datetime] = {row[0] for row in changed_rows}
    return tuple(day.date().isoformat() for day in sorted(days))


def _contains(ranges: Sequence[DateRange], day: str) -> bool:
    # ISO dates sort like dates.
    return any(day_range.start <= day < day_range.end for day_range in ranges)


@pytest.mark.parametrize(
    "metric_name, expected_ranges",
    (
        ("revenue", (("2024-01-30", "2024-01-31"), ("2024-03-05", "2024-03-06"))),
        ("margin", (("2024-01-30", "2024-01-31"), ("2024-03-05", "2024-03-06"))),
        # Each day is also compared to the one a week later.
        (
            "revenue_growth",
            (
                ("2024-01-30", "2024-01-31"),
                ("2024-02-06", "2024-02-07"),
                ("2024-03-05", "2024-03-06"),
                ("2024-03-12", "2024-03-13"),
            ),
        ),
        ("revenue_last_3_days", (("2024-01-30", "2024-02-02"), ("2024-03-05", "2024-03-08"))),
        # Until the end of the month.
        ("revenue_month_to_date", (("2024-01-30", "2024-02-01"), ("2024-03-05", "2024-04-01"))),
    ),
)
def test_affected_days(
    shop_compiler: EhatCompiler,
    shop_database: duckdb.DuckDBPyConnection,
    metric_name: str,
    expected_ranges: Sequence[tuple[str, str]],
) -> None:
    """All days with a different result are in the ranges, and the ranges aren't larger than they need to be."""
    saved_query = f"daily_{metric_name}"
    result = shop_compiler.map_affected_buckets(saved_query, (_ORDERS,))
    assert result == AffectedBucketsResult(
        full_rebuild_required=False, ranges=tuple(DateRange(*item) for item in expected_ranges)
    )
    sql = shop_compiler.compile(saved_query=saved_query).sql
    changed_days = _changed_days(shop_database, sql, _CHANGE_ORDERS)
    assert changed_days
    assert all(_contains(result.ranges, day) for day in changed_days)
    for day_range in result.ranges:
        assert any(_contains((day_range,), day) for day in changed_days)
        assert day_range.start in changed_days

    # Negative control: without the last range, a changed day is missed.
    assert not all(_contains(result.ranges[:-1], day) for day in changed_days)


def test_conversion(shop_compiler: EhatCompiler, shop_database: duckdb.DuckDBPyConnection) -> None:
    """A signup changes the rate of a day before it, so either the range has that day or everything is rebuilt."""
    change = ChangedDates("shop.signups", "signed_up_at", ("2024-02-10",))
    result = shop_compiler.map_affected_buckets("daily_signup_rate", (change,))
    changed_days = _changed_days(
        shop_database,
        shop_compiler.compile(saved_query="daily_signup_rate").sql,
        "DELETE FROM shop.signups WHERE signed_up_at = TIMESTAMP '2024-02-10'",
    )
    assert changed_days == ("2024-02-08",)
    assert result.full_rebuild_required or _contains(result.ranges, "2024-02-08")


def test_full_rebuild(shop_compiler: EhatCompiler) -> None:
    """A change that can't be mapped to days requires a full rebuild."""
    for saved_query, change in (
        # Has a limit and the total of a metric.
        ("big_sellers", _ORDERS),
        # Not a table of the query, and a column that's not the date of the metric.
        ("daily_revenue", ChangedDates("shop.unknown", "ordered_at", ("2024-01-30",))),
        ("daily_revenue", ChangedDates("shop.orders", "loaded_at", ("2024-01-30",))),
    ):
        result = shop_compiler.map_affected_buckets(saved_query, (change,))
        assert result.full_rebuild_required, change
        assert result.ranges == ()
        assert result.reason


_ADDED_TAG = (
    ChangedDates("shop.tags", "tagged_at", ("2024-02-20",)),
    "INSERT INTO shop.tags VALUES (3, 1, 'gift', TIMESTAMP '2024-02-20')",
)
_ADDED_ORDER = (
    ChangedDates("shop.orders", "ordered_at", ("2024-02-20",)),
    "INSERT INTO shop.orders VALUES (3, 1, 1, 'store', TIMESTAMP '2024-02-20', 40)",
)
_EARLIER_ORDER = (
    ChangedDates("shop.orders", "ordered_at", ("2024-01-02",)),
    "INSERT INTO shop.orders VALUES (3, 1, NULL, 'web', TIMESTAMP '2024-01-02', 40)",
)
# Buyer 3 signed up in January and had no orders.
_FIRST_ORDER = (
    ChangedDates("shop.orders", "ordered_at", ("2024-02-20",)),
    "INSERT INTO shop.orders VALUES (3, 3, NULL, 'web', TIMESTAMP '2024-02-20', 40)",
)


@pytest.mark.parametrize(
    "saved_query, change, change_sql, is_mapped",
    (
        ("gift_dimension", *_ADDED_TAG, False),
        ("gift_filter", *_ADDED_TAG, False),
        ("gift_dimension_in_filter", *_ADDED_TAG, False),
        ("gift_metric", *_ADDED_TAG, False),
        ("gift_dimension_in_metric", *_ADDED_TAG, False),
        ("each_later_order", *_ADDED_ORDER, False),
        # A field of the orders is calculated from the tags.
        ("gift_of_each_later_order", *_ADDED_TAG, False),
        # The dimensions are calculated from the same table as the metric.
        ("store_order_dimension", *_ADDED_ORDER, False),
        ("last_channel", *_ADDED_ORDER, False),
        ("average_amount", *_ADDED_ORDER, False),
        ("median_amount", *_ADDED_ORDER, False),
        ("first_order_day", *_EARLIER_ORDER, False),
        ("signups_by_first_order_month", *_FIRST_ORDER, False),
        # Without any of these, only the day of the new row changes.
        ("no_gift", *_ADDED_TAG, True),
        ("no_gift", *_ADDED_ORDER, True),
    ),
)
def test_rows_of_other_dates(saved_query: str, change: ChangedDates, change_sql: str, is_mapped: bool) -> None:
    """A new tag or order can change other days if an `EXISTS`, `EACH` or `measure` reads the table.

    The table also has a metric of the query, so its dates could be mapped to days otherwise.
    """
    manifest = parse_yaml_files_to_validation_ready_semantic_manifest(
        [YamlConfigFile(filepath="tags.yaml", contents=_TAG_YAML)], apply_transformations=False
    ).semantic_manifest
    compiler = EhatCompiler(manifest, "duckdb")
    with duckdb.connect() as database:
        database.execute(_TAG_TABLES)
        changed_days = _changed_days(database, compiler.compile(saved_query=saved_query).sql, change_sql)
    assert ("2024-01-05" in changed_days) == (not is_mapped)

    result = compiler.map_affected_buckets(saved_query, (change,))
    if is_mapped:
        assert changed_days == ("2024-02-20",)
        assert result.ranges == (DateRange("2024-02-20", "2024-02-21"),)
    else:
        assert result.full_rebuild_required


def test_relation_with_dialect(shop_compiler: EhatCompiler) -> None:
    """The names of relations can have the dialect as a prefix."""
    change = ChangedDates("duckdb:shop.orders", "ordered_at", _ORDERS.dates)
    assert shop_compiler.map_affected_buckets("daily_revenue", (change,)) == shop_compiler.map_affected_buckets(
        "daily_revenue", (_ORDERS,)
    )
