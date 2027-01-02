"""Tests each way to calculate a dimension from many rows, such as the latest status of an order or the number of tags.

The results are compared with other SQL for the same rows, which has a subquery for each value and runs on DuckDB.
"""

from __future__ import annotations

import datetime
import logging
import re
from collections.abc import Iterator, Mapping, Sequence
from decimal import Decimal

import duckdb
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
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.parsing.dir_to_model import parse_yaml_files_to_validation_ready_semantic_manifest
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from tests_ehat.fixtures.manifest_fixtures import EhatEngineTestFixture
from tests_ehat.fixtures.sql_clients.ddl_sql_client import SqlClientWithDDLMethods
from tests_ehat.integration.query_output.test_aggregated_dimensions import fail_if_an_optimizer_fails  # noqa: F401

logger = logging.getLogger(__name__)


def _time(month: int, day: int, hour: int = 0) -> datetime.datetime:
    return datetime.datetime(2020, month, day, hour)


# The column names and the rows of each table.
_TABLES: Mapping[str, tuple[Sequence[str], Sequence[tuple[InputCellValue, ...]]]] = {
    # Customer 1 referred 2 and 3. The one who referred customer 4 isn't in the table.
    "customers": (
        ("customer_id", "region", "referrer_id"),
        ((1, "eu", None), (2, "us", 1), (3, "us", 1), (4, "us", 9)),
    ),
    # Order 4 has no customer, and customer 4 has no orders.
    "orders": (
        ("order_id", "customer_id", "payer_id", "amount", "ordered_at"),
        (
            (1, 1, 1, 10, _time(1, 5)),
            (2, 1, 2, 20, _time(2, 5)),
            (3, 2, 2, 40, _time(2, 6)),
            (4, None, None, 80, _time(4, 7)),
            (5, 3, 1, 160, _time(5, 8)),
        ),
    ),
    # Order 1 has two gift tags. Order 3 has only tags without a name, and order 4 has none. Order 77 is only in the tags, and
    # order 9 is only in the tags and the items.
    "tags": (
        ("tag_id", "order_id", "tag_name", "weight"),
        (
            (1, 1, "gift", 1),
            (2, 1, "gift", 2),
            (3, 1, "sale", None),
            (4, 2, "sale", 4),
            (5, 3, None, None),
            (6, None, "gift", 16),
            (7, 5, "gift", 32),
            (8, 5, None, 64),
            (9, 77, "gift", 1),
            (10, 9, "gift", 8),
        ),
    ),
    # Order 1 has two shipments on the same day, and order 2 has two at the same time. Shipment 15 has no time, and the
    # latest one of order 5 has no status.
    "shipments": (
        ("shipment_id", "order_id", "status", "shipped_at"),
        (
            (11, 1, "delivered", _time(1, 5, 17)),
            (12, 1, "lost", _time(1, 5, 9)),
            (13, 2, "delivered", _time(2, 6)),
            (14, 2, "lost", _time(2, 6)),
            (15, 3, "pending", None),
            (16, 3, "delivered", _time(2, 7)),
            (17, None, "lost", _time(2, 8)),
            (18, 5, "delivered", _time(5, 9)),
            (19, 5, None, _time(5, 10)),
        ),
    ),
    # Item 3 has no order, and the order of item 4 isn't in the table.
    "items": (
        ("item_id", "order_id", "product_id", "sold_at"),
        (
            (1, 1, 1, _time(1, 5)),
            (2, 1, 2, _time(1, 5)),
            (3, None, 1, _time(1, 6)),
            (4, 9, 1, _time(2, 6)),
            (5, 4, 2, None),
        ),
    ),
    # Each return has the order of its item, and the order that replaces it.
    "returns": (
        ("return_id", "item_id", "replacement_order_id", "returned_at"),
        ((1, 1, 2, _time(3, 1)), (2, 4, 1, _time(3, 1)), (3, 3, 3, _time(3, 2)), (4, 2, None, _time(3, 2))),
    ),
    # Order 1 has an even number of scores and order 2 an odd one. Order 3 has only scores without a number, and order 4 has none.
    "scores": (
        ("score_id", "order_id", "score"),
        (
            (1, 1, 2),
            (2, 1, 1),
            (3, 2, 6),
            (4, 2, 1),
            (5, 2, None),
            (6, 2, 2),
            (7, 3, None),
            (8, 3, None),
            (9, 5, 4),
            (10, 5, 1),
            (11, 5, 9),
            (12, 5, 2),
            (13, None, 100),
            (14, 9, 7),
        ),
    ),
    # Another table with a row for an order, but not for all of them.
    "order_notes": (("order_id", "note"), ((1, "late"), (4, "early"))),
    "products": (("product_id", "product_name"), ((1, "book"), (2, "lamp"), (3, "desk"))),
}

_YAML = """
project_configuration:
  time_spines:
    - node_relation: {schema_name: $schema, alias: mf_time_spine}
      primary_column: {name: ds, time_granularity: day}
---
semantic_model:
  name: customers
  node_relation: {schema_name: $schema, alias: eh_test_agg_customers}
  entities:
    - {name: customer, type: primary, expr: customer_id}
    - {name: customer, role: referrer, type: foreign, expr: referrer_id}
  measures:
    - {name: referrals, agg: count}
  dimensions:
    - {name: region, type: categorical}
    - {name: number_of_referrals, type: categorical, measure: referrals, entity: referrer}
---
semantic_model:
  name: orders
  node_relation: {schema_name: $schema, alias: eh_test_agg_orders}
  no_default_path_to: [referrer]
  defaults: {agg_time_dimension: ordered_at}
  entities:
    - {name: order, type: primary, expr: order_id}
    - {name: customer, type: foreign, expr: customer_id}
    - {name: customer, role: payer, type: foreign, expr: payer_id, related_name: paid_orders}
  measures:
    - {name: first_ordered, agg: min, expr: ordered_at}
    - {name: paid_amount, agg: sum, expr: amount}
    - {name: large_orders, agg: count, where: amount > 10}
    # Metrics use these too.
    - {name: paid_orders, agg: count}
    - {name: paid_orders_with_customer, agg: count, expr: customer_id}
    - {name: median_amount, agg: median, expr: amount}
  dimensions:
    - {name: ordered_at, type: time, type_params: {time_granularity: day}}
    - name: first_order_at
      type: time
      type_params: {time_granularity: day}
      measure: first_ordered
      entity: customer
    - {name: amount_paid, type: categorical, measure: paid_amount, entity: payer}
    - {name: number_of_payments, type: categorical, measure: paid_orders, entity: payer}
    - {name: number_of_payments_with_customer, type: categorical, measure: paid_orders_with_customer, entity: payer}
    - {name: median_payment, type: categorical, measure: median_amount, entity: payer}
    # The same name as for an order.
    - {name: number_of_items, type: categorical, measure: large_orders, entity: customer}
---
semantic_model:
  name: tags
  node_relation: {schema_name: $schema, alias: eh_test_agg_tags}
  entities:
    - {name: tag, type: primary, expr: tag_id}
    - {name: order, type: foreign, expr: order_id}
  measures:
    - {name: gift_tags, agg: any, expr: "tag_name = 'gift'"}
    # The `OR` has to stay together.
    - {name: light_tags, agg: any, expr: weight = 1 OR weight = 4, where: tag_name = 'gift' OR tag_name = 'sale'}
    - {name: all_tags, agg: count}
    # False or NULL for the tags that aren't a gift.
    - {name: gift_count, agg: count, where: tag_name = 'gift'}
    - {name: named_tags, agg: count, expr: tag_name}
    - {name: tag_names, agg: count_distinct, expr: tag_name}
    - {name: weight_sum, agg: sum, expr: weight}
    - {name: min_weight, agg: min, expr: weight}
    - {name: max_weight, agg: max, expr: weight * 2}
  dimensions:
    - {name: tag_name, type: categorical}
    - {name: is_gift, type: categorical, measure: gift_tags, entity: order}
    - name: has_light_tag
      type: categorical
      measure: light_tags
      entity: order
    - {name: number_of_tags, type: categorical, measure: all_tags, entity: order}
    - {name: number_of_gifts, type: categorical, measure: gift_count, entity: order}
    - {name: number_of_named_tags, type: categorical, measure: named_tags, entity: order}
    - {name: number_of_names, type: categorical, measure: tag_names, entity: order}
    - {name: total_weight, type: categorical, measure: weight_sum, entity: order}
    - {name: lowest_weight, type: categorical, measure: min_weight, entity: order}
    - {name: highest_weight, type: categorical, measure: max_weight, entity: order}
---
semantic_model:
  name: scores
  node_relation: {schema_name: $schema, alias: eh_test_agg_scores}
  entities:
    - {name: score, type: primary, expr: score_id}
    - {name: order, type: foreign, expr: order_id}
  measures:
    - {name: mean_score, agg: average, expr: score}
    - {name: middle_score, agg: median, expr: score}
    - {name: upper_score, agg: percentile, expr: score, agg_params: {percentile: 0.75}}
    # DECIMAL columns without decimals. DuckDB gives a percentile the type of the column.
    - {name: mean_decimal, agg: average, expr: "score * CAST(1 AS DECIMAL(10, 0))"}
    - {name: middle_decimal, agg: median, expr: "score * CAST(1 AS DECIMAL(10, 0))"}
    # The `OR` has to stay together. Order 1 has no such scores.
    - {name: mean_high_score, agg: average, expr: score, where: score = 6 OR score = 9}
    - {name: lower_high_score, agg: percentile, expr: score, where: score = 4 OR score >= 6, agg_params: {percentile: 0.25}}
  dimensions:
    - {name: average_score, type: categorical, measure: mean_score, entity: order}
    - {name: median_score, type: categorical, measure: middle_score, entity: order}
    - {name: p75_score, type: categorical, measure: upper_score, entity: order}
    - name: average_decimal
      type: categorical
      measure: mean_decimal
      entity: order
    - name: median_decimal
      type: categorical
      measure: middle_decimal
      entity: order
    - name: average_high_score
      type: categorical
      measure: mean_high_score
      entity: order
    - name: p25_high_score
      type: categorical
      measure: lower_high_score
      entity: order
---
semantic_model:
  name: shipments
  node_relation: {schema_name: $schema, alias: eh_test_agg_shipments}
  entities:
    - {name: shipment, type: primary, expr: shipment_id}
    - {name: order, type: foreign, expr: order_id}
  measures:
    - {name: last_status, agg: max_by, expr: status, agg_params: {order_by: shipped_at}}
    - {name: earliest_status, agg: min_by, expr: status, agg_params: {order_by: shipped_at}}
    - {name: last_known_shipment, agg: max_by, expr: shipment_id, where: status IS NOT NULL, agg_params: {order_by: shipped_at}}
    - {name: last_delivered, agg: max_by, expr: shipped_at, where: status = 'delivered', agg_params: {order_by: shipped_at}}
  dimensions:
    - {name: status, type: categorical}
    - name: latest_status
      type: categorical
      measure: last_status
      entity: order
    - name: first_status
      type: categorical
      measure: earliest_status
      entity: order
    - name: latest_known_shipment
      type: categorical
      measure: last_known_shipment
      entity: order
    - name: delivered_at
      type: time
      type_params: {time_granularity: day}
      measure: last_delivered
      entity: order
---
semantic_model:
  name: items
  node_relation: {schema_name: $schema, alias: eh_test_agg_items}
  defaults: {agg_time_dimension: sold_at}
  entities:
    - {name: item, type: primary, expr: item_id}
    - {name: order, type: foreign, expr: order_id}
    - {name: product, type: foreign, expr: product_id}
  measures:
    - {name: order_items, agg: count}
    - {name: sales, agg: count}
  dimensions:
    - {name: sold_at, type: time, type_params: {time_granularity: day}}
    - {name: number_of_items, type: categorical, measure: order_items, entity: order}
    - {name: times_sold, type: categorical, measure: sales, entity: product}
---
semantic_model:
  name: products
  node_relation: {schema_name: $schema, alias: eh_test_agg_products}
  entities: [{name: product, type: primary, expr: product_id}]
  dimensions: [{name: product_name, type: categorical}]
---
metric:
  name: revenue
  type: simple
  type_params: {expr: amount, metric_aggregation_params: {semantic_model: orders, agg: sum}}
---
metric:
  name: orders_placed
  type: simple
  type_params: {expr: order_id, metric_aggregation_params: {semantic_model: orders, agg: count}}
---
metric:
  name: items_sold
  type: simple
  type_params: {expr: item_id, metric_aggregation_params: {semantic_model: items, agg: count}}
---
metric:
  name: gift_revenue
  type: simple
  type_params: {expr: amount, metric_aggregation_params: {semantic_model: orders, agg: sum}}
  filter: "{{ Dimension('order__is_gift') }}"
---
metric:
  name: gift_share
  type: ratio
  type_params:
    numerator: {name: revenue, alias: gifts, filter: "{{ Dimension('order__is_gift') }}"}
    denominator: {name: revenue}
"""

# Metrics that use the same measures as the dimensions of a payer.
_METRICS_OF_MEASURES_YAML = """\
---
metric: {name: total_paid, type: simple, type_params: {measure: paid_amount}}
---
metric: {name: payments, type: simple, type_params: {measure: paid_orders}}
---
metric: {name: payments_with_customer, type: simple, type_params: {measure: paid_orders_with_customer}}
---
metric: {name: median_paid, type: simple, type_params: {measure: median_amount}}
---
# The expression is from the measure, so this is a count too.
metric:
  name: payments_as_sum
  type: simple
  type_params:
    measure: paid_orders
    metric_aggregation_params: {semantic_model: orders, agg: sum}
---
# Order 4 has no customer, so it doesn't count.
metric:
  name: payments_with_customer_as_count
  type: simple
  type_params:
    measure: paid_orders_with_customer
    metric_aggregation_params: {semantic_model: orders, agg: count}
"""

# Views with a column for each dimension, to compare the results with. These have all keys, also those of orders that are only in
# the items.
_ORDER_VALUES = """
    CREATE VIEW order_values AS SELECT
        o.order_id,
        EXISTS (SELECT 1 FROM tags t WHERE t.order_id = o.order_id AND t.tag_name = 'gift') AS is_gift,
        EXISTS (
            SELECT 1 FROM tags t
            WHERE t.order_id = o.order_id AND t.tag_name IN ('gift', 'sale') AND t.weight IN (1, 4)
        ) AS has_light_tag,
        (SELECT COUNT(*) FROM tags t WHERE t.order_id = o.order_id) AS number_of_tags,
        (SELECT COUNT(*) FROM tags t WHERE t.order_id = o.order_id AND t.tag_name = 'gift') AS number_of_gifts,
        (SELECT COUNT(t.tag_name) FROM tags t WHERE t.order_id = o.order_id) AS number_of_named_tags,
        (SELECT COUNT(DISTINCT t.tag_name) FROM tags t WHERE t.order_id = o.order_id) AS number_of_names,
        (
            SELECT CASE WHEN COUNT(*) = 0 THEN 0 ELSE SUM(t.weight) END FROM tags t WHERE t.order_id = o.order_id
        ) AS total_weight,
        (SELECT t.weight FROM tags t WHERE t.order_id = o.order_id ORDER BY t.weight NULLS LAST LIMIT 1) AS lowest_weight,
        (
            SELECT t.weight * 2 FROM tags t WHERE t.order_id = o.order_id ORDER BY t.weight DESC NULLS LAST LIMIT 1
        ) AS highest_weight,
        (
            SELECT s.status FROM shipments s WHERE s.order_id = o.order_id
            ORDER BY s.shipped_at DESC NULLS LAST, s.shipment_id DESC LIMIT 1
        ) AS latest_status,
        (
            SELECT s.status FROM shipments s WHERE s.order_id = o.order_id
            ORDER BY s.shipped_at NULLS LAST, s.shipment_id LIMIT 1
        ) AS first_status,
        (
            SELECT s.shipment_id FROM shipments s WHERE s.order_id = o.order_id AND s.status IS NOT NULL
            ORDER BY s.shipped_at DESC NULLS LAST, s.shipment_id DESC LIMIT 1
        ) AS latest_known_shipment,
        (
            SELECT DATE_TRUNC('day', s.shipped_at) FROM shipments s WHERE s.order_id = o.order_id AND s.status = 'delivered'
            ORDER BY s.shipped_at DESC NULLS LAST, s.shipment_id DESC LIMIT 1
        ) AS delivered_at,
        (SELECT COUNT(*) FROM items i WHERE i.order_id = o.order_id) AS number_of_items,
        s.* EXCLUDE (order_id)
    FROM (SELECT order_id FROM orders UNION SELECT order_id FROM items WHERE order_id IS NOT NULL) o
    LEFT JOIN (
        SELECT
            order_id,
            SUM(score)::DOUBLE / COUNT(score) AS average_score,
            QUANTILE_CONT(score::DOUBLE, 0.5) AS median_score,
            QUANTILE_CONT(score::DOUBLE, 0.75) AS p75_score,
            average_score AS average_decimal,
            median_score AS median_decimal,
            AVG(score) FILTER (score IN (6, 9)) AS average_high_score,
            QUANTILE_CONT(score::DOUBLE, 0.25) FILTER (score >= 4) AS p25_high_score
        FROM scores GROUP BY order_id
    ) s USING (order_id)
"""
_CUSTOMER_VALUES = """
    CREATE VIEW customer_values AS SELECT
        c.customer_id,
        (SELECT COUNT(*) FROM customers r WHERE r.referrer_id = c.customer_id) AS number_of_referrals,
        (SELECT o.ordered_at FROM orders o WHERE o.customer_id = c.customer_id ORDER BY o.ordered_at LIMIT 1) AS first_order_at,
        (SELECT COALESCE(SUM(o.amount), 0) FROM orders o WHERE o.payer_id = c.customer_id) AS amount_paid
    FROM (SELECT customer_id FROM customers UNION SELECT referrer_id FROM customers WHERE referrer_id IS NOT NULL) c
"""
# The value of each dimension for the orders 1 to 5.
_DIMENSION_TO_VALUES: Mapping[str, Sequence[object]] = {
    "is_gift": (True, False, False, False, True),
    "has_light_tag": (True, True, False, False, False),
    "number_of_tags": (3, 1, 1, 0, 2),
    "number_of_gifts": (2, 0, 0, 0, 1),
    "number_of_named_tags": (3, 1, 0, 0, 1),
    "number_of_names": (2, 1, 0, 0, 1),
    # There's nothing to add up for the third one, and no tag for the fourth one.
    "total_weight": (3, 4, None, 0, 96),
    "lowest_weight": (1, 4, None, None, 32),
    "highest_weight": (4, 8, None, None, 128),
    # The later one of the day, the higher ID for the same time, and the only one with a time.
    "latest_status": ("delivered", "lost", "delivered", None, None),
    "first_status": ("lost", "delivered", "delivered", None, "delivered"),
    "latest_known_shipment": (11, 14, 16, None, 18),
    "delivered_at": (_time(1, 5), _time(2, 6), _time(2, 7), None, _time(5, 9)),
    "number_of_items": (2, 0, 0, 1, 0),
    # The scores are 1 and 2; 1, 2 and 6; none; no row; 1, 2, 4 and 9.
    "average_score": (1.5, 3, None, None, 4),
    "median_score": (1.5, 2, None, None, 3),
    "p75_score": (1.75, 4, None, None, 5.25),
    "average_decimal": (1.5, 3, None, None, 4),
    "median_decimal": (1.5, 2, None, None, 3),
    "average_high_score": (None, 6, None, None, 9),
    "p25_high_score": (None, 6, None, None, 5.25),
}


def _load_manifest(yaml: str, schema: str, is_transformed: bool) -> PydanticSemanticManifest:
    return parse_yaml_files_to_validation_ready_semantic_manifest(
        [YamlConfigFile(filepath="shop.yaml", contents=yaml.replace("$schema", schema))],
        apply_transformations=is_transformed,
    ).semantic_manifest


@pytest.fixture(scope="module")
def engine(
    ddl_sql_client: SqlClientWithDDLMethods, create_source_tables: None, ehat_test_configuration: EhatTestConfiguration
) -> Iterator[EhatEngine]:
    """An engine for the tables and the semantic models above."""
    schema = ehat_test_configuration.ehat_source_schema
    for name, (column_names, rows) in _TABLES.items():
        table = SqlTable(schema, f"eh_test_agg_{name}")
        ddl_sql_client.execute(f"DROP TABLE IF EXISTS {table.sql}")
        ddl_sql_client.create_table_from_data_table(table, EhatDataTable.create_from_rows(column_names, rows))
    # Some engines order NULL first. DuckDB doesn't by default, but it can.
    is_duckdb = ddl_sql_client.sql_engine_type is SqlEngine.DUCKDB
    if is_duckdb:
        ddl_sql_client.execute("SET default_null_order = 'nulls_first'")
    yield EhatEngineTestFixture.from_parameters(
        ddl_sql_client, _load_manifest(_YAML + _METRICS_OF_MEASURES_YAML, schema, is_transformed=True)
    ).ehat_engine
    if is_duckdb:
        ddl_sql_client.execute("RESET default_null_order")
    for name in _TABLES:
        ddl_sql_client.execute(f"DROP TABLE {schema}.eh_test_agg_{name}")


@pytest.fixture(scope="module")
def reference_database() -> Iterator[duckdb.DuckDBPyConnection]:
    """The same rows, and the views with the value of each dimension."""
    with duckdb.connect() as database:
        for name, (column_names, rows) in _TABLES.items():
            column_types = ", ".join(
                f"{column_name} " + ("TIMESTAMP" if column_name.endswith("_at") else "BIGINT")
                if column_name.endswith(("_at", "_id", "amount", "weight", "score"))
                else f"{column_name} VARCHAR"
                for column_name in column_names
            )
            database.execute(f"CREATE TABLE {name} ({column_types})")
            database.executemany(f"INSERT INTO {name} VALUES ({', '.join('?' * len(column_names))})", rows)
        database.execute(_ORDER_VALUES)
        database.execute(_CUSTOMER_VALUES)
        yield database


def _as_text(rows: Sequence[Sequence[object]]) -> Sequence[Sequence[str]]:
    """Databases return different types for the same number, such as `15`, `15.0` and `Decimal('1.500')`."""
    return sorted([_cell_as_text(value) for value in row] for row in rows)


def _cell_as_text(value: object) -> str:
    match value:
        case float() | Decimal():
            # The last digits can differ.
            value = round(value, 7)
    # Drop zeros at the end, e.g. `1.500` is `1.5` and `15.0` is `15`.
    return re.sub(r"\.0+$|(\.\d*?)0+$", r"\1", str(value))


def _check_rows(
    engine: EhatEngine,
    expected_rows: Sequence[Sequence[object]],
    metric_names: Sequence[str],
    group_by_names: Sequence[str],
    where: Sequence[str] = (),
) -> None:
    """Check the result with and without optimizers."""
    for level, optimizations in (
        (SqlOptimizationLevel.O0, frozenset[DataflowPlanOptimization]()),
        (SqlOptimizationLevel.O5, DataflowPlanOptimization.all_optimizations()),
    ):
        request = EhatQueryRequest.create(
            metric_names=metric_names,
            group_by_names=group_by_names,
            where_constraints=where,
            sql_optimization_level=level,
            dataflow_plan_optimizations=optimizations,
        )
        table = engine.query(request).result_df
        if table is None or _as_text(table.rows) != _as_text(expected_rows):
            pytest.fail(
                f"With {level}, expected {_as_text(expected_rows)}, got {table and _as_text(table.rows)} from\n"
                f"{engine.explain(request).sql_statement.sql}"
            )


@pytest.mark.parametrize("dimension_name", _DIMENSION_TO_VALUES)
def test_values(engine: EhatEngine, reference_database: duckdb.DuckDBPyConnection, dimension_name: str) -> None:
    """The value for each order, which is still there once, and the revenue for each value."""
    values = tuple(zip(range(1, 6), _DIMENSION_TO_VALUES[dimension_name], strict=True))
    other_values = reference_database.execute(
        f"SELECT order_id, {dimension_name} FROM orders JOIN order_values USING (order_id)"
    ).fetchall()
    if _as_text(values) != _as_text(other_values):
        pytest.fail(f"The values in this file are {values}, but the other SQL has {other_values}")
    # A time is always the first column.
    rows = tuple((value, order_id) for order_id, value in values) if dimension_name == "delivered_at" else values
    _check_rows(engine, rows, (), ("order", f"order__{dimension_name}"))

    sql = f"SELECT {dimension_name}, SUM(amount) FROM orders JOIN order_values USING (order_id) GROUP BY 1"
    _check_rows(engine, reference_database.execute(sql).fetchall(), ("revenue",), (f"order__{dimension_name}",))
    sql = f"SELECT DISTINCT {dimension_name} FROM orders JOIN order_values USING (order_id)"
    _check_rows(engine, reference_database.execute(sql).fetchall(), (), (f"order__{dimension_name}",))

    # Item 4 has an order that isn't in the orders, which makes no difference. Items without an order have NULL. That's false for `any`, like an `EXISTS` in a filter.
    value = f"COALESCE({dimension_name}, FALSE)" if dimension_name in ("is_gift", "has_light_tag") else dimension_name
    sql = f"SELECT {value}, COUNT(*) FROM items LEFT JOIN order_values USING (order_id) GROUP BY 1"
    _check_rows(engine, reference_database.execute(sql).fetchall(), ("items_sold",), (f"order__{dimension_name}",))


_ORDERS_WITH_CUSTOMER = "orders o LEFT JOIN customer_values c USING (customer_id)"


@pytest.mark.parametrize(
    "metric_names, group_by_names, where, sql",
    (
        *(
            (
                ("revenue",),
                (f"customer__first_order_at__{grain}",),
                (),
                f"SELECT DATE_TRUNC('{grain}', first_order_at), SUM(amount) FROM {_ORDERS_WITH_CUSTOMER} GROUP BY 1",
            )
            for grain in ("day", "month", "quarter")
        ),
        (
            ("revenue",),
            ("metric_time__month", "customer__first_order_at__month"),
            (),
            "SELECT DATE_TRUNC('month', ordered_at), DATE_TRUNC('month', first_order_at), SUM(amount) "
            f"FROM {_ORDERS_WITH_CUSTOMER} GROUP BY 1, 2",
        ),
        (
            ("revenue",),
            (),
            ("{{ TimeDimension('customer__first_order_at', 'month') }} = '2020-02-01'",),
            f"SELECT SUM(amount) FROM {_ORDERS_WITH_CUSTOMER} WHERE DATE_TRUNC('month', first_order_at) = '2020-02-01'",
        ),
        (
            (),
            ("customer__first_order_at__month",),
            (),
            "SELECT DISTINCT DATE_TRUNC('month', first_order_at) FROM customers JOIN customer_values USING (customer_id)",
        ),
        # Two links away from the metric.
        (
            ("items_sold",),
            ("order__customer__first_order_at__month",),
            (),
            "SELECT DATE_TRUNC('month', first_order_at), COUNT(*) FROM items LEFT JOIN orders USING (order_id) "
            "LEFT JOIN customer_values USING (customer_id) GROUP BY 1",
        ),
        # A customer that links to a customer.
        (
            ("revenue",),
            ("customer__number_of_referrals",),
            (),
            f"SELECT number_of_referrals, SUM(amount) FROM {_ORDERS_WITH_CUSTOMER} GROUP BY 1",
        ),
        (
            ("revenue",),
            ("customer__referrer__number_of_referrals",),
            (),
            f"SELECT r.number_of_referrals, SUM(amount) FROM {_ORDERS_WITH_CUSTOMER} "
            "LEFT JOIN customers USING (customer_id) LEFT JOIN customer_values r ON referrer_id = r.customer_id GROUP BY 1",
        ),
        # The orders are linked to a customer twice. The dimension uses one of the links, and the query either one.
        (
            ("revenue",),
            ("customer__amount_paid",),
            (),
            f"SELECT amount_paid, SUM(amount) FROM {_ORDERS_WITH_CUSTOMER} GROUP BY 1",
        ),
        (
            ("revenue",),
            ("payer__first_order_at__day", "payer__amount_paid"),
            (),
            "SELECT first_order_at, amount_paid, SUM(amount) FROM orders o "
            "LEFT JOIN customer_values c ON o.payer_id = c.customer_id GROUP BY 1, 2",
        ),
        # Two entities in the same row.
        (
            ("items_sold",),
            ("order__number_of_items", "product__times_sold"),
            (),
            "SELECT o.number_of_items, p.times_sold, COUNT(*) FROM items LEFT JOIN order_values o USING (order_id) "
            "LEFT JOIN (SELECT product_id, COUNT(*) AS times_sold FROM items GROUP BY 1) p USING (product_id) GROUP BY 1, 2",
        ),
        # The same name for two entities.
        (
            ("revenue",),
            ("order__number_of_items", "customer__number_of_items"),
            (),
            "SELECT o.number_of_items, (SELECT COUNT(*) FROM orders c WHERE c.customer_id = orders.customer_id AND amount > 10)"
            "    + CASE WHEN customer_id IS NULL THEN NULL ELSE 0 END, SUM(amount) "
            "FROM orders JOIN order_values o USING (order_id) GROUP BY 1, 2",
        ),
        (
            (),
            ("product__product_name", "product__times_sold"),
            (),
            "SELECT product_name, COUNT(item_id) FROM products LEFT JOIN items USING (product_id) GROUP BY 1",
        ),
        # Two metrics from different tables.
        (
            ("revenue", "items_sold"),
            ("order__is_gift",),
            (),
            "SELECT * FROM (SELECT is_gift, SUM(amount) FROM orders JOIN order_values USING (order_id) GROUP BY 1) "
            "FULL JOIN (SELECT COALESCE(is_gift, FALSE) AS is_gift, COUNT(*) FROM items LEFT JOIN order_values USING (order_id) "
            "GROUP BY 1) USING (is_gift)",
        ),
        # Filters use the value, but never change it.
        (
            ("revenue",),
            ("order__latest_status",),
            (
                "{{ Dimension('order__number_of_tags') }} > 0",
                "{{ TimeDimension('metric_time', 'day') }} >= '2020-02-05'",
            ),
            "SELECT latest_status, SUM(amount) FROM orders JOIN order_values USING (order_id) "
            "WHERE number_of_tags > 0 AND ordered_at >= '2020-02-05' GROUP BY 1",
        ),
        (
            ("revenue",),
            ("customer__first_order_at__month",),
            ("{{ TimeDimension('metric_time', 'day') }} >= '2020-02-01'",),
            f"SELECT DATE_TRUNC('month', first_order_at), SUM(amount) FROM {_ORDERS_WITH_CUSTOMER} "
            "WHERE ordered_at >= '2020-02-01' GROUP BY 1",
        ),
        # The average and the median of 1 and 2 are 1.5, and each percentile has its own value.
        *(
            (
                ("revenue",),
                (),
                (f"{{{{ Dimension('order__{name}') }}}} > 1.4",),
                f"SELECT SUM(amount) FROM orders JOIN order_values USING (order_id) WHERE {name} > 1.4",
            )
            for name in ("average_score", "median_score", "median_decimal")
        ),
        (
            ("revenue",),
            ("order__median_score", "order__p25_high_score", "order__p75_score", "order__average_score"),
            ("{{ TimeDimension('metric_time', 'day') }} >= '2020-02-01'",),
            "SELECT median_score, p25_high_score, p75_score, average_score, SUM(amount) "
            "FROM orders JOIN order_values USING (order_id) WHERE ordered_at >= '2020-02-01' GROUP BY 1, 2, 3, 4",
        ),
        (
            (),
            ("order", "order__median_score", "order__p75_score"),
            (),
            "SELECT order_id, median_score, p75_score FROM orders JOIN order_values USING (order_id)",
        ),
        # A filter in the definition of a metric.
        (
            ("gift_revenue", "gift_share"),
            (),
            (),
            "SELECT SUM(amount) FILTER (is_gift), SUM(amount) FILTER (is_gift) / SUM(amount) "
            "FROM orders JOIN order_values USING (order_id)",
        ),
        # `EXISTS` and `EACH` with a calculated field.
        (
            ("revenue",),
            (),
            ("EXISTS(customer__orders WHERE is_gift AND latest_status = 'delivered')",),
            "SELECT SUM(amount) FROM orders WHERE customer_id IN (SELECT customer_id FROM orders "
            "JOIN order_values USING (order_id) WHERE is_gift AND latest_status = 'delivered')",
        ),
        (
            ("orders_placed",),
            ("customer__number_of_referrals", "order__number_of_tags", "order__latest_status", "order__is_gift"),
            (),
            "SELECT number_of_referrals, number_of_tags, latest_status, is_gift, COUNT(*) "
            f"FROM {_ORDERS_WITH_CUSTOMER} JOIN order_values USING (order_id) GROUP BY 1, 2, 3, 4",
        ),
    ),
)
def test_queries(
    engine: EhatEngine,
    reference_database: duckdb.DuckDBPyConnection,
    metric_names: Sequence[str],
    group_by_names: Sequence[str],
    where: Sequence[str],
    sql: str,
) -> None:
    """The same rows as from the other SQL."""
    _check_rows(engine, reference_database.execute(sql).fetchall(), metric_names, group_by_names, where)


def test_same_measure_in_metrics_and_dimensions(
    engine: EhatEngine, reference_database: duckdb.DuckDBPyConnection
) -> None:
    """A metric for each payer is the same as the dimension of the payer. Only the order without a payer has no dimension."""
    values = ("SUM(amount)", "COUNT(*)", "COUNT(customer_id)", "MEDIAN(amount)")
    metric_names = (
        "total_paid",
        "payments",
        "payments_with_customer",
        "median_paid",
        "payments_as_sum",
        "payments_with_customer_as_count",
    )
    _check_rows(
        engine,
        reference_database.execute(
            f"SELECT payer_id, {', '.join(f'CASE WHEN payer_id IS NOT NULL THEN {value} END' for value in values)}, "
            f"{', '.join(values)}, COUNT(*), COUNT(customer_id) FROM orders GROUP BY payer_id"
        ).fetchall(),
        metric_names,
        (
            "payer",
            "payer__amount_paid",
            "payer__number_of_payments",
            "payer__number_of_payments_with_customer",
            "payer__median_payment",
        ),
    )


def test_metric_with_where(
    ddl_sql_client: SqlClientWithDDLMethods, engine: EhatEngine, ehat_test_configuration: EhatTestConfiguration
) -> None:
    """A measure with a `where` uses the same rows in a dimension, in a metric and in a metric with its own aggregation."""
    own_aggregation = "metric_aggregation_params: {semantic_model: orders, agg: max}"
    yaml = (
        f"{_YAML}---\nmetric: {{name: large_payments, type: simple, type_params: {{measure: large_orders}}}}\n"
        f"---\nmetric:\n  name: has_large_payment\n  type: simple\n"
        f"  type_params: {{measure: large_orders, {own_aggregation}}}\n"
    )
    manifest = _load_manifest(yaml, ehat_test_configuration.ehat_source_schema, is_transformed=True)
    other_engine = EhatEngineTestFixture.from_parameters(ddl_sql_client, manifest).ehat_engine
    # Customer 1 has the orders 1 and 2, and only the second one is large. Order 4 has no customer.
    _check_rows(
        other_engine,
        ((1, 1, 1, 1, 30), (2, 1, 1, 1, 40), (3, 1, 1, 1, 160), (None, None, 1, 1, 80)),
        ("large_payments", "has_large_payment", "revenue"),
        ("customer", "customer__number_of_items"),
    )
    # Order 1 isn't large, so only the metric for all orders has it.
    _check_rows(
        other_engine,
        ((1, None, None, 10), (2, 1, 1, 20), (3, 1, 1, 40), (4, 1, 1, 80), (5, 1, 1, 160)),
        ("large_payments", "has_large_payment", "revenue"),
        ("order",),
    )


def test_same_sql_after_loading_again() -> None:
    """A manifest that's already transformed, also after a round trip through JSON, gives the same SQL as the YAML."""
    yaml = _YAML + _METRICS_OF_MEASURES_YAML
    manifest = _load_manifest(yaml, "shop", is_transformed=True)
    sql_statements = set()
    for input_manifest in (
        _load_manifest(yaml, "shop", is_transformed=False),
        manifest,
        PydanticSemanticManifest.parse_raw(manifest.json()),
    ):
        compiler = EhatCompiler(input_manifest, "duckdb")
        result = compiler.validate()
        if result.issues:
            pytest.fail(f"The manifest isn't valid: {result}")
        queries = (
            *((("items_sold",), f"order__{name}") for name in sorted(_DIMENSION_TO_VALUES)),
            (("total_paid", "payments", "payments_with_customer", "median_paid"), "payer__number_of_payments"),
        )
        sql_statements.add("\n".join(compiler.compile(metrics, [name]).sql for metrics, name in queries))
    if len(sql_statements) != 1:
        pytest.fail(f"Got {len(sql_statements)} different results")


_SCORE_NAMES = ("median_score", "p75_score", "median_decimal", "p25_high_score", "average_score")


@pytest.mark.duckdb_only
def test_percentiles_in_bigquery(reference_database: duckdb.DuckDBPyConnection) -> None:
    """BigQuery only has the exact percentile as a window function, which DuckDB has with another name."""
    manifest = _load_manifest(_YAML.replace("eh_test_agg_", ""), "main", is_transformed=True)
    compiler = EhatCompiler(manifest, "bigquery")
    sql = compiler.compile(("revenue",), tuple(f"order__{name}" for name in _SCORE_NAMES)).sql
    if "APPROX_QUANTILES" in sql or sql.count("PERCENTILE_CONT(") != 4:
        pytest.fail(f"Expected 4 exact percentiles in {sql}")
    duckdb_sql = sql.replace("PERCENTILE_CONT(", "QUANTILE_CONT(").replace("FLOAT64", "DOUBLE").replace("`", "")
    rows = reference_database.execute(duckdb_sql).fetchall()
    # Each order is there once, and the last row is for the orders 3 and 4.
    assert _as_text(rows) == _as_text(
        (
            (1.5, 1.75, 1.5, None, 1.5, 10),
            (2, 4, 2, 6, 3, 20),
            (3, 5.25, 3, 5.25, 4, 160),
            (None, None, None, None, None, 120),
        )
    )


@pytest.mark.duckdb_only
def test_percentiles_in_redshift() -> None:
    """All percentiles in a SELECT have to be for the same values, so the steps for other values stay separate."""
    compiler = EhatCompiler(_load_manifest(_YAML, "shop", is_transformed=True), "redshift")
    sql = compiler.compile(("revenue",), tuple(f"order__{name}" for name in _SCORE_NAMES)).sql
    values = [re.findall(r"WITHIN GROUP \(ORDER BY (.*)\) AS", step) for step in sql.split("SELECT")]
    assert sorted(len(x) for x in values if x) == [1, 1, 2]
    assert all(len(set(x)) <= 1 for x in values)
