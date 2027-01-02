"""Tests the SQL for dimensions that are calculated from many rows, e.g. the latest status of each order.

This is the SQL that reads the table with the rows, without the join to the orders. The results are compared with other SQL
for the same rows, which has a subquery for each value and runs on DuckDB.
"""

from __future__ import annotations

import datetime
import logging
import re
from collections.abc import Iterator, Mapping, Sequence

import duckdb
import pytest
from ehat_semantics.model.semantic_manifest_lookup import SemanticManifestLookup
from ehat_semantics.specs.dunder_column_association_resolver import DunderColumnAssociationResolver
from ehat_semantics.sql.sql_table import SqlTable
from ehat_semantics.test_helpers.config_helpers import EhatTestConfiguration

from ehat.data_table.column_types import InputCellValue
from ehat.data_table.ehat_table import EhatDataTable
from ehat.dataset.convert_semantic_model import SemanticModelToDataSetConverter
from ehat.protocols.sql_client import SqlEngine
from ehat.protocols.sql_engine_features import SqlEngineFeatures
from ehat.sql.render.big_query import BigQuerySqlPlanRenderer
from ehat.sql.render.clickhouse import ClickHouseSqlPlanRenderer
from ehat.sql.render.databricks import DatabricksSqlPlanRenderer
from ehat.sql.render.duckdb_renderer import DuckDbSqlPlanRenderer
from ehat.sql.render.postgres import PostgresSQLSqlPlanRenderer
from ehat.sql.render.redshift import RedshiftSqlPlanRenderer
from ehat.sql.render.snowflake import SnowflakeSqlPlanRenderer
from ehat.sql.render.sql_plan_renderer import SqlPlanRenderer
from ehat.sql.sql_plan import SqlPlan
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.parsing.dir_to_model import parse_yaml_files_to_validation_ready_semantic_manifest
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from ehat_semantic_interfaces.references import SemanticModelElementReference
from ehat_semantic_interfaces.validations.semantic_manifest_validator import SemanticManifestValidator
from tests_ehat.fixtures.sql_clients.ddl_sql_client import SqlClientWithDDLMethods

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
    # Order 1 has two gift tags. Order 3 has only tags without a name, and order 4 has none.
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
    # Not a column.
    - {name: customer, role: payer, type: foreign, expr: 0 + payer_id}
  measures:
    - {name: first_ordered, agg: min, expr: ordered_at}
    - {name: paid_amount, agg: sum, expr: amount}
    - {name: last_amount, agg: max_by, expr: amount, agg_params: {order_by: ordered_at}}
  dimensions:
    - {name: ordered_at, type: time, type_params: {time_granularity: day}}
    - name: first_order_at
      type: time
      type_params: {time_granularity: day}
      measure: first_ordered
      entity: Customer
    - {name: amount_paid, type: categorical, measure: paid_amount, entity: payer}
    - name: last_paid_amount
      type: categorical
      measure: last_amount
      entity: payer
---
semantic_model:
  name: tags
  node_relation: {schema_name: $schema, alias: eh_test_agg_tags}
  entities:
    - {name: tag, type: primary, expr: tag_id}
    - {name: order, type: foreign, expr: order_id}
  measures:
    - {name: gift_tags, agg: any, expr: "tag_name = 'gift'"}
    - {name: light_tags, agg: any, expr: weight = 1 OR weight = 4, where: tag_name = 'gift' OR tag_name = 'sale'}
    - {name: all_tags, agg: count}
    # NULL for the tags without a name.
    - {name: gift_count, agg: count, where: tag_name = 'gift'}
    - {name: named_tags, agg: count, expr: tag_name}
    - {name: tag_names, agg: count_distinct, expr: tag_name}
    # The name is the column by default.
    - {name: weight, agg: sum}
    - {name: min_weight, agg: min, expr: weight}
    - {name: max_weight, agg: max, expr: weight * 2}
    - {name: mean_weight, agg: average, expr: weight}
    - {name: middle_weight, agg: median, expr: weight}
    - {name: upper_weight, agg: percentile, expr: weight, where: tag_id > 0 OR tag_id < 0, agg_params: {percentile: 0.9}}
  dimensions:
    - {name: is_gift, type: categorical, measure: gift_tags, entity: order}
    - name: has_light_tag
      type: categorical
      measure: light_tags
      entity: order
    - {name: number_of_tags, type: categorical, measure: all_tags, entity: order}
    - {name: number_of_gifts, type: categorical, measure: gift_count, entity: order}
    - {name: number_of_named_tags, type: categorical, measure: named_tags, entity: order}
    - {name: number_of_names, type: categorical, measure: tag_names, entity: order}
    - {name: total_weight, type: categorical, measure: weight, entity: order}
    - {name: lowest_weight, type: categorical, measure: min_weight, entity: order}
    - {name: highest_weight, type: categorical, measure: max_weight, entity: order}
    - {name: average_weight, type: categorical, measure: mean_weight, entity: order}
    - {name: median_weight, type: categorical, measure: middle_weight, entity: order}
    - name: p90_weight
      type: categorical
      measure: upper_weight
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
    # The `OR` has to stay together.
    - {name: last_known_shipment, agg: max_by, expr: shipment_id, where: status = 'delivered' OR status = 'lost', agg_params: {order_by: shipped_at}}
    - {name: last_delivered, agg: max_by, expr: shipped_at, where: status = 'delivered', agg_params: {order_by: shipped_at}}
  dimensions:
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
  entities:
    - {name: item, type: primary, expr: item_id}
    - {name: order, type: foreign, expr: order_id}
    - {name: product, type: foreign, expr: product_id}
  measures:
    - {name: order_items, agg: count}
    - {name: sales, agg: count}
  dimensions:
    - {name: number_of_items, type: categorical, measure: order_items, entity: order}
    - {name: number_sold, type: categorical, measure: sales, entity: product}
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
"""


def _per_order(table: str, value_sql: str, where: str = "TRUE") -> str:
    """Return the SQL for a value of each order that has rows which meet the condition."""
    return f"SELECT DISTINCT order_id, ({value_sql}) FROM {table} r WHERE order_id IS NOT NULL AND {where}"


_SHIPMENTS_OF_ORDER = "FROM shipments s WHERE s.order_id = r.order_id"

# The semantic model and the name of a dimension, the value for each entity, and the other SQL to calculate it.
_CASES: Sequence[tuple[str, str, Mapping[int, object], str]] = (
    (
        "tags",
        "is_gift",
        {1: 1, 2: 0, 3: 0, 5: 1},
        _per_order("tags", "EXISTS (SELECT 1 FROM tags t WHERE t.order_id = r.order_id AND t.tag_name = 'gift')::INT"),
    ),
    (
        "tags",
        "has_light_tag",
        {1: 1, 2: 1, 5: 0},
        _per_order(
            "tags",
            "EXISTS (SELECT 1 FROM tags t WHERE t.order_id = r.order_id AND tag_name IS NOT NULL AND weight IN (1, 4))::INT",
            "tag_name IS NOT NULL",
        ),
    ),
    (
        "tags",
        "number_of_tags",
        {1: 3, 2: 1, 3: 1, 5: 2},
        _per_order("tags", "SELECT COUNT(*) FROM tags t WHERE t.order_id = r.order_id"),
    ),
    (
        "tags",
        "number_of_gifts",
        {1: 2, 5: 1},
        _per_order(
            "tags",
            "SELECT COUNT(*) FROM tags t WHERE t.order_id = r.order_id AND t.tag_name = 'gift'",
            "tag_name = 'gift'",
        ),
    ),
    # Order 3 only has a tag without a name.
    (
        "tags",
        "number_of_named_tags",
        {1: 3, 2: 1, 3: 0, 5: 1},
        _per_order("tags", "SELECT COUNT(t.tag_name) FROM tags t WHERE t.order_id = r.order_id"),
    ),
    (
        "tags",
        "number_of_names",
        {1: 2, 2: 1, 3: 0, 5: 1},
        _per_order("tags", "SELECT COUNT(DISTINCT t.tag_name) FROM tags t WHERE t.order_id = r.order_id"),
    ),
    (
        "tags",
        "total_weight",
        {1: 3, 2: 4, 3: None, 5: 96},
        _per_order("tags", "SELECT SUM(t.weight) FROM tags t WHERE t.order_id = r.order_id"),
    ),
    (
        "tags",
        "lowest_weight",
        {1: 1, 2: 4, 3: None, 5: 32},
        _per_order(
            "tags", "SELECT t.weight FROM tags t WHERE t.order_id = r.order_id ORDER BY t.weight NULLS LAST LIMIT 1"
        ),
    ),
    (
        "tags",
        "highest_weight",
        {1: 4, 2: 8, 3: None, 5: 128},
        _per_order(
            "tags",
            "SELECT t.weight * 2 FROM tags t WHERE t.order_id = r.order_id ORDER BY t.weight DESC NULLS LAST LIMIT 1",
        ),
    ),
    # Order 1 has the later one of the day, order 2 the higher ID for the same time, and order 3 the only one with a time.
    (
        "shipments",
        "latest_status",
        {1: "delivered", 2: "lost", 3: "delivered", 5: None},
        _per_order(
            "shipments",
            f"SELECT s.status {_SHIPMENTS_OF_ORDER} ORDER BY s.shipped_at DESC NULLS LAST, s.shipment_id DESC LIMIT 1",
        ),
    ),
    (
        "shipments",
        "first_status",
        {1: "lost", 2: "delivered", 3: "delivered", 5: "delivered"},
        _per_order(
            "shipments",
            f"SELECT s.status {_SHIPMENTS_OF_ORDER} ORDER BY s.shipped_at NULLS LAST, s.shipment_id LIMIT 1",
        ),
    ),
    (
        "shipments",
        "latest_known_shipment",
        {1: 11, 2: 14, 3: 16, 5: 18},
        _per_order(
            "shipments",
            f"SELECT s.shipment_id {_SHIPMENTS_OF_ORDER} AND s.status IN ('delivered', 'lost') "
            "ORDER BY s.shipped_at DESC NULLS LAST, s.shipment_id DESC LIMIT 1",
        ),
    ),
    (
        "shipments",
        "delivered_at",
        {1: _time(1, 5, 17), 2: _time(2, 6), 3: _time(2, 7), 5: _time(5, 9)},
        _per_order(
            "shipments",
            f"SELECT s.shipped_at {_SHIPMENTS_OF_ORDER} AND s.status = 'delivered' "
            "ORDER BY s.shipped_at DESC NULLS LAST, s.shipment_id DESC LIMIT 1",
        ),
    ),
    # Order 9 isn't in the table with the orders.
    (
        "items",
        "number_of_items",
        {1: 2, 4: 1, 9: 1},
        _per_order("items", "SELECT COUNT(*) FROM items i WHERE i.order_id = r.order_id"),
    ),
    (
        "items",
        "number_sold",
        {1: 3, 2: 2},
        "SELECT product_id, (SELECT COUNT(*) FROM items i WHERE i.product_id = p.product_id) FROM products p "
        "WHERE product_id IN (SELECT product_id FROM items)",
    ),
    # With a role, and for rows of the same table.
    (
        "customers",
        "number_of_referrals",
        {1: 2, 9: 1},
        "SELECT DISTINCT referrer_id, (SELECT COUNT(*) FROM customers c WHERE c.referrer_id = r.referrer_id) "
        "FROM customers r WHERE referrer_id IS NOT NULL",
    ),
    (
        "orders",
        "first_order_at",
        {1: _time(1, 5), 2: _time(2, 6), 3: _time(5, 8)},
        "SELECT DISTINCT customer_id, (SELECT o.ordered_at FROM orders o WHERE o.customer_id = r.customer_id "
        "ORDER BY o.ordered_at LIMIT 1) FROM orders r WHERE customer_id IS NOT NULL",
    ),
    (
        "orders",
        "amount_paid",
        {1: 170, 2: 60},
        "SELECT DISTINCT payer_id, (SELECT SUM(o.amount) FROM orders o WHERE o.payer_id = r.payer_id) "
        "FROM orders r WHERE payer_id IS NOT NULL",
    ),
    (
        "orders",
        "last_paid_amount",
        {1: 160, 2: 40},
        "SELECT DISTINCT payer_id, (SELECT o.amount FROM orders o WHERE o.payer_id = r.payer_id "
        "ORDER BY o.ordered_at DESC LIMIT 1) FROM orders r WHERE payer_id IS NOT NULL",
    ),
)


def _load_manifest(schema: str) -> PydanticSemanticManifest:
    manifest = parse_yaml_files_to_validation_ready_semantic_manifest(
        [YamlConfigFile(filepath="shop.yaml", contents=_YAML.replace("$schema", schema))]
    ).semantic_manifest
    SemanticManifestValidator[PydanticSemanticManifest]().checked_validations(manifest)
    return manifest


def _render(
    manifest: PydanticSemanticManifest,
    semantic_model_name: str,
    dimension_name: str,
    renderer: SqlPlanRenderer,
    engine_features: SqlEngineFeatures = SqlEngineFeatures(),
) -> str:
    manifest_lookup = SemanticManifestLookup(manifest)
    element = SemanticModelElementReference(semantic_model_name, dimension_name)
    aggregated_dimension = manifest_lookup.aggregated_dimension_lookup.find_for_element(element)
    assert aggregated_dimension is not None
    converter = SemanticModelToDataSetConverter(DunderColumnAssociationResolver(), manifest_lookup, engine_features)
    node = converter.select_value_for_each_entity(aggregated_dimension)
    return renderer.render_sql_plan(SqlPlan(render_node=node)).sql


@pytest.fixture(scope="module")
def sql_client_with_tables(
    ddl_sql_client: SqlClientWithDDLMethods, create_source_tables: None, ehat_test_configuration: EhatTestConfiguration
) -> Iterator[SqlClientWithDDLMethods]:
    """A client for the database with the tables above."""
    schema = ehat_test_configuration.ehat_source_schema
    for name, (column_names, rows) in _TABLES.items():
        table = SqlTable(schema, f"eh_test_agg_{name}")
        ddl_sql_client.execute(f"DROP TABLE IF EXISTS {table.sql}")
        ddl_sql_client.create_table_from_data_table(table, EhatDataTable.create_from_rows(column_names, rows))
    # Some engines order NULL first. DuckDB doesn't by default, but it can.
    is_duckdb = ddl_sql_client.sql_engine_type is SqlEngine.DUCKDB
    if is_duckdb:
        ddl_sql_client.execute("SET default_null_order = 'nulls_first'")
    yield ddl_sql_client
    if is_duckdb:
        ddl_sql_client.execute("RESET default_null_order")
    for name in _TABLES:
        ddl_sql_client.execute(f"DROP TABLE {schema}.eh_test_agg_{name}")


@pytest.fixture(scope="module")
def other_database() -> Iterator[duckdb.DuckDBPyConnection]:
    """The same rows, for the other SQL."""
    with duckdb.connect() as database:
        for name, (column_names, rows) in _TABLES.items():
            columns = ", ".join(
                f"{column_name} {'TIMESTAMP' if column_name.endswith('_at') else 'BIGINT'}"
                if column_name.endswith(("_at", "_id", "amount", "weight"))
                else f"{column_name} VARCHAR"
                for column_name in column_names
            )
            database.execute(f"CREATE TABLE {name} ({columns})")
            database.executemany(f"INSERT INTO {name} VALUES ({', '.join('?' * len(column_names))})", rows)
        yield database


def _as_text(rows: Sequence[Sequence[object]]) -> Sequence[Sequence[str]]:
    """Databases return different types for the same number, such as `15`, `15.0` and `Decimal('15')`."""
    return sorted([str(value).removesuffix(".0") for value in row] for row in rows)


@pytest.mark.parametrize(
    "semantic_model_name, dimension_name, expected_values, other_sql", _CASES, ids=[case[1] for case in _CASES]
)
def test_values(
    sql_client_with_tables: SqlClientWithDDLMethods,
    other_database: duckdb.DuckDBPyConnection,
    ehat_test_configuration: EhatTestConfiguration,
    semantic_model_name: str,
    dimension_name: str,
    expected_values: Mapping[int, object],
    other_sql: str,
) -> None:
    """Each entity with rows is there once, with its value."""
    expected_rows = _as_text(tuple(expected_values.items()))
    if _as_text(other_database.execute(other_sql).fetchall()) != expected_rows:
        pytest.fail(f"The other SQL doesn't have the values {expected_rows}")

    sql = _render(
        _load_manifest(ehat_test_configuration.ehat_source_schema),
        semantic_model_name,
        dimension_name,
        sql_client_with_tables.sql_plan_renderer,
    )
    # The rows without an entity can be a group too. A join never finds it.
    rows = _as_text([row for row in sql_client_with_tables.query(sql).rows if row[0] is not None])
    if rows != expected_rows:
        pytest.fail(f"Expected {expected_rows}, got {rows} from\n{sql}")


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
@pytest.mark.duckdb_only
def test_sql_for_each_engine(renderer: SqlPlanRenderer) -> None:
    """The order doesn't depend on the defaults of the engine, and there's no `MAX` of a boolean."""
    sql = " ".join(_render(_load_manifest("shop"), "shipments", "latest_status", renderer).split())
    order_sql = "ORDER BY CASE WHEN shipped_at IS NULL THEN 1 ELSE 0 END ASC , shipped_at DESC , shipment_id DESC )"
    if order_sql not in re.sub(r"shipments_src_\d+\.", "", sql):
        pytest.fail(f"Expected {order_sql} in {sql}")
    # A group with all rows that have no order can be too much to sort.
    if re.search(r"WHERE \(?(shipments_src_\d+\.)?order_id IS NOT NULL", sql) is None:
        pytest.fail(f"Expected only rows with an order in {sql}")
    sql = " ".join(_render(_load_manifest("shop"), "tags", "is_gift", renderer).split())
    if "MAX(CASE WHEN tag_name = 'gift' THEN 1 ELSE 0 END)" not in sql:
        pytest.fail(f"Expected the condition as a number in {sql}")


@pytest.mark.parametrize(
    "engine, renderer, average, percentile",
    (
        (
            SqlEngine.BIGQUERY,
            BigQuerySqlPlanRenderer(),
            "AVG({})",
            "PERCENTILE_CONT(CAST({} AS FLOAT64), {}) OVER (PARTITION BY order_id)",
        ),
        (
            SqlEngine.CLICKHOUSE,
            ClickHouseSqlPlanRenderer(),
            "AVG({})",
            "quantileExactInclusive({1})(toFloat64({0}))",
        ),
        (
            SqlEngine.DATABRICKS,
            DatabricksSqlPlanRenderer(),
            "AVG({})",
            "PERCENTILE_CONT({1}) WITHIN GROUP (ORDER BY CAST({0} AS DOUBLE))",
        ),
        (
            SqlEngine.DUCKDB,
            DuckDbSqlPlanRenderer(),
            "AVG({})",
            "PERCENTILE_CONT({1}) WITHIN GROUP (ORDER BY CAST({0} AS DOUBLE))",
        ),
        (
            SqlEngine.POSTGRES,
            PostgresSQLSqlPlanRenderer(),
            "AVG({})",
            "PERCENTILE_CONT({1}) WITHIN GROUP (ORDER BY CAST({0} AS DOUBLE PRECISION))",
        ),
        # Otherwise the average of the whole numbers 1 and 2 is 1.
        (
            SqlEngine.REDSHIFT,
            RedshiftSqlPlanRenderer(),
            "AVG(CAST({} AS DOUBLE PRECISION))",
            "PERCENTILE_CONT({1}) WITHIN GROUP (ORDER BY CAST({0} AS DOUBLE PRECISION))",
        ),
        (
            SqlEngine.SNOWFLAKE,
            SnowflakeSqlPlanRenderer(),
            "AVG({})",
            "PERCENTILE_CONT({1}) WITHIN GROUP (ORDER BY CAST({0} AS DOUBLE))",
        ),
    ),
    ids=[engine.name for engine in sorted(SqlEngine, key=lambda engine: engine.name)],
)
@pytest.mark.duckdb_only
def test_average_and_percentile_for_each_engine(
    engine: SqlEngine, renderer: SqlPlanRenderer, average: str, percentile: str
) -> None:
    """These keep decimals, and a percentile is exact."""
    manifest = _load_manifest("shop")
    for name, value_sql in (
        ("average_weight", average.format("weight")),
        ("median_weight", percentile.format("weight", 0.5)),
        ("p90_weight", percentile.format("weight", 0.9)),
    ):
        sql = " ".join(
            re.sub(r"tags_src_\d+\.", "", _render(manifest, "tags", name, renderer, engine.features)).split()
        )
        if f"{value_sql} AS ehat__value_{name}" not in sql.replace("( ", "(").replace(" )", ")"):
            pytest.fail(f"Expected {value_sql} in {sql}")
        # A window function returns a value for each row, so the same ones have to be dropped.
        is_window = " OVER " in value_sql
        if ("SELECT DISTINCT" in sql, "GROUP BY" in sql) != (is_window, not is_window):
            pytest.fail(f"Expected one row for each order from {sql}")
