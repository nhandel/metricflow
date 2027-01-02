"""Tests `EACH(order__tags.tag_name)` in a group-by. An order counts once under each of its tags.

Uses the tables of `test_exists_filters`, and the items of the orders. Balls and dolls are toys, and pens are for the office:

    order  items
    1      ball, doll
    2      ball, pen
    3      pen

Order 1 also has a box, which has no category.
"""

from __future__ import annotations

import datetime
import itertools
import logging
import re
from collections.abc import Iterator, Mapping, Sequence
from string import Template
from typing import Optional, Tuple

import pytest
from ehat_semantics.errors.error_classes import InvalidQueryException

from ehat.dataflow.nodes.join_to_each import JoinToEachNode
from ehat.dataflow.optimizer.dataflow_optimizer_factory import DataflowPlanOptimization
from ehat.engine.ehat_engine import EhatEngine, EhatQueryRequest
from ehat.sql.optimizer.optimization_levels import SqlOptimizationLevel
from ehat.sql.render.big_query import BigQuerySqlPlanRenderer
from ehat.sql.render.clickhouse import ClickHouseSqlPlanRenderer
from ehat.sql.render.databricks import DatabricksSqlPlanRenderer
from ehat.sql.render.duckdb_renderer import DuckDbSqlPlanRenderer
from ehat.sql.render.postgres import PostgresSQLSqlPlanRenderer
from ehat.sql.render.redshift import RedshiftSqlPlanRenderer
from ehat.sql.render.snowflake import SnowflakeSqlPlanRenderer
from ehat.sql.render.sql_plan_renderer import DefaultSqlPlanRenderer
from ehat_semantic_interfaces.references import SemanticModelReference
from tests_ehat.integration.conftest import IntegrationTestHelpers
from tests_ehat.integration.query_output.test_aggregated_dimensions import fail_if_an_optimizer_fails  # noqa: F401
from tests_ehat.integration.query_output.test_exists_filters import (
    _DAY_1,
    _DAY_2,
    _DAY_3,
    _IS_GIFT,
    _IS_OPEN,
    _MANIFEST_YAML,
    _check_rows,
    _create_engine,
    _sorted_rows,
)
from tests_ehat.integration.query_output.test_exists_filters import engine as exists_filters_engine  # noqa: F401
from tests_ehat.integration.query_output.test_exists_filters_with_roles import engine as roles_engine  # noqa: F401

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.duckdb_only

_Row = Tuple[object, ...]

_TAG = "EACH(order__tags.tag_name)"
_HEAVY_TAG = "EACH(order__tags.tag_name WHERE weight > 2)"
_CATEGORY = "EACH(order__items.product__category)"
_WEIGHT = "EACH(order__tags.weight)"
_AUTHOR = "EACH(order__order_notes.author)"

_MORE_TABLES_SQL = """
CREATE TABLE $schema.fo_items AS SELECT * FROM (VALUES
    (1, 1, 'ball'), (2, 1, 'doll'), (3, 2, 'ball'), (4, 2, 'pen'), (5, 3, 'pen'), (6, 1, 'box')
) AS t (item_id, order_id, product_id);
CREATE TABLE $schema.fo_products AS SELECT * FROM (VALUES
    ('ball', 'toys'), ('doll', 'toys'), ('pen', 'office'), ('box', NULL)
) AS t (product_id, category);
CREATE TABLE $schema.fo_visits AS SELECT * FROM (VALUES
    (1, 'c1', 'home', 'app'), (2, 'c1', 'shop', 'web')
) AS t (visit_id, customer_id, page, device);
CREATE TABLE $schema.fo_tag_views AS SELECT * FROM (VALUES (1, 1), (2, 1), (3, 6)) AS t (view_id, tag_id);
"""

_MORE_MODELS_YAML = """
---
semantic_model:
  name: items
  node_relation: {schema_name: $schema, alias: fo_items}
  entities:
    - {name: item, type: primary, expr: item_id}
    - {name: order, type: foreign, expr: order_id}
    - {name: product, type: foreign, expr: product_id}
---
semantic_model:
  name: products
  node_relation: {schema_name: $schema, alias: fo_products}
  entities:
    - {name: product, type: primary, expr: product_id}
  dimensions:
    - {name: category, type: categorical}
---
semantic_model:
  name: visits
  node_relation: {schema_name: $schema, alias: fo_visits}
  entities:
    - {name: visit, type: primary, expr: visit_id}
    - {name: customer, type: foreign, expr: customer_id}
  dimensions:
    - {name: page, type: categorical}
    - {name: device, type: categorical}
---
semantic_model:
  name: tag_views
  node_relation: {schema_name: $schema, alias: fo_tag_views}
  defaults: {agg_time_dimension: viewed_at}
  primary_entity: tag_view
  entities:
    - {name: tag, type: foreign, expr: tag_id}
  measures:
    - {name: views, expr: "1", agg: sum, create_metric: true}
  dimensions:
    - {name: viewed_at, type: time, expr: "TIMESTAMP '2020-01-01'", type_params: {time_granularity: day}}
---
metric:
  name: average_to_date
  type: cumulative
  type_params: {measure: average_amount}
---
metric:
  name: median_to_date
  type: cumulative
  type_params: {measure: median_amount}
---
metric:
  name: buyers_to_date
  type: cumulative
  type_params: {measure: buyers}
---
metric:
  name: counted_customers_to_date
  type: cumulative
  type_params: {measure: counted_customers}
---
saved_query:
  name: revenue_by_tag
  query_params:
    metrics: [revenue]
    group_by: ["EACH(order__tags.tag_name WHERE weight > 2)"]
    order_by: ["-EACH(order__tags.tag_name WHERE weight > 2)"]
    where: ["EXISTS(order__tags WHERE tag_name IS NOT NULL)"]
---
saved_query:
  name: revenue_by_tag_and_category
  query_params:
    metrics: [revenue]
    group_by: ["EACH(order__tags.tag_name WHERE weight > 0)", "EACH(order__items.product__category)"]
    order_by: ["-EACH(order__items.product__category)", "-EACH(order__tags.tag_name)"]
    limit: 4
    where: ["EXISTS(order__tags WHERE tag_name IS NOT NULL)"]
"""

# The orders in each group, as normal dimensions of the orders. Grouping by a tag has to be the same as filtering by these.
# Fields of the same rows are in one key. All others are independent, so any of them can be combined.
# None of them is NULL for an order.
_ORDERS_IN_GROUP: Mapping[Tuple[str, ...], Mapping[_Row, str]] = {
    (_TAG,): {
        ("gift",): "order_id IN (1, 2)",
        ("sale",): "order_id IN (2, 3)",
        (None,): "order_id NOT IN (1, 2, 3)",
    },
    (_HEAVY_TAG,): {("gift",): "order_id = 1", ("sale",): "order_id = 2", (None,): "order_id NOT IN (1, 2)"},
    (_CATEGORY,): {("toys",): "order_id IN (1, 2)", ("office",): "order_id IN (2, 3)", (None,): "order_id IN (4, 5)"},
    (_AUTHOR,): {("a",): "order_id = 1", ("b",): "order_id = 4", (None,): "order_id NOT IN (1, 4)"},
    (_TAG, _WEIGHT): {
        ("gift", 1.0): "order_id IN (1, 2)",
        ("gift", 3.0): "order_id = 1",
        ("gift", 5.0): "order_id = 1",
        ("sale", 1.0): "order_id = 3",
        ("sale", 5.0): "order_id = 2",
        (None, 1.0): "order_id = 5",
        (None, None): "order_id = 4",
    },
}


def _get_group_dimension_name(each_names: Tuple[str, ...], group: _Row) -> str:
    return f"in_group_{tuple(_ORDERS_IN_GROUP).index(each_names)}_{tuple(_ORDERS_IN_GROUP[each_names]).index(group)}"


@pytest.fixture
def engine(it_helpers: IntegrationTestHelpers, exists_filters_engine: EhatEngine) -> Iterator[EhatEngine]:  # noqa: F811
    """An engine for the tables in the description of this file."""
    schema = it_helpers.source_schema
    table_names = ("items", "products", "visits", "tag_views")
    for table_name in table_names:
        it_helpers.sql_client.execute(f"DROP TABLE IF EXISTS {schema}.fo_{table_name}")
    for statement in Template(_MORE_TABLES_SQL).substitute(schema=schema).strip().split(";")[:-1]:
        it_helpers.sql_client.execute(statement)
    yield _create_engine(it_helpers, _create_manifest_yaml())
    for table_name in table_names:
        it_helpers.sql_client.execute(f"DROP TABLE {schema}.fo_{table_name}")


def _create_manifest_yaml() -> str:
    status_dimension = "    - {name: status, type: categorical}\n"
    group_dimensions = "".join(
        f'    - {{name: {_get_group_dimension_name(each_names, group)}, type: categorical, expr: "{expr}"}}\n'
        for each_names, group_to_expr in _ORDERS_IN_GROUP.items()
        for group, expr in group_to_expr.items()
    )
    # Counts can be written as `COUNT(x)`. Tag 7 has no name.
    orders_measure = '    - {name: orders, expr: "1", agg: sum, create_metric: true}\n'
    more_orders_measures = (
        "    - {name: counted_customers, expr: customer_id, agg: count, create_metric: true}\n"
        "    - {name: median_amount, expr: amount, agg: median, create_metric: true}\n"
    )
    tags_measure = '    - {name: tag_count, expr: "1", agg: sum, create_metric: true}\n'
    more_tags_measures = "    - {name: counted_names, expr: tag_name, agg: count, create_metric: true}\n"
    return (
        _MANIFEST_YAML.replace(status_dimension, status_dimension + group_dimensions, 1)
        .replace(orders_measure, orders_measure + more_orders_measures, 1)
        .replace(tags_measure, tags_measure + more_tags_measures, 1)
        + _MORE_MODELS_YAML
    )


@pytest.mark.parametrize(
    "metric_names, group_by_names, where, expected_rows",
    (
        # Order 1 has 3 gift tags, and counts once. Order 2 is in both groups.
        (("revenue",), (_TAG,), (), (("gift", 30), ("sale", 60), (None, 240))),
        (("orders",), (_TAG,), (), (("gift", 2), ("sale", 2), (None, 2))),
        (("counted_customers", "median_amount"), (_TAG,), (), (("gift", 2, 15), ("sale", 2, 30), (None, 2, 120))),
        (("counted_customers",), (_TAG,), (_IS_OPEN,), (("gift", 2), ("sale", 1), (None, 1))),
        # Running totals up to the last day.
        (
            ("revenue_to_date", "average_to_date", "median_to_date", "buyers_to_date", "counted_customers_to_date"),
            (_TAG,),
            (),
            (("gift", 30, 15, 15, 1, 2), ("sale", 60, 30, 30, 2, 2), (None, 240, 120, 120, 2, 2)),
        ),
        (("average_amount", "buyers"), (_TAG,), (), (("gift", 15, 1), ("sale", 30, 2), (None, 120, 2))),
        (("revenue",), ("each ( ORDER__TAGS . Tag_Name )",), (), (("gift", 30), ("sale", 60), (None, 240))),
        (
            ("revenue",),
            (_TAG, "order__status"),
            (),
            (
                *(("gift", "open", 30), ("sale", "open", 20), ("sale", "closed", 40)),
                *((None, "open", 80), (None, "closed", 160)),
            ),
        ),
        # The entity that has the tags can be in the group-by too.
        (("orders",), ("order", _TAG), (_IS_GIFT,), ((1, "gift", 1), (2, "gift", 1), (2, "sale", 1))),
        # A filter selects the orders, and not their tags.
        (("revenue",), (_TAG,), (_IS_GIFT,), (("gift", 30), ("sale", 20))),
        (("revenue",), (_TAG,), ("NOT EXISTS(order__tags)",), ((None, 80),)),
        (("revenue",), (_TAG,), ("EXISTS(order__tags WHERE tag_name IS NOT NULL)",), (("gift", 30), ("sale", 60))),
        (("revenue",), (_TAG,), (f"{_IS_GIFT} OR {_IS_OPEN}",), (("gift", 30), ("sale", 20), (None, 80))),
        (("revenue",), (_TAG,), ("{{ Metric('tag_count', ['order']) }} >= 3",), (("gift", 10),)),
        # Heavy tags. Order 2 has a light gift tag, and order 3 a light sale tag.
        (("revenue",), (_HEAVY_TAG,), (), (("gift", 10), ("sale", 20), (None, 280))),
        (
            ("revenue",),
            ("EACH(order__tags.tag_name WHERE weight = 1 OR weight = 5)",),
            (),
            (("gift", 30), ("sale", 60), (None, 240)),
        ),
        (("revenue",), ("EACH(order__tags.tag_name WHERE label__status = 'old')",), (), (("sale", 60), (None, 250))),
        (("orders",), ("EACH(order__tags.tag_name WHERE weight = 99)",), (), ((None, 5),)),
        # One link further. Order 1 has two toys, and a box without a category. NULL is only for orders that have none.
        (("revenue",), (_CATEGORY,), (), (("toys", 30), ("office", 60), (None, 240))),
        (
            ("revenue",),
            ("EACH(order__items.product__category WHERE product = 'doll')",),
            (),
            (("toys", 10), (None, 300)),
        ),
        (
            ("revenue",),
            ("EACH(order__items.product__category WHERE product = 'box' OR product = 'doll')",),
            (),
            (("toys", 10), (None, 300)),
        ),
        # An entity, a number, a true or false value, and a name that is a SQL word.
        (("revenue",), ("EACH(order__tags.label)",), (), (("gift", 30), ("sale", 60), (None, 240))),
        (("orders",), ("EACH(order__tags.weight)",), (), ((1, 4), (3, 1), (5, 2), (None, 1))),
        (("orders",), ("EACH(order__tags.is_heavy)",), (), ((False, 4), (True, 2), (None, 1))),
        (("revenue",), ("EACH(order__order_notes.type)",), (), (("internal", 90), ("public", 80), (None, 220))),
        (("revenue",), ("EACH(order__order_notes.type WHERE type <> 'public')",), (), (("internal", 90), (None, 220))),
        # Through another entity. Customer c1 has up votes and c2 a down vote, for their reviews.
        (("revenue",), ("EACH(customer__reviews.review)",), (), ((1, 30), (2, 120), (None, 160))),
        (("tag_count",), ("EACH(order__customer__reviews.review)",), (), ((1, 5), (2, 1), (None, 2))),
        (
            ("tag_count", "counted_names"),
            ("EACH(order__order_notes.author)",),
            (),
            (("a", 3, 3), (None, 5, 4)),
        ),
        # Two tables. Order 1 has 3 tags and 3 items, and counts once. Order 2 has 2 tags and 2 categories.
        (
            ("revenue", "orders"),
            (_TAG, _CATEGORY),
            (),
            (
                *(("gift", "toys", 30, 2), ("gift", "office", 20, 1), ("sale", "toys", 20, 1)),
                *(("sale", "office", 60, 2), (None, None, 240, 2)),
            ),
        ),
        # Order 4 has an author and no tags, and orders 2 and 3 have tags and no author.
        (
            ("revenue",),
            (_AUTHOR, _TAG),
            (),
            (("a", "gift", 10), (None, "gift", 20), (None, "sale", 60), ("b", None, 80), (None, None, 160)),
        ),
        # Two fields of a tag. Order 2 has a gift tag and a tag with weight 5, but no gift tag with weight 5. The tag of order 5
        # has no name, and order 4 has no tags.
        (
            ("revenue",),
            (_TAG, _WEIGHT),
            (),
            (
                *(("gift", 1, 30), ("gift", 3, 10), ("gift", 5, 10), ("sale", 1, 40), ("sale", 5, 20)),
                *((None, 1, 160), (None, None, 80)),
            ),
        ),
        # The same condition
        (
            ("revenue",),
            ("EACH(order__tags.tag_name WHERE weight::INT > 0)", "EACH(order__tags.weight WHERE weight::INT > 0)"),
            (),
            (
                *(("gift", 1, 30), ("gift", 3, 10), ("gift", 5, 10), ("sale", 1, 40), ("sale", 5, 20)),
                *((None, 1, 160), (None, None, 80)),
            ),
        ),
        # The three tags of order 1 have the same name and the same label.
        (
            ("revenue",),
            (_TAG, "EACH(order__tags.label__status)"),
            (),
            (("gift", "new", 30), ("sale", "old", 60), (None, None, 240)),
        ),
        # The same condition. Without the parentheses around it, the light tags would be used too.
        (
            ("revenue",),
            (
                "EACH(order__tags.weight WHERE weight = 3 OR weight = 5)",
                "each(order__tags.tag_name where weight = 3 OR weight = 5)",
            ),
            (),
            ((3, "gift", 10), (5, "gift", 10), (5, "sale", 20), (None, None, 280)),
        ),
        # Two fields of an item. The product is known for all of them, and the category isn't for the box.
        (
            ("orders",),
            (_CATEGORY, "EACH(order__items.product)"),
            (),
            (("toys", "ball", 2), ("toys", "doll", 1), ("office", "pen", 2), (None, "box", 1), (None, None, 2)),
        ),
        # Different conditions, so the tags can be different ones.
        (
            ("revenue",),
            (_TAG, _HEAVY_TAG),
            (),
            (("gift", "gift", 10), ("gift", "sale", 20), ("sale", "sale", 20), ("sale", None, 40), (None, None, 240)),
        ),
        # Three of them, with a normal group-by. The two fields of a tag don't have to be next to each other.
        (
            ("revenue",),
            (_TAG, _CATEGORY, "order__status", _WEIGHT),
            (_IS_GIFT,),
            (
                *(("gift", "toys", "open", 1, 30), ("gift", "toys", "open", 3, 10), ("gift", "toys", "open", 5, 10)),
                *(
                    ("gift", "office", "open", 1, 20),
                    ("sale", "toys", "open", 5, 20),
                    ("sale", "office", "open", 5, 20),
                ),
            ),
        ),
        # Tags of the order, and reviews of the customer.
        (
            ("revenue",),
            (_TAG, "EACH(customer__reviews.review)"),
            (),
            (("gift", 1, 30), ("sale", 1, 20), ("sale", 2, 40), (None, 2, 80), (None, None, 160)),
        ),
        # Two names for the same customer, so this is about one visit. Customer c1 has two, and no visit to the shop in the app.
        (
            ("views",),
            (
                "EACH(tag__order__customer__visits.page)",
                "EACH(order__customer__visits.device)",
                "EACH(order__customer__visits.page)",
            ),
            (),
            (("home", "app", "home", 2), ("shop", "web", "shop", 2), (None, None, None, 1)),
        ),
        # The order has the customer itself.
        (
            ("revenue",),
            ("EACH(customer__visits.page)", "EACH(order__customer__visits.device)"),
            (),
            (("home", "app", 30), ("shop", "web", 30), (None, None, 280)),
        ),
        # Metrics with different filters, and metrics from metrics.
        (
            ("gift_revenue", "sale_revenue", "revenue"),
            (_TAG,),
            (),
            (("gift", 30, 20, 30), ("sale", 20, 60, 60), (None, None, None, 240)),
        ),
        (("gift_share",), (_TAG,), (), (("gift", 1), ("sale", 1 / 2), (None, None))),
        (("revenue_per_order",), (_TAG,), (), (("gift", 15), ("sale", 30), (None, 120))),
        # The latest day is chosen from all orders. Orders 4 and 5 are from that day.
        (("latest_revenue",), (_TAG,), (), ((None, 240),)),
        (("revenue_to_date",), (_TAG,), (), (("gift", 30), ("sale", 60), (None, 240))),
        # The review of c1 follows order 2, and the one of c2 follows order 4.
        (("review_rate",), (_TAG,), (), (("gift", 1 / 2), ("sale", 1 / 2), (None, 1 / 2))),
    ),
)
def test_result(  # noqa: D103
    engine: EhatEngine,
    it_helpers: IntegrationTestHelpers,
    metric_names: Sequence[str],
    group_by_names: Sequence[str],
    where: Sequence[str],
    expected_rows: Sequence[_Row],
) -> None:
    _check_rows(engine, it_helpers.sql_client, metric_names, where, expected_rows, group_by_names)


_METRIC_NAMES = (
    *("revenue", "orders", "average_amount", "gift_revenue", "gift_share", "revenue_per_order", "latest_revenue"),
    *("revenue_change", "revenue_to_date", "revenue_last_2_days", "daily_orders", "previous_daily_orders"),
    *("review_rate", "sale_review_rate"),
    *("counted_customers", "median_amount"),
    *("average_to_date", "median_to_date", "buyers_to_date", "counted_customers_to_date"),
)
_METRIC_NAMES_THAT_NEED_A_DATE = {"revenue_change", "revenue_last_2_days", "previous_daily_orders"}
_RENDERERS = (
    BigQuerySqlPlanRenderer(),
    ClickHouseSqlPlanRenderer(),
    DatabricksSqlPlanRenderer(),
    DuckDbSqlPlanRenderer(),
    PostgresSQLSqlPlanRenderer(),
    RedshiftSqlPlanRenderer(),
    SnowflakeSqlPlanRenderer(),
)
_IS_DAY_3 = "{{ TimeDimension('metric_time', 'day') }} = '2020-01-03'"


def _get_comparable_rows(
    column_names: Sequence[str], rows: Sequence[_Row], metric_names: Sequence[str]
) -> Mapping[str, _Row]:
    """Return the values of the metrics by the text of the other columns. NULL and 0 are different."""
    key_to_values: dict[str, _Row] = {}
    for row in _sorted_rows(rows):
        name_to_value = dict(zip(column_names, row, strict=True))
        values = tuple(name_to_value.pop(name) for name in metric_names)
        key = str(sorted(name_to_value.items()))
        if key in key_to_values:
            pytest.fail(f"Two rows for {key}")
        # Averages can differ in the last digit.
        key_to_values[key] = tuple(None if value is None else round(float(str(value)), 9) for value in values)
    return key_to_values


def check_same_as_filter_on_the_group(
    engine: EhatEngine,
    it_helpers: IntegrationTestHelpers,
    metric_names: Sequence[str],
    independent_each: Sequence[Tuple[str, ...]],
    group_by_names: Sequence[str],
    where: Sequence[str],
) -> int:
    """Check each row against a query without `EACH` that's filtered by the orders in the group.

    All rows and values have to be the same, and NULL isn't the same as 0. Two kinds of rows need more than the filter:

    - A total of no orders is one row, but a group-by has no row for a group without orders. So these queries are also
      grouped by being in the group, which is the same for all of their rows.
    - A date that was filled in has no order, so it's in none of the filters. As in any group-by, it has NULL as the group.
      It's compared with the rows that have NULL in a query that's grouped by being in a group, without the filter.

    `independent_each` has keys of `_ORDERS_IN_GROUP`. Returns the number of rows.
    """
    each_column_names: Sequence[str] = ()
    actual: list[Tuple[str, Mapping[str, _Row]]] = []
    for level, optimizations in (
        (SqlOptimizationLevel.O0, frozenset[DataflowPlanOptimization]()),
        (SqlOptimizationLevel.O5, frozenset((DataflowPlanOptimization.SOURCE_SCAN,))),
        (SqlOptimizationLevel.O5, DataflowPlanOptimization.all_optimizations()),
    ):
        result = engine.explain(
            EhatQueryRequest.create(
                metric_names=metric_names,
                group_by_names=(*group_by_names, *itertools.chain.from_iterable(independent_each)),
                where_constraints=where,
                time_constraint_start=_DAY_1,
                time_constraint_end=_DAY_3,
                sql_optimization_level=level,
                dataflow_plan_optimizations=optimizations,
            )
        )
        each_column_names = result.overlapping_group_bys
        sql_plan = result.convert_to_sql_plan_result.sql_plan
        for sql in (result.sql_statement.sql, PostgresSQLSqlPlanRenderer().render_sql_plan(sql_plan).sql):
            data_table = it_helpers.sql_client.query(sql)
            actual.append((sql, _get_comparable_rows(data_table.column_names, data_table.rows, metric_names)))

    expected_rows: dict[str, _Row] = {}
    no_groups = (None,) * len(each_column_names)
    for is_in_group, groups in (
        # Goes first, as the row can also have the values of another metric for orders without a group.
        (False, tuple(next(iter(_ORDERS_IN_GROUP[each_names])) for each_names in independent_each)),
        *((True, groups) for groups in itertools.product(*(_ORDERS_IN_GROUP[names] for names in independent_each))),
    ):
        in_group_names = tuple(
            f"order__{_get_group_dimension_name(each_names, group)}"
            for each_names, group in zip(independent_each, groups, strict=True)
        )
        in_group_filters = tuple(f"{{{{ Dimension('{name}') }}}}" for name in in_group_names) if is_in_group else ()
        expected = engine.query(
            EhatQueryRequest.create(
                metric_names=metric_names,
                group_by_names=(*group_by_names, *in_group_names),
                where_constraints=(*where, *in_group_filters),
                time_constraint_start=_DAY_1,
                time_constraint_end=_DAY_3,
                sql_optimization_level=SqlOptimizationLevel.O0,
                dataflow_plan_optimizations=frozenset(),
            )
        ).result_df
        assert expected is not None
        in_group_indexes = tuple(expected.column_names.index(name) for name in in_group_names)
        kept_indexes = tuple(i for i in range(len(expected.column_names)) if i not in in_group_indexes)
        added_values = tuple(itertools.chain.from_iterable(groups)) if is_in_group else no_groups
        expected_rows.update(
            _get_comparable_rows(
                (*(expected.column_names[i] for i in kept_indexes), *each_column_names),
                tuple(
                    (*(row[i] for i in kept_indexes), *added_values)
                    for row in expected.rows
                    if is_in_group or all(row[i] is None for i in in_group_indexes)
                ),
                metric_names,
            )
        )
    for sql, actual_rows in actual:
        if actual_rows != expected_rows:
            differences = {
                key: (expected_rows.get(key, "no row"), actual_rows.get(key, "no row"))
                for key in sorted({*expected_rows, *actual_rows})
                if expected_rows.get(key) != actual_rows.get(key) or (key in expected_rows) != (key in actual_rows)
            }
            pytest.fail(f"Different, as (expected, actual): {differences} from\n{sql}")
    return len(expected_rows)


@pytest.mark.parametrize(
    "independent_each",
    (((_TAG,),), ((_TAG,), (_CATEGORY,)), ((_TAG, _WEIGHT),), ((_TAG,), (_HEAVY_TAG,))),
    ids=("one", "two_tables", "two_fields", "two_conditions"),
)
@pytest.mark.parametrize(
    "metric_names", tuple(zip(_METRIC_NAMES, (*_METRIC_NAMES[1:], _METRIC_NAMES[0]), strict=True)), ids="-".join
)
def test_same_as_filter_on_the_group(
    engine: EhatEngine,
    it_helpers: IntegrationTestHelpers,
    metric_names: Sequence[str],
    independent_each: Sequence[Tuple[str, ...]],
) -> None:
    """Metrics are queried in pairs, as optimizers combine them. The filter has tags, a field and a date in one `OR`."""
    for group_by_names in ((), ("metric_time__day",), ("metric_time__day", "order", "order__status")):
        if len(group_by_names) == 0 and not _METRIC_NAMES_THAT_NEED_A_DATE.isdisjoint(metric_names):
            continue
        # With this filter, the metric needs the fields in the group-by, as it adds dates that have no order.
        if len(group_by_names) == 1 and "daily_orders" in metric_names:
            continue
        row_count = check_same_as_filter_on_the_group(
            engine,
            it_helpers,
            metric_names,
            independent_each,
            group_by_names,
            (f"{_IS_GIFT} OR {_IS_DAY_3} OR {_IS_OPEN}",),
        )
        if row_count == 0:
            pytest.fail("There are no rows to compare")


@pytest.mark.parametrize(
    "metric_name, each, expected_rows",
    (
        # User 1 invited user 2, who has a low balance, and user 3.
        ("balance", "EACH(user__invited_users.balance_group)", (("low", 10), ("high", 10), (None, 60))),
        ("balance", "EACH(inviter__notes.color)", (("red", 60), (None, 10))),
        ("balance", "EACH(user__sales.buyer)", ((2, 10), (3, 20), (None, 40))),
        ("balance", "EACH(user__sales.buyer__balance_group)", (("low", 10), ("high", 20), (None, 40))),
        ("sale_count", "EACH(buyer__sales.item)", (("lamp", 1), (None, 1))),
        ("sale_count", "EACH(buyer__inviter__notes.color)", (("red", 2),)),
    ),
)
def test_roles(
    roles_engine: EhatEngine,  # noqa: F811
    it_helpers: IntegrationTestHelpers,
    metric_name: str,
    each: str,
    expected_rows: Sequence[_Row],
) -> None:
    """Uses the tables of `test_exists_filters_with_roles`."""
    _check_rows(roles_engine, it_helpers.sql_client, (metric_name,), (), expected_rows, (each,))


def test_roles_with_different_rows(roles_engine: EhatEngine, it_helpers: IntegrationTestHelpers) -> None:  # noqa: F811
    """Both are notes of an inviter, but of different people, so the conditions can be written in different ways."""
    _check_rows(
        roles_engine,
        it_helpers.sql_client,
        ("sale_count",),
        (),
        (("red", "red", 1), ("red", None, 1)),
        (
            "EACH(buyer__inviter__notes.color WHERE color = 'red')",
            "EACH(seller__inviter__notes.color WHERE color='red')",
        ),
    )


@pytest.mark.parametrize(
    "metric_name, each, name",
    (
        # A user is one of the users that the inviter invited.
        ("balance", "EACH(inviter__invited_users.balance_group)", "user__balance_group"),
        ("sale_count", "EACH(buyer__purchases.item)", "sale__item"),
    ),
)
def test_roles_with_one_row(
    roles_engine: EhatEngine,  # noqa: F811
    metric_name: str,
    each: str,
    name: str,
) -> None:
    """The name of the normal group-by is in the error."""
    with pytest.raises(InvalidQueryException, match=f"already has one of(.|\n)*`{name}`, in a separate query"):
        roles_engine.explain(EhatQueryRequest.create(metric_names=(metric_name,), group_by_names=(each,)))


def test_filled_dates(engine: EhatEngine, it_helpers: IntegrationTestHelpers) -> None:
    """As in other group-bys, a date without orders is 0 in the row with NULL, and the other groups have no row for it."""
    day_4 = datetime.datetime(2020, 1, 4)
    _check_rows(
        engine,
        it_helpers.sql_client,
        ("daily_orders",),
        (),
        (
            *((_DAY_1, "gift", 1), (_DAY_2, "gift", 1), (_DAY_2, "sale", 2)),
            *((_DAY_3, None, 2), (day_4, None, 0)),
        ),
        ("metric_time__day", _TAG),
        last_day=day_4,
    )


@pytest.mark.parametrize(
    "group_by_names, order_by_names, limit, expected_rows",
    (
        ((_TAG,), (f"-{_TAG}",), None, (("sale", 60), ("gift", 30), (None, 240))),
        ((_TAG,), ("-revenue",), 2, ((None, 240), ("sale", 60))),
        # The condition is optional if it's clear.
        ((_HEAVY_TAG,), (f"-{_TAG}",), 1, (("sale", 20),)),
        ((_HEAVY_TAG,), (f"-{_HEAVY_TAG}",), 1, (("sale", 20),)),
        ((_HEAVY_TAG,), ("-each( Order__Tags.tag_name where weight > 2 )",), 1, (("sale", 20),)),
        ((_HEAVY_TAG, _CATEGORY), (f"-{_TAG}", _CATEGORY), 2, (("sale", "office", 20), ("sale", "toys", 20))),
        ((_TAG, _WEIGHT), (f"-{_WEIGHT}", _TAG), 2, (("gift", 5, 10), ("sale", 5, 20))),
        # The same field with two conditions. Without a condition, it's the one that has none.
        ((_HEAVY_TAG, _TAG), (_HEAVY_TAG, f"-{_TAG}"), 2, (("gift", "gift", 10), ("sale", "sale", 20))),
        ((_TAG, _HEAVY_TAG), (f"-{_HEAVY_TAG}", f"-{_TAG}"), 2, (("sale", "sale", 20), ("gift", "sale", 20))),
    ),
)
def test_order_by(
    engine: EhatEngine,
    group_by_names: Sequence[str],
    order_by_names: Sequence[str],
    limit: Optional[int],
    expected_rows: Sequence[_Row],
) -> None:
    """Checks the order of the rows."""
    result = engine.query(
        EhatQueryRequest.create(
            metric_names=("revenue",), group_by_names=group_by_names, order_by_names=order_by_names, limit=limit
        )
    ).result_df
    if result is None or tuple(result.rows) != tuple(expected_rows):
        pytest.fail(f"Expected {expected_rows}, got {result}")


@pytest.mark.parametrize(
    "group_by_names, expected_names",
    (
        (("order__status",), ()),
        (("order__status", _HEAVY_TAG), ("each_order__tags__tag_name",)),
        (
            (_TAG, _CATEGORY, "order__status", _WEIGHT),
            ("each_order__tags__tag_name", "each_order__items__product__category", "each_order__tags__weight"),
        ),
        # A field with more than one condition.
        (
            (_TAG, _HEAVY_TAG, "EACH(order__tags.tag_name WHERE weight > 3)"),
            ("each_order__tags__tag_name", "each_order__tags__tag_name__2", "each_order__tags__tag_name__3"),
        ),
    ),
)
def test_overlapping_group_bys(
    engine: EhatEngine, group_by_names: Sequence[str], expected_names: Tuple[str, ...]
) -> None:
    """The names are the columns in the result, in the same order."""
    request = EhatQueryRequest.create(metric_names=("revenue",), group_by_names=group_by_names)
    result = engine.query(request)
    assert result.result_df is not None
    column_names = tuple(name for name in result.result_df.column_names if name.startswith("each_"))
    for names in (result.overlapping_group_bys, engine.explain(request).overlapping_group_bys, column_names):
        if names != expected_names:
            pytest.fail(f"Expected {expected_names}, got {names}")


def test_saved_query(engine: EhatEngine) -> None:
    """Order 1 has a heavy gift tag, and order 2 a heavy sale tag. Order 3 only has a light one."""
    result = engine.query(EhatQueryRequest.create(saved_query_name="revenue_by_tag")).result_df
    if result is None or tuple(result.rows) != (("sale", 20), ("gift", 10), (None, 40)):
        pytest.fail(f"Unexpected result: {result}")


def test_saved_query_with_two_each(engine: EhatEngine) -> None:
    """Orders by the category and then by the tag."""
    result = engine.query(EhatQueryRequest.create(saved_query_name="revenue_by_tag_and_category")).result_df
    expected_rows = (("sale", "toys", 20), ("gift", "toys", 30), ("sale", "office", 60), ("gift", "office", 20))
    if result is None or tuple(result.rows) != expected_rows:
        pytest.fail(f"Expected {expected_rows}, got {result}")


_ONE_FORM = "Write EACH\\(order__tags.tag_name\\)"


@pytest.mark.parametrize(
    "metric_names, group_by_names, message",
    (
        # Written like a normal field.
        (("revenue",), ("order__tag_name",), "group by:\\s+EACH\\(order__tags.tag_name\\)"),
        (("gift_share",), ("order__tags__tag_name",), "group by:\\s+EACH\\(order__tags.tag_name\\)"),
        # A date can only be used in a filter.
        (("revenue",), ("order__tagged_at__month",), "EXISTS\\(order__tags WHERE tagged_at"),
        (("revenue",), ("EACH(order__tags.tagged_at)",), "can't group by a date yet(.|\n)*: tag_name, weight"),
        (("revenue",), ("EACH(order__tags, tag_name)",), _ONE_FORM),
        (("revenue",), ("EACH(order__tags)",), _ONE_FORM),
        (("revenue",), ("EACH(order__tags.tag_name) DESC",), _ONE_FORM),
        (("revenue",), ("EACH(order__tag.tag_name)",), "There is no `order__tag`. EACH can be used with `order__tags`"),
        (("revenue",), ("EACH(tags.tag_name)",), "needs the entity"),
        (("revenue",), ("EACH(order__tags.nme)",), "`order__tags` has no `nme`(.|\n)*: tag_name, weight"),
        (("revenue",), ("EACH(order__tags.tag_name WHERE status = 'open')",), "status can't be used here"),
        (("revenue",), ("EACH(order__tags.tag_name WHERE COUNT(*) > 1)",), "can't have an aggregation"),
        (("revenue",), ("EACH(order__tags.tag_name WHERE {{ Dimension('x') }})",), "in EACH by their name"),
        (("revenue",), ("EXISTS(order__tags WHERE weight > 2)",), "In a group-by, write EACH\\(order__tags"),
        # As for other group-bys that are listed twice.
        (("revenue",), (_TAG, _TAG), "duplicate output column(.|\n)*each_order__tags__tag_name"),
        (("revenue",), (_HEAVY_TAG, _HEAVY_TAG), "duplicate output column"),
        # It isn't clear if both are about the same tag.
        *(
            (
                ("revenue",),
                (f"EACH(order__tags.tag_name WHERE {condition})", f"EACH(order__tags.weight WHERE {other_condition})"),
                "only differ in spaces, or in upper and lower case",
            )
            for condition, other_condition in (
                ("weight::INT > 0", "weight::int > 0"),
                ("weight > 1.E-3", "weight > 1.e-3"),
                ("weight > 0. AND weight < 6", "weight > 0. and weight < 6"),
                ("NET.HOST(tag_name) = 'x'", "net.host(tag_name) = 'x'"),
                ("tag_name NOT IN ($$men's$$, $$women's$$)", "tag_name NOT IN ($$men's$$,$$women's$$)"),
                ('"Weight" > 0', '"weight" > 0'),
                ("tag_name = 'gift'", "tag_name = 'Gift'"),
                # A lower-case sigma looks different at the end of a word.
                ("tag_name <> 'εντός ΕΕ'", "tag_name <> 'ΕΝΤΌΣ ΕΕ'"),
            )
        ),
        *(
            (
                (metric_name,),
                (f"EACH({path}.page WHERE page <> 'x')", "EACH(order__customer__visits.device WHERE page<>'x')"),
                "only differ in spaces, or in upper and lower case",
            )
            for metric_name, path in (("views", "tag__order__customer__visits"), ("revenue", "customer__visits"))
        ),
        # Each of them is checked.
        (
            ("revenue",),
            (_TAG, "EACH(customer__orders.status)"),
            "`revenue` already has one(.|\n)* `order__status`, in a",
        ),
        (("revenue",), (_TAG, "EACH(order__tags.tagged_at)"), "can't group by a date yet"),
        # Every metric needs the order.
        (("reviews",), (_TAG,), "`reviews` has no `order`, so it can't be grouped by `order__tags`"),
        (("revenue", "reviews"), (_TAG,), "`reviews` has no `order`, so it can't be grouped by `order__tags`"),
        # A tag would count under each of the tags of its order.
        (("tag_count",), (_TAG,), "`tag_count` already has one(.|\n)* `tag__tag_name`, in a separate query"),
        (("revenue", "tag_count"), (_TAG,), "`tag_count` already has one(.|\n)* `tag__tag_name`, in a separate"),
        (
            ("tag_count",),
            ("EACH(order__tags.label)",),
            "`tag_count` already has one(.|\n)* `tag__label`, in a separate",
        ),
        (("tag_count",), ("EACH(order__tags.tag)",), "`tag_count` already has one(.|\n)* `tag`, in a separate"),
        (("tag_count",), ("EACH(order__tags.tagged_at)",), "`tag_count` already has one(.|\n)* `tag__tagged_at`, in a"),
        (("views",), ("EACH(tag__order__tags.label__status)",), "`views` already has one(.|\n)* `label__status`, in a"),
        (("views",), ("EACH(tag__order__tags.tag_name)",), "`views` already has one(.|\n)* `tag__tag_name`, in a"),
        (("revenue",), ("EACH(customer__orders.status)",), "`revenue` already has one(.|\n)* `order__status`, in a"),
        ((), (_TAG,), "EACH needs a metric. To list the values, group by `tag__tag_name`"),
        ((), (_CATEGORY,), "EACH needs a metric. To list the values, group by `product__category`"),
    ),
)
def test_invalid_group_by(
    engine: EhatEngine, metric_names: Sequence[str], group_by_names: Sequence[str], message: str
) -> None:
    """These are found when the query is parsed, without a plan."""
    with pytest.raises(InvalidQueryException, match=message):
        engine._query_parser.parse_and_validate_query(metric_names=metric_names, group_by_names=group_by_names)


@pytest.mark.parametrize(
    "parameter_name, value, message",
    (
        ("order_by_names", _CATEGORY, "does not match exactly one of the query items"),
        # It isn't clear which condition is meant.
        ("order_by_names", _HEAVY_TAG, "does not match exactly one of the query items"),
        ("order_by_names", "EACH(order__tags)", _ONE_FORM),
    ),
)
def test_invalid_use(engine: EhatEngine, parameter_name: str, value: str, message: str) -> None:  # noqa: D103
    with pytest.raises(InvalidQueryException, match=message):
        engine._query_parser.parse_and_validate_query(
            metric_names=("revenue",), group_by_names=(_TAG,), **{parameter_name: (value,)}  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("metric_name", ("tag_count", "views"))
@pytest.mark.parametrize("name", ("tag", "tag__tag_name", "tag__tagged_at", "tag__label", "label__status"))
def test_suggested_group_by(engine: EhatEngine, metric_name: str, name: str) -> None:
    """The names in the errors for these metrics can be used."""
    engine.query(EhatQueryRequest.create(metric_names=(metric_name,), group_by_names=(name,)))


def test_unclear_order_by(engine: EhatEngine) -> None:
    """Without the condition, it could be both of them."""
    light_tag = "EACH(order__tags.tag_name WHERE weight < 2)"
    message = re.escape(
        f"{_TAG} in the order-by isn't clear. Write it as in the group-by: {_HEAVY_TAG} or {light_tag}."
    )
    with pytest.raises(InvalidQueryException, match=message):
        engine.explain(
            EhatQueryRequest.create(
                metric_names=("revenue",), group_by_names=(_HEAVY_TAG, light_tag), order_by_names=(f"-{_TAG}",)
            )
        )


def test_almost_the_same_condition_in_order_by(engine: EhatEngine) -> None:
    """The error says what to write."""
    order_by_name = "EACH(order__tags.tag_name WHERE Weight>2)"
    message = re.escape(f"{order_by_name} in the order-by isn't clear. Write it as in the group-by: {_HEAVY_TAG}.")
    with pytest.raises(InvalidQueryException, match=message):
        engine.explain(
            EhatQueryRequest.create(
                metric_names=("revenue",), group_by_names=(_HEAVY_TAG,), order_by_names=(f"-{order_by_name}",)
            )
        )


def test_field_in_two_models(it_helpers: IntegrationTestHelpers) -> None:
    """A field one link further isn't clear if two models have it. The list leaves it out, and models with partitions."""
    manifest_yaml = (
        _create_manifest_yaml()
        + """---
semantic_model:
  name: more_products
  node_relation: {schema_name: $schema, alias: fo_products}
  primary_entity: other_product
  entities: [{name: product, type: unique, expr: product_id}]
  dimensions: [{name: category, type: categorical}]
---
semantic_model:
  name: tag_history
  node_relation: {schema_name: $schema, alias: fo_order_tags}
  primary_entity: tag_change
  entities: [{name: order, type: foreign, expr: order_id}]
  dimensions:
    - {name: tag_name, type: categorical}
    - {name: changed_at, type: time, expr: tagged_at, is_partition: true, type_params: {time_granularity: day}}
"""
    )
    engine = _create_engine(it_helpers, manifest_yaml)
    for name, message in (
        (_CATEGORY, "`product__category` isn't clear"),
        ("EACH(order__tag_history.tag_name)", "`tag_history` has partitions"),
    ):
        with pytest.raises(InvalidQueryException, match=message):
            engine.explain(EhatQueryRequest.create(metric_names=("orders",), group_by_names=(name,)))
    listed_names = [group_by.name for group_by in engine.list_group_bys(metric_names=["orders"])]
    item_names = {name for name in listed_names if "order__items" in name or "tag_history" in name}
    if item_names != {"EACH(order__items.item)", "EACH(order__items.product)"}:
        pytest.fail(f"Unexpected names: {item_names}")


@pytest.mark.parametrize(
    "new_dimension, can_be_used",
    (
        ("{name: label_group, type: categorical}", True),
        ("{name: label_group, type: categorical, is_partition: true}", False),
        (
            "{name: valid_from, type: time, type_params: {time_granularity: day, validity_params: {is_start: true}}}",
            False,
        ),
    ),
)
def test_linked_model_that_needs_more_than_the_entity(
    it_helpers: IntegrationTestHelpers, new_dimension: str, can_be_used: bool
) -> None:
    """A model with partitions or validity windows can't be used through a link either, and isn't in the list."""
    manifest_yaml = _create_manifest_yaml().replace("{name: label_group, type: categorical}", new_dimension)
    engine = _create_engine(it_helpers, manifest_yaml)
    name = "EACH(order__tags.label__status)"
    request = EhatQueryRequest.create(metric_names=("revenue",), group_by_names=(name,))
    if can_be_used:
        engine.explain(request)
    else:
        with pytest.raises(InvalidQueryException, match="`order__tags` has no `label__status`"):
            engine.explain(request)
    listed_names = {group_by.name for group_by in engine.list_group_bys(metric_names=["revenue"])}
    if _TAG not in listed_names or (name in listed_names) != can_be_used:
        pytest.fail(f"Unexpected names: {sorted(listed_names)}")


def test_definition_of_the_columns(engine: EhatEngine) -> None:
    """The columns say which field they have. A field of a linked model is defined there."""
    instances = engine.explain(
        EhatQueryRequest.create(metric_names=("revenue",), group_by_names=(_TAG, _CATEGORY))
    ).convert_to_sql_plan_result.instance_set.dimension_instances
    definitions = {
        instance.spec.dunder_name: tuple(
            (reference.semantic_model_name, reference.element_name) for reference in instance.defined_from
        )
        for instance in instances
    }
    if definitions != {
        "each_order__tags__tag_name": (("order_tags", "tag_name"),),
        "each_order__items__product__category": (("products", "category"),),
    }:
        pytest.fail(f"Unexpected definitions: {definitions}")


def test_queried_models(engine: EhatEngine) -> None:
    """The query and its dataflow plan include the models that are only read for the groups."""
    query_models = engine._query_parser.parse_and_validate_query(
        metric_names=("revenue",), group_by_names=(_CATEGORY,)
    ).queried_semantic_models
    plan_models = engine.explain(
        EhatQueryRequest.create(metric_names=("revenue",), group_by_names=(_CATEGORY,))
    ).dataflow_plan.source_semantic_models
    for models in (query_models, plan_models):
        if {model.semantic_model_name for model in models} != {"orders", "items", "products"}:
            pytest.fail(f"Unexpected models: {models}")


@pytest.mark.parametrize(
    "metric_names, condition, expected_count",
    (
        # Metrics of the same orders are added up in one pass.
        (("revenue", "orders", "average_amount"), "weight = 1", 1),
        # This one compares two days of the same subquery.
        (("revenue_change",), "weight = 1", 1),
        # A random condition has a new result for each use, as in a filter.
        (("revenue_change",), "weight > RANDOM()", 2),
    ),
)
def test_reads_of_the_groups(
    engine: EhatEngine, metric_names: Sequence[str], condition: str, expected_count: int
) -> None:
    """The groups are joined as few times as the metrics are aggregated."""
    sql = engine.explain(
        EhatQueryRequest.create(
            metric_names=metric_names,
            group_by_names=("metric_time__day", f"EACH(order__tags.tag_name WHERE {condition})"),
        )
    ).sql_statement.sql
    if sql.count(condition) != expected_count:
        pytest.fail(f"Expected the condition {expected_count} times in\n{sql}")


@pytest.mark.parametrize("renderer", _RENDERERS, ids=lambda renderer: renderer.__class__.__name__)
@pytest.mark.parametrize("level", (SqlOptimizationLevel.O0, SqlOptimizationLevel.O5))
def test_rendered_groups(engine: EhatEngine, renderer: DefaultSqlPlanRenderer, level: SqlOptimizationLevel) -> None:
    """All engines quote the names that are SQL words. Only DuckDB and the SQL for PostgreSQL can run here."""
    sql_plan = engine.explain(
        EhatQueryRequest.create(
            metric_names=("revenue",),
            group_by_names=(
                "EACH(order__order_notes.type WHERE type <> 'internal')",
                "EACH(order__order_notes.author WHERE type <> 'internal')",
            ),
            sql_optimization_level=level,
        )
    ).convert_to_sql_plan_result.sql_plan
    sql = renderer.render_sql_plan(sql_plan).sql
    # e.g. `("type" <> 'internal') AND ("type" IS NOT NULL OR author IS NOT NULL)` and `order_notes."type" AS each_order__order_notes__type`
    for pattern in (
        r"\(([`\"])type\1 <> 'internal'\) AND \(([`\"])type\2 IS NOT NULL OR author IS NOT NULL\)",
        r"\w+\.([`\"])type\1 AS each_order__order_notes__type",
    ):
        if re.search(pattern, sql, re.IGNORECASE) is None:
            pytest.fail(f"Expected {pattern} in\n{sql}")


@pytest.mark.parametrize(
    "metric_names",
    (
        *(("revenue",), ("daily_orders",), ("review_rate",), ("tag_count",), ("views",), ("reviews",)),
        *(("revenue", "tag_count"), ("revenue", "reviews"), ("tag_count", "views"), ("revenue", "orders")),
    ),
    ids="-".join,
)
def test_listed_group_bys(engine: EhatEngine, metric_names: Sequence[str]) -> None:
    """The list has an `EACH(...)` if the query accepts it, and each of them is marked."""
    group_bys = engine.list_group_bys(metric_names=list(metric_names))
    listed_names = {group_by.name for group_by in group_bys if group_by.groups_can_overlap}
    if listed_names != {group_by.name for group_by in group_bys if "EACH" in str(group_by)}:
        pytest.fail(f"Not all of these are marked: {group_bys}")

    # All fields, and the longer paths that other metrics have.
    possible_names = {
        f"EACH({path}.{field.name})"
        for path, collections in engine._semantic_manifest_lookup.collection_lookup._path_to_collections.items()
        for field in collections[0].fields
    }
    for metric_name in ("revenue", "tag_count", "views", "reviews"):
        possible_names.update(
            group_by.name for group_by in engine.list_group_bys([metric_name]) if group_by.groups_can_overlap
        )
    accepted_names = set()
    for name in possible_names:
        try:
            engine._query_parser.parse_and_validate_query(metric_names=metric_names, group_by_names=(name,))
        except InvalidQueryException:
            continue
        accepted_names.add(name)
    # An entity can have a shorter or longer name too, e.g. `order__customer` for `customer`. The list has one of them.
    for name, listed_name in itertools.product(accepted_names - listed_names, listed_names):
        path, listed_path = name.removeprefix("EACH("), listed_name.removeprefix("EACH(")
        if path.endswith(f"__{listed_path}") or listed_path.endswith(f"__{path}"):
            accepted_names.discard(name)
    if listed_names != accepted_names:
        pytest.fail(
            f"Listed: {sorted(listed_names - accepted_names)}, accepted: {sorted(accepted_names - listed_names)}"
        )


def test_listed_group_by(engine: EhatEngine) -> None:
    """Describes the field, and uses names that can be pasted. Without metrics, `EACH` can't be used."""
    (category,) = (item for item in engine.list_group_bys(metric_names=["revenue"]) if item.name == _CATEGORY)
    model = category.semantic_model_reference
    if category.default_search_and_sort_attribute != _CATEGORY or model != SemanticModelReference("products"):
        pytest.fail(f"Unexpected item: {category}")
    if any(item.groups_can_overlap for item in engine.list_group_bys()):
        pytest.fail("EACH needs a metric")


def test_field_with_two_names(engine: EhatEngine) -> None:
    """Some warehouses reject a subquery with two columns of the same name, so the page is only there once."""
    group_by_names = ("EACH(tag__order__customer__visits.page)", "EACH(order__customer__visits.page)")
    sql = engine.explain(
        EhatQueryRequest.create(metric_names=("views",), group_by_names=group_by_names)
    ).sql_statement.sql
    if sql.count("page IS NOT NULL") != 1 or "page IS NOT NULL OR" in sql:
        pytest.fail(f"Expected one column for the page in\n{sql}")


def test_dimension_values(engine: EhatEngine) -> None:  # noqa: D103
    values = engine.get_dimension_values(metric_names=["revenue"], get_group_by_values=_TAG)
    if set(values) != {"None", "gift", "sale"}:
        pytest.fail(f"Unexpected values: {values}")


def test_different_groups_are_not_combined(engine: EhatEngine) -> None:
    """Optimizers combine nodes that are functionally identical."""
    nodes = []
    for each in (_TAG, _TAG, _HEAVY_TAG):
        plan = engine.explain(
            EhatQueryRequest.create(
                metric_names=("revenue",), group_by_names=(each,), dataflow_plan_optimizations=frozenset()
            )
        ).dataflow_plan
        node = plan.sink_node
        while node.id_prefix() is not JoinToEachNode.id_prefix():
            (node,) = node.parent_nodes
        nodes.append(node)
    if not nodes[0].functionally_identical(nodes[1]) or nodes[0].functionally_identical(nodes[2]):
        pytest.fail("Only nodes with the same condition are identical")


def test_time_range_of_a_parsed_query(engine: EhatEngine) -> None:
    """The time range can be changed after the query is parsed."""
    query_spec = engine._query_parser.parse_and_validate_query(
        metric_names=("revenue",), group_by_names=(_TAG,)
    ).query_spec
    if len(query_spec.each_group_bys) == 0 or query_spec.with_time_range_constraint(None) != query_spec:
        pytest.fail(f"Unexpected query: {query_spec}")
