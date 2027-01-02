"""Tests dimensions of an order that are calculated from its tags, such as `{measure: gift_tags, entity: order}`.

`test_aggregations.py` has the other ways to calculate a value.

The orders and tags are the ones in `test_exists_filters.py`. Items 1 and 2 are from order 1, item 3 is from order 4, and item
4 has no order:

    item  order  amount
    1     1      5
    2     1      7
    3     4      11
    4     NULL   13
"""

from __future__ import annotations

import datetime
import logging
import re
from collections.abc import Iterator, Sequence

import pytest
from ehat_semantics.errors.error_classes import SemanticManifestConfigurationError, UnableToSatisfyQueryError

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
from ehat_semantic_interfaces.type_enums import AggregationType
from tests_ehat.integration.conftest import IntegrationTestHelpers
from tests_ehat.integration.query_output.test_exists_filters import (
    _DAY_1,
    _DAY_2,
    _DAY_3,
    _MANIFEST_YAML,
    _UNTIL_DAY_4,
    _check_rows,
    _create_engine,
    _Row,
)
from tests_ehat.integration.query_output.test_exists_filters import (  # noqa: F401
    engine as engine_without_aggregated_dimensions,
)
from tests_ehat.integration.query_output.test_exists_filters_with_roles import engine as engine_with_roles  # noqa: F401

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.duckdb_only

_ORDER_STATUS = "    - {name: status, type: categorical}\n---\nsemantic_model:\n  name: order_tags\n"
_ORDER_DIMENSIONS = """    # To compare with `is_gift`.
    - {name: is_order_1_or_2, type: categorical, expr: "order_id IN (1, 2)"}
    # For the warehouse. The `amount` is a column of the orders.
    - {name: sql_of_the_warehouse, type: categorical, expr: "EXISTS (SELECT 1 FROM $schema.fo_order_tags WHERE tag_id * 40 = amount)"}
"""
_TAG_NAME = "    - {name: tag_name, type: categorical}\n"
_TAG_COUNT = '    - {name: tag_count, expr: "1", agg: sum, create_metric: true}\n'
_TAG_MEASURES = """    - {name: gift_tags, agg: any, expr: "tag_name = 'gift'"}
    - {name: any_tags, agg: any, expr: "TRUE"}
    - {name: recent_tags, agg: any, expr: "tagged_at >= '2020-03-01'"}
"""
_TAG_DIMENSIONS = """    - {name: is_gift, type: categorical, measure: gift_tags, entity: order}
    - {name: has_tag, type: categorical, measure: any_tags, entity: order}
    - {name: is_popular, type: categorical, measure: recent_tags, entity: label}
"""
_NOTE_TYPE = "    - {name: type, type: categorical}\n"
_HAS_PUBLIC_NOTE = """    - {name: has_public_note, type: categorical, measure: public_notes, entity: order}
  measures:
    - {name: public_notes, agg: any, expr: note_id > 0, where: type = 'public'}
"""
_REVIEWED_AT = "    - {name: reviewed_at, type: time, type_params: {time_granularity: day}}\n"
_REVIEW_COUNT = '    - {name: reviews, expr: "1", agg: sum, create_metric: true}\n'
_ANY_REVIEWS = "    - {name: any_reviews, agg: any, expr: true}\n"
_HAS_REVIEW = "    - {name: has_review, type: categorical, measure: any_reviews, entity: customer}\n"
_MANIFEST_WITH_DIMENSIONS_YAML = (
    _MANIFEST_YAML.replace(_ORDER_STATUS, _ORDER_DIMENSIONS + _ORDER_STATUS)
    .replace(_TAG_COUNT, _TAG_COUNT + _TAG_MEASURES)
    .replace(_TAG_NAME, _TAG_NAME + _TAG_DIMENSIONS)
    .replace(_NOTE_TYPE, _NOTE_TYPE + _HAS_PUBLIC_NOTE)
    .replace(_REVIEW_COUNT, _REVIEW_COUNT + _ANY_REVIEWS)
    .replace(_REVIEWED_AT, _REVIEWED_AT + _HAS_REVIEW)
    + """---
semantic_model:
  name: items
  node_relation: {schema_name: $schema, alias: fo_items}
  defaults: {agg_time_dimension: sold_at}
  entities:
    - {name: item, type: primary, expr: item_id}
    - {name: order, type: foreign, expr: order_id}
  measures:
    - {name: item_amount, expr: amount, agg: sum, create_metric: true}
  dimensions:
    - {name: sold_at, type: time, expr: "TIMESTAMP '2020-01-01'", type_params: {time_granularity: day}}
---
metric:
  name: daily_item_amount
  type: simple
  type_params:
    measure: {name: item_amount, join_to_timespine: true, fill_nulls_with: 0}
---
metric:
  name: gift_dimension_revenue
  type: simple
  type_params: {measure: revenue}
  filter: "{{ Dimension('order__is_gift') }}"
---
metric:
  name: gift_dimension_share
  type: ratio
  type_params:
    numerator: {name: revenue, alias: gift_part, filter: "{{ Dimension('order__is_gift') }}"}
    denominator: {name: revenue}
"""
)

_IS_GIFT = "{{ Dimension('order__is_gift') }}"
_TAG = "EACH(order__tags.tag_name)"
_DAYS_1_AND_2 = "{{ TimeDimension('metric_time', 'day') }} BETWEEN '2020-01-01' AND '2020-01-02'"
_IS_ORDER_1_OR_2 = "{{ Dimension('order__is_order_1_or_2') }}"


@pytest.fixture(autouse=True)
def fail_if_an_optimizer_fails(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    """If an optimizer raises an exception, the engine logs it and uses SQL with fewer optimizations instead."""
    yield
    if any("Got an exception" in x.getMessage() for x in caplog.get_records("call")):
        pytest.fail("An optimizer failed")


@pytest.fixture
def engine(
    engine_without_aggregated_dimensions: EhatEngine, it_helpers: IntegrationTestHelpers  # noqa: F811
) -> Iterator[EhatEngine]:
    """An engine for the tables in the description of this file."""
    table = f"{it_helpers.source_schema}.fo_items"
    it_helpers.sql_client.execute(f"DROP TABLE IF EXISTS {table}")
    it_helpers.sql_client.execute(
        f"CREATE TABLE {table} AS SELECT * FROM (VALUES (1, 1, 5), (2, 1, 7), (3, 4, 11), (4, NULL, 13)) "
        "AS t (item_id, order_id, amount)"
    )
    yield _create_engine(it_helpers, _MANIFEST_WITH_DIMENSIONS_YAML)
    it_helpers.sql_client.execute(f"DROP TABLE {table}")


@pytest.fixture
def engine_with_missing_rows(engine: EhatEngine, it_helpers: IntegrationTestHelpers) -> EhatEngine:
    """Adds rows that link to nothing. Item 4 has no order, and the order of item 5 isn't in the table.

    Order 6 is a gift without a customer, and the customer of order 7 isn't in the table. Customer c9 has a review and no
    orders.

        item  order  amount        order  customer  status  amount
        5     99     17            6      NULL      NULL    320
        6     6      19            7      c8        open    640
        7     7      23
    """
    for table_name, rows in (
        ("fo_items", "(5, 99, 17), (6, 6, 19), (7, 7, 23)"),
        (
            "fo_orders",
            "(6, NULL, NULL, 320, TIMESTAMP '2020-01-03'), (7, 'c8', 'open', 640, TIMESTAMP '2020-01-03')",
        ),
        ("fo_order_tags", "(9, 6, 'gift', 1, TIMESTAMP '2020-01-05')"),
        ("fo_customers", "('c9', 'north')"),
        ("fo_reviews", "(3, 'c9', TIMESTAMP '2020-01-05')"),
    ):
        it_helpers.sql_client.execute(f"INSERT INTO {it_helpers.source_schema}.{table_name} VALUES {rows}")
    return engine


@pytest.mark.parametrize(
    "metric_names, group_by_names, where, expected_rows",
    (
        # Order 1 has three gift tags. The groups add up to 5 orders and 310.
        (("orders", "revenue"), ("order__is_gift",), (), ((True, 2, 30), (False, 3, 280))),
        (("average_amount", "buyers"), ("order__is_gift",), (), ((True, 15, 1), (False, 280 / 3, 2))),
        (("revenue",), ("order__has_public_note",), (), ((True, 80), (False, 230))),
        (("revenue",), ("customer__has_review",), (), ((True, 150), (False, 160))),
        # Only `sale` was tagged in March.
        (("revenue",), (), ("EXISTS(order__tags WHERE label__is_popular)",), ((60,),)),
        (("revenue",), (), ("EXISTS(customer__orders WHERE is_gift)",), ((30,),)),
        (("revenue",), ("order__sql_of_the_warehouse",), (), ((True, 280), (False, 30))),
        (("revenue",), (), (_IS_GIFT,), ((30,),)),
        (("revenue",), (), (f"NOT {_IS_GIFT}",), ((280,),)),
        (("revenue",), (), (f"{_IS_GIFT} OR {{{{ Dimension('order__status') }}}} = 'closed'",), ((230,),)),
        # With filters that have an `EXISTS`, for the same tags and for a field that's calculated from them.
        (("revenue",), ("order__is_gift",), ("EXISTS(order__tags WHERE tag_name = 'gift')",), ((True, 30),)),
        (("revenue",), ("order__is_gift",), ("EXISTS(customer__orders WHERE is_gift)",), ((True, 30),)),
        (
            ("gift_revenue", "gift_dimension_revenue", "sale_revenue", "revenue"),
            ("order__is_gift",),
            (),
            ((True, 30, 30, 20, 30), (False, None, None, 40, 280)),
        ),
        (("gift_dimension_share",), (), (), ((30 / 310,),)),
        # Orders 4 and 5 are from the latest day.
        (("latest_revenue",), ("order__is_gift",), (), ((False, 240),)),
        (("revenue_to_date",), ("order__is_gift",), (), ((True, 30), (False, 280))),
        (
            ("revenue_last_2_days",),
            ("metric_time__day", "order__is_gift"),
            (_UNTIL_DAY_4,),
            (
                *((_DAY_1, True, 10), (_DAY_2, True, 30), (_DAY_3, True, 20)),
                *((_DAY_2, False, 40), (_DAY_3, False, 280), (datetime.datetime(2020, 1, 4), False, 240)),
            ),
        ),
        # The review of c1 follows order 2, and the review of c2 follows order 4.
        (("review_rate",), ("order__is_gift",), (), ((True, 1 / 2), (False, 1 / 3))),
        # An item without an order isn't a gift.
        (("item_amount",), ("order__is_gift",), (), ((True, 12), (False, 24))),
        (("item_amount", "revenue"), ("order__is_gift",), (), ((True, 12, 30), (False, 24, 280))),
        # Order 5 has a tag without a name, so its label is missing and isn't popular.
        (("revenue",), (), ("EXISTS(order__tags WHERE NOT label__is_popular)",), ((190,),)),
        # Rows that only exist to fill a date, or for the other metric, have no value.
        (
            ("daily_item_amount",),
            ("metric_time__day", "order__is_gift"),
            (_DAYS_1_AND_2,),
            ((_DAY_1, True, 12), (_DAY_1, False, 24), (_DAY_2, None, 0)),
        ),
        (
            ("daily_item_amount",),
            ("metric_time__day", "order__is_gift"),
            (_DAYS_1_AND_2, f"NOT {_IS_GIFT}"),
            ((_DAY_1, False, 24),),
        ),
        (
            ("item_amount", "revenue"),
            ("order__status", "order__is_gift"),
            (),
            (("open", True, 12, 30), ("open", False, 11, 80), ("closed", False, None, 200), (None, False, 13, None)),
        ),
        # `EACH` with a field that is calculated from other rows. The review of c2 is for both of its orders.
        (("reviews",), ("EACH(customer__orders.is_gift)",), (), ((True, 1), (False, 1))),
        # Order 5 has a tag without a label, which isn't popular. Order 4 has no tags.
        (("revenue",), ("EACH(order__tags.label__is_popular)",), (), ((False, 190), (True, 60), (None, 80))),
        # The same in the condition. c1 only has gift orders, and c2 has none.
        (("reviews",), ("EACH(customer__orders.status WHERE is_gift)",), (), (("open", 1), (None, 1))),
        (
            ("reviews",),
            ("EACH(customer__orders.status WHERE NOT is_gift)",),
            (),
            (("closed", 1), ("open", 1), (None, 1)),
        ),
        # Both ways to group by tags. Only the groups of `EACH` overlap.
        (
            ("gift_dimension_revenue", "revenue", "orders"),
            ("order__is_gift", _TAG),
            (),
            (
                *((True, "gift", 30, 30, 2), (True, "sale", 20, 20, 1)),
                *((False, "sale", None, 40, 1), (False, None, None, 240, 2)),
            ),
        ),
        (("revenue",), (_TAG,), (_IS_GIFT,), (("gift", 30), ("sale", 20))),
        (
            ("review_rate",),
            ("order__is_gift", _TAG),
            (),
            ((True, "gift", 1 / 2), (True, "sale", 1), (False, "sale", None), (False, None, 1 / 2)),
        ),
        (
            ("item_amount",),
            ("order__is_gift", _TAG),
            (),
            ((True, "gift", 12), (False, None, 24)),
        ),
        # The item without an order isn't a gift and has no tags. Its amount is next to the revenue of orders 4 and 5.
        (
            ("item_amount", "revenue"),
            ("order__is_gift", _TAG),
            (),
            ((True, "gift", 12, 30), (True, "sale", None, 20), (False, "sale", None, 40), (False, None, 24, 240)),
        ),
        (("item_amount",), (_TAG,), (f"NOT {_IS_GIFT}",), ((None, 24),)),
        # A filled date has no value for both.
        (
            ("daily_item_amount",),
            ("metric_time__day", "order__is_gift", _TAG),
            (_DAYS_1_AND_2,),
            ((_DAY_1, True, "gift", 12), (_DAY_1, False, None, 24), (_DAY_2, None, None, 0)),
        ),
        # Two `EACH`.
        (
            ("item_amount",),
            ("order__is_gift", _TAG, "EACH(order__tags.weight)", "EACH(order__customer__reviews.review)"),
            (),
            (
                *((True, "gift", weight, 1, 12) for weight in (1, 3, 5)),
                (False, None, None, 2, 11),
                (False, None, None, None, 13),
            ),
        ),
        # Without metrics.
        ((), ("order__is_gift", "order__status"), (), ((True, "open"), (False, "open"), (False, "closed"))),
    ),
)
def test_results(  # noqa: D103
    engine: EhatEngine,
    it_helpers: IntegrationTestHelpers,
    metric_names: Sequence[str],
    group_by_names: Sequence[str],
    where: Sequence[str],
    expected_rows: Sequence[_Row],
) -> None:
    _check_rows(engine, it_helpers.sql_client, metric_names, where, expected_rows, group_by_names)


@pytest.mark.parametrize(
    "metric_names, group_by_names, where, expected_rows",
    (
        (("item_amount",), ("order__is_gift",), (), ((True, 31), (False, 64))),
        # With two joins, the order or the customer can be missing.
        (("item_amount",), ("order__customer__has_review",), (), ((True, 23), (False, 72))),
        (("revenue",), ("customer__has_review",), (), ((True, 150), (False, 1120))),
        # A filter on the orders before the join would make the items of the gift orders look like items without an order.
        (("item_amount",), (), (_IS_GIFT,), ((31,),)),
        (("item_amount",), (), (f"NOT {_IS_GIFT}",), ((64,),)),
        (("item_amount",), (), ("{{ Dimension('order__is_gift') }} = false",), ((64,),)),
        (("item_amount",), (), (f"NOT {_IS_GIFT} OR {{{{ Entity('item') }}}} = 1",), ((69,),)),
        (("item_amount",), ("order__status",), (f"NOT {_IS_GIFT}",), (("open", 34), (None, 30))),
        (("item_amount",), (), ("NOT {{ Dimension('customer__has_review', entity_path=['order']) }}",), ((72,),)),
        (("item_amount", "revenue"), ("order__is_gift",), (f"NOT {_IS_GIFT}",), ((False, 64, 920),)),
        # Used in an `EXISTS`.
        (("item_amount",), (), ("NOT EXISTS(order__customer__orders WHERE is_gift)",), ((83,),)),
        # Without metrics, a row can be missing on both sides of a join. Order 6 is a gift without a customer.
        (
            (),
            ("order__is_gift", "customer__region"),
            (),
            ((True, "east"), (True, None), (False, "west"), (False, "north"), (False, None)),
        ),
        ((), ("customer__region",), (f"NOT {_IS_GIFT}",), (("west",), ("north",), (None,))),
        # With the ID of customer c9, who has no order.
        (
            (),
            ("customer", "customer__region", "order__is_gift"),
            ("{{ Dimension('customer__region') }} = 'north'",),
            (("c9", "north", False),),
        ),
        (
            (),
            ("item", "order__is_gift"),
            ("{{ Entity('item') }} > 3",),
            ((4, False), (5, False), (6, True), (7, False)),
        ),
        # Customer c9 has no order, but is a row with a value. Order 6 has no customer, and the customer of order 7 is missing.
        (
            (),
            ("order", "customer__region", "customer__has_review"),
            (),
            (
                *((1, "east", True), (2, "east", True), (3, "west", True), (4, "west", True), (5, "west", False)),
                *((6, None, False), (7, None, False), (None, "north", True)),
            ),
        ),
    ),
)
def test_missing_rows(  # noqa: D103
    engine_with_missing_rows: EhatEngine,
    it_helpers: IntegrationTestHelpers,
    metric_names: Sequence[str],
    group_by_names: Sequence[str],
    where: Sequence[str],
    expected_rows: Sequence[_Row],
) -> None:
    _check_rows(engine_with_missing_rows, it_helpers.sql_client, metric_names, where, expected_rows, group_by_names)


@pytest.mark.parametrize(
    "metric_names",
    (
        ("daily_orders",),
        ("previous_daily_orders",),
        ("revenue_change",),
        ("review_rate",),
        ("previous_daily_orders", "gift_revenue"),
    ),
    ids=lambda metric_names: "_and_".join(metric_names),
)
@pytest.mark.parametrize(
    "where",
    (
        "$is_gift",
        "NOT $is_gift",
        "$is_gift OR {{ TimeDimension('metric_time', 'day') }} = '2020-01-03'",
        "$is_gift OR EXISTS(order__tags WHERE weight = 1) OR {{ TimeDimension('metric_time', 'day') }} = '2020-01-03'",
    ),
    ids=("gift", "no_gift", "gift_or_day_3", "gift_or_exists_or_day_3"),
)
@pytest.mark.parametrize("is_grouped", (True, False))
def test_same_as_dimension_of_the_orders(
    engine: EhatEngine, it_helpers: IntegrationTestHelpers, metric_names: Sequence[str], where: str, is_grouped: bool
) -> None:
    """The result has to be the same as for a dimension that lists the orders, also for dates without orders."""
    exists_where = (where.replace("$is_gift", _IS_GIFT), _UNTIL_DAY_4)
    exists_group_by_names = ("metric_time__day", *(("order__is_gift",) if is_grouped else ()))
    try:
        expected = engine.query(
            EhatQueryRequest.create(
                metric_names=metric_names,
                group_by_names=("metric_time__day", *(("order__is_order_1_or_2",) if is_grouped else ())),
                where_constraints=(where.replace("$is_gift", _IS_ORDER_1_OR_2), _UNTIL_DAY_4),
            )
        ).result_df
    except UnableToSatisfyQueryError:
        # A date and a field that isn't in the group-by can't be in one filter for a metric that fills missing dates.
        with pytest.raises(UnableToSatisfyQueryError):
            engine.explain(
                EhatQueryRequest.create(
                    metric_names=metric_names, group_by_names=exists_group_by_names, where_constraints=exists_where
                )
            )
        return
    if expected is None or len(expected.rows) == 0:
        pytest.fail("There are no rows to compare")
    _check_rows(engine, it_helpers.sql_client, metric_names, exists_where, expected.rows, exists_group_by_names)


def test_tags_are_only_read_for_queries_that_need_them(engine: EhatEngine) -> None:
    """Otherwise, each query for orders would read all the tags. Without optimizers, the join stays."""
    for metric_name, group_by_name, level, expected_count, other_join_count in (
        ("revenue", "order__status", SqlOptimizationLevel.O5, 0, 0),
        ("revenue", "order__status", SqlOptimizationLevel.O2, 0, 0),
        ("revenue", "order__is_gift", SqlOptimizationLevel.O5, 1, 0),
        ("revenue", "order__is_gift", SqlOptimizationLevel.O2, 1, 0),
        # Only the status needs a join from the items to the orders.
        ("item_amount", "order__status", SqlOptimizationLevel.O5, 0, 1),
        ("item_amount", "order__is_gift", SqlOptimizationLevel.O5, 1, 0),
    ):
        sql = engine.explain(
            EhatQueryRequest.create(
                metric_names=(metric_name,), group_by_names=(group_by_name,), sql_optimization_level=level
            )
        ).sql_statement.sql
        if (
            sql.count(".fo_order_tags") != expected_count
            or sql.count("JOIN") != expected_count + other_join_count
            or "sold_at__" in sql
        ):
            pytest.fail(f"Expected to read the tags {expected_count} times for {group_by_name} with {level} in\n{sql}")


@pytest.mark.parametrize(
    "old, new, message",
    (
        ("expr: amount, agg: average", 'expr: "EXISTS(order__tags)", agg: sum_boolean', "Measure `average_amount`"),
        ("expr: customer_id}\n  measures", 'expr: "EXISTS(order__tags)"}\n  measures', "Entity `customer`"),
        ("order_id IN (1, 2)", "EXISTS(order__tags WHERE tag_name = 'gift') OR amount > 1", "`is_order_1_or_2`"),
        ("order_id IN (1, 2)", "EXISTS(order__tags WHERE", "`is_order_1_or_2`"),
        (
            "{name: ordered_at, type: time,",
            '{name: ordered_at, type: time, expr: "CASE WHEN EXISTS(order__tags) THEN ordered_at END",',
            "Dimension `ordered_at` in semantic model `orders`",
        ),
        (
            "agg: any, expr: \"tag_name = 'gift'\"",
            'agg: max_by, expr: tag_name, agg_params: {order_by: "EXISTS(order__tags)"}',
            "Measure `gift_tags` in semantic model `order_tags`",
        ),
        (
            "where: type = 'public'",
            'where: "EXISTS(order__tags)"',
            "Measure `public_notes` in semantic model `order_notes`",
        ),
        (
            "  name: gift_dimension_revenue\n  type: simple\n  type_params: {measure: revenue}",
            "  name: gift_dimension_revenue\n  type: simple\n  type_params:\n    expr: amount\n    metric_aggregation_params: "
            '{semantic_model: orders, agg: max_by, agg_params: {order_by: "EXISTS(order__tags)"}}',
            "Metric `gift_dimension_revenue`",
        ),
    ),
)
def test_exists_in_expr(it_helpers: IntegrationTestHelpers, old: str, new: str, message: str) -> None:
    """It only works in a filter. The error has the definition to use instead, and is raised when the engine is created."""
    manifest_yaml = _MANIFEST_WITH_DIMENSIONS_YAML.replace(old, new)
    if manifest_yaml == _MANIFEST_WITH_DIMENSIONS_YAML:
        pytest.fail(f"{old} isn't in the manifest")
    with pytest.raises(
        SemanticManifestConfigurationError,
        match=f"{message}(.|\n)*name: is_gift, type: categorical, measure: gift_tags, entity: order",
    ):
        _create_engine(it_helpers, manifest_yaml)


@pytest.mark.parametrize(
    "metric_names, group_by_names, where, expected_models",
    (
        (("revenue",), ("order__is_gift",), (), {"orders", "order_tags"}),
        (("revenue",), (), (_IS_GIFT,), {"orders", "order_tags"}),
        # The tables with a row for each label and customer aren't needed.
        (("revenue",), (), ("EXISTS(order__tags WHERE label__is_popular)",), {"orders", "order_tags"}),
        (("revenue",), ("customer__has_review",), (), {"orders", "reviews"}),
        (("revenue",), (), ("EXISTS(customer__orders WHERE is_gift)",), {"orders", "order_tags"}),
        (("gift_dimension_revenue",), (), (), {"orders", "order_tags"}),
        (("reviews",), ("EACH(customer__orders.is_gift)",), (), {"reviews", "orders", "order_tags"}),
        (("reviews",), ("EACH(customer__orders.status WHERE is_gift)",), (), {"reviews", "orders", "order_tags"}),
        (("reviews",), ("EACH(customer__orders.status)",), (), {"reviews", "orders"}),
        (("revenue",), ("order__status",), (), {"orders"}),
    ),
)
def test_queried_models(
    engine: EhatEngine,
    metric_names: Sequence[str],
    group_by_names: Sequence[str],
    where: Sequence[str],
    expected_models: set[str],
) -> None:
    """The models that are read for the definition are included."""
    query_models = engine._query_parser.parse_and_validate_query(
        metric_names=metric_names, group_by_names=group_by_names, where_constraint_strs=where
    ).queried_semantic_models
    plan_models = engine.explain(
        EhatQueryRequest.create(metric_names=metric_names, group_by_names=group_by_names, where_constraints=where)
    ).dataflow_plan.source_semantic_models
    for models in (query_models, plan_models):
        if {model.semantic_model_name for model in models} != expected_models:
            pytest.fail(f"Expected {expected_models}, got {models}")


def test_listed_dimension(engine: EhatEngine) -> None:
    """It's listed like other dimensions, with the definition."""
    dimensions = {dimension.dunder_name: dimension for dimension in engine.list_dimensions(["revenue"])}
    dimension = dimensions["order__is_gift"]
    if (
        dimension.expr is not None
        or dimension.measure is None
        or (dimension.measure.agg, dimension.measure.expr) != (AggregationType.ANY, "tag_name = 'gift'")
        or dimension.semantic_model_reference != SemanticModelReference("order_tags")
    ):
        pytest.fail(f"Unexpected definition: {dimension}")
    values = engine.get_dimension_values(metric_names=["revenue"], get_group_by_values="order__is_gift")
    if sorted(values) != ["False", "True"]:
        pytest.fail(f"Unexpected values: {values}")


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
@pytest.mark.parametrize("level", (SqlOptimizationLevel.O0, SqlOptimizationLevel.O5))
def test_rendered_match(engine: EhatEngine, renderer: DefaultSqlPlanRenderer, level: SqlOptimizationLevel) -> None:
    """The SQL in the definition is for the columns of the notes, and goes to the warehouse as it is."""
    sql_plan = engine.explain(
        EhatQueryRequest.create(
            metric_names=("revenue",), group_by_names=("order__has_public_note",), sql_optimization_level=level
        )
    ).convert_to_sql_plan_result.sql_plan
    sql = renderer.render_sql_plan(sql_plan).sql
    if "type = 'public'" not in sql or "MAX(CASE" not in re.sub(r"\s+", "", sql).replace("CASEWHEN", "CASE"):
        pytest.fail(f"Expected the condition and the aggregation in\n{sql}")
    if re.search(r"\.[\"`]?order[\"`]? = \w+\.ehat__key\b", sql, re.IGNORECASE) is None:
        pytest.fail(f"Expected a join for the dimension in\n{sql}")
