"""Computing a step once for several steps that read it must not change the rows."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import pytest
from ehat_semantics.sql.sql_exprs import (
    SqlAggregateFunctionExpression,
    SqlColumnAliasReferenceExpression,
    SqlColumnReferenceExpression,
    SqlComparison,
    SqlComparisonExpression,
    SqlExpressionNode,
    SqlFunction,
    SqlIntegerExpression,
    SqlStringExpression,
)
from ehat_semantics.sql.sql_join_type import SqlJoinType
from ehat_semantics.sql.sql_table import SqlTable

from ehat import EhatCompiler
from ehat.engine.ehat_engine import EhatQueryRequest
from ehat.protocols.sql_client import SqlEngine
from ehat.sql.optimizer.optimization_levels import SqlGenerationOptionSet, SqlOptimizationLevel
from ehat.sql.optimizer.shared_steps import SqlSharedStepOptimizer
from ehat.sql.sql_cte_node import SqlCteNode
from ehat.sql.sql_plan import SqlPlan, SqlPlanNode, SqlSelectColumn
from ehat.sql.sql_select_node import SqlJoinDescription, SqlSelectStatementNode
from ehat.sql.sql_table_node import SqlTableNode
from ehat_semantic_interfaces.parsing.dir_to_model import parse_yaml_files_to_validation_ready_semantic_manifest
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from tests_ehat.integration.conftest import IntegrationTestHelpers

logger = logging.getLogger(__name__)


def _column(table_alias: str, column_name: str) -> SqlExpressionNode:
    return SqlColumnReferenceExpression.from_column_reference(table_alias, column_name)


def _aggregate(function: SqlFunction, column_name: str = "booking_value") -> SqlExpressionNode:
    return SqlAggregateFunctionExpression.create(function, (_column("t", column_name),))


def _step(
    it_helpers: IntegrationTestHelpers,
    values: Mapping[str, SqlExpressionNode],
    is_grouped: bool = True,
    limit: int | None = None,
    where: SqlExpressionNode | None = None,
    join_type: SqlJoinType | None = None,
) -> SqlSelectStatementNode:
    """Return a SELECT from the bookings, and optionally from the listings that were created on the day."""
    day = (SqlSelectColumn(_column("t", "ds"), "day"),) if is_grouped else ()
    listings = SqlTableNode.create(SqlTable(it_helpers.source_schema, "dim_listings_latest"))
    return SqlSelectStatementNode.create(
        description="Step",
        select_columns=(*day, *(SqlSelectColumn(expr, name) for name, expr in values.items())),
        from_source=SqlTableNode.create(SqlTable(it_helpers.source_schema, "fct_bookings")),
        from_source_alias="t",
        join_descs=(
            SqlJoinDescription(
                right_source=listings,
                right_source_alias="listings",
                join_type=join_type,
                on_condition=SqlComparisonExpression.create(
                    _column("t", "ds"), SqlComparison.EQUALS, _column("listings", "created_at")
                ),
            ),
        )
        if join_type
        else (),
        group_bys=day,
        where=where,
        limit=limit,
    )


def _copy(
    columns: Mapping[str, str], where: SqlExpressionNode | None = None, limit: int | None = None
) -> SqlSelectStatementNode:
    """Return a SELECT of columns of the first step, by the name of the column in the result."""
    return SqlSelectStatementNode.create(
        description="Copy",
        select_columns=tuple(SqlSelectColumn(_column("src", column), name) for name, column in columns.items()),
        from_source=SqlTableNode.create(SqlTable(None, "cte_0")),
        from_source_alias="src",
        where=where,
        limit=limit,
    )


def _is_same(expected: Sequence[Sequence[object]], actual: Sequence[Sequence[object]]) -> bool:
    """Compare rows without the last digits of sums, as databases can add up values in another order."""
    return expected == [pytest.approx(row) for row in actual]


def _optimize_and_query(
    it_helpers: IntegrationTestHelpers,
    steps: Sequence[SqlSelectStatementNode],
    *columns: SqlExpressionNode,
    first_joined_step: int = 0,
) -> tuple[str, Sequence[Sequence[object]]]:
    """Select the columns from a cross join of the steps, called `step_0`, `step_1` and so on.

    Returns: The optimized SQL and its rows, after checking that these are the rows of the SQL before, unless it has
    random values.
    """
    sources = tuple(
        (SqlTableNode.create(SqlTable(None, f"cte_{i}")), f"step_{i}", step) for i, step in enumerate(steps)
    )
    node = SqlSelectStatementNode.create(
        description="Join all",
        select_columns=tuple(SqlSelectColumn(x, f"column_{i}") for i, x in enumerate(columns)),
        from_source=sources[first_joined_step][0],
        from_source_alias=sources[first_joined_step][1],
        join_descs=tuple(
            SqlJoinDescription(table, alias, SqlJoinType.CROSS_JOIN)
            for table, alias, _ in sources[first_joined_step + 1 :]
        ),
        cte_sources=tuple(SqlCteNode.create(step, table.sql_table.table_name) for table, _, step in sources),
    )
    optimized_node: SqlPlanNode = node
    for optimizer in SqlGenerationOptionSet.options_for_level(
        SqlOptimizationLevel.O5, SqlEngine.DUCKDB.features
    ).optimizers:
        optimized_node = optimizer.optimize(optimized_node)
    render = it_helpers.sql_client.sql_plan_renderer.render_sql_plan
    sql = render(SqlPlan(optimized_node)).sql
    expected, actual = (sorted(it_helpers.sql_client.query(x).rows, key=str) for x in (render(SqlPlan(node)).sql, sql))
    if not expected:
        pytest.fail(f"Expected some rows from:\n{sql}")
    if not _is_same(expected, actual) and "RANDOM()" not in sql:
        pytest.fail(f"Expected {expected}, got {actual} from:\n{sql}")
    return sql, actual


def _check_step_count(sql: str, expected_count: int) -> None:
    if sql.count(" AS (\n") != expected_count:
        pytest.fail(f"Expected {expected_count} steps in:\n{sql}")


def test_metrics_share_step(it_helpers: IntegrationTestHelpers) -> None:
    """A filled metric and another metric are from the same bookings."""
    results = []
    for level in (SqlOptimizationLevel.O0, SqlOptimizationLevel.O5):
        request = EhatQueryRequest.create(
            metric_names=("booking_value", "bookings_fill_nulls_with_0"),
            group_by_names=("metric_time__day", "listing__country_latest"),
            sql_optimization_level=level,
        )
        table = it_helpers.ehat_engine.query(request).result_df
        if table is None:
            pytest.fail("No result")
        results.append(sorted(table.rows, key=str))
    sql = it_helpers.ehat_engine.explain(request).sql_statement.sql
    if not results[0] or not _is_same(results[0], results[1]):
        pytest.fail(f"Expected {results[0]}, got {results[1]} from:\n{sql}")
    if sql.count("SUM(") != 2 or sql.count("fct_bookings\n") != 1:
        pytest.fail(f"Expected one step with two sums from:\n{sql}")


@pytest.mark.parametrize("is_grouped", (True, False))
def test_columns_are_added(it_helpers: IntegrationTestHelpers, is_grouped: bool) -> None:
    """The same value isn't added a second time, even if it has another name."""
    first = _step(it_helpers, {"total": _aggregate(SqlFunction.SUM)}, is_grouped)
    second = _step(
        it_helpers, {"again": _aggregate(SqlFunction.SUM), "highest": _aggregate(SqlFunction.MAX)}, is_grouped
    )
    columns = (_column("step_0", "total"), _column("step_1", "again"), _column("step_1", "highest"))
    sql, _ = _optimize_and_query(it_helpers, (first, second), *columns)
    _check_step_count(sql, 1)
    if sql.count("SUM(") != 1:
        pytest.fail(f"Expected one sum in:\n{sql}")


def test_different_rows_are_not_shared(it_helpers: IntegrationTestHelpers) -> None:
    """Steps with the same source can still have different rows."""
    total = {"total": _aggregate(SqlFunction.SUM)}
    highest = {"highest": _aggregate(SqlFunction.MAX)}
    is_instant = SqlStringExpression.create("is_instant", used_columns=("is_instant",))
    for first, second in (
        # A row for each instant booking, and one row for all of them.
        (
            _step(it_helpers, {"total": _column("t", "booking_value")}, False, where=is_instant),
            _step(it_helpers, highest, False, where=is_instant),
        ),
        (_step(it_helpers, total, False), _step(it_helpers, highest)),
        (
            _step(it_helpers, total),
            _step(it_helpers, highest, where=is_instant),
        ),
        # One of the days, and all of them.
        (_step(it_helpers, total, limit=1), _step(it_helpers, highest)),
        (
            _step(it_helpers, total, join_type=SqlJoinType.LEFT_OUTER),
            _step(it_helpers, highest, join_type=SqlJoinType.FULL_OUTER),
        ),
    ):
        # The number of rows is the same each time, but not which day a LIMIT returns.
        one = SqlIntegerExpression.create(1)
        sql, _ = _optimize_and_query(
            it_helpers,
            (first, second),
            one if first.limit else _column("step_0", "total"),
            _column("step_1", "highest"),
        )
        _check_step_count(sql, 2)


def test_copied_columns(it_helpers: IntegrationTestHelpers) -> None:
    """A step that only returns columns of another step isn't needed, unless it returns fewer rows."""
    total = _step(it_helpers, {"total": _aggregate(SqlFunction.SUM)})
    for limit, where, step_count in (
        (None, None, 1),
        (1, None, 2),
        (None, SqlStringExpression.create("total > 1000", used_columns=("total",)), 2),
    ):
        copied = _copy({"copied_day": "day"}, where, limit)
        # A LIMIT doesn't always return the same day.
        columns = (_column("step_0", "total"), *(() if limit else (_column("step_1", "copied_day"),)))
        sql, _ = _optimize_and_query(it_helpers, (total, copied), *columns)
        _check_step_count(sql, step_count)


def test_distinct_count_is_not_added(it_helpers: IntegrationTestHelpers) -> None:
    """DuckDB is slower if a step has a distinct count and another aggregate, but a step that has both can be read."""
    total = {"total": _aggregate(SqlFunction.SUM)}
    guests = {"guests": _aggregate(SqlFunction.COUNT_DISTINCT, "guest_id")}
    for first, step_count in ((guests, 2), ({**guests, **total}, 1)):
        steps = (_step(it_helpers, first), _step(it_helpers, total))
        columns = (*(_column("step_0", name) for name in first), _column("step_1", "total"))
        sql, _ = _optimize_and_query(it_helpers, steps, *columns)
        _check_step_count(sql, step_count)


_MEDIAN_YAML = """
project_configuration:
  time_spines:
    - node_relation: {schema_name: shop, alias: days}
      primary_column: {name: ds, time_granularity: day}
---
semantic_model:
  name: orders
  node_relation: {schema_name: shop, alias: orders}
  defaults: {agg_time_dimension: ordered_at}
  entities: [{name: order, type: primary, expr: order_id}]
  dimensions: [{name: ordered_at, type: time, type_params: {time_granularity: day}}]
---
semantic_model:
  name: taxes
  node_relation: {schema_name: shop, alias: orders}
  defaults: {agg_time_dimension: ordered_at}
  entities: [{name: taxed_order, type: primary, expr: order_id}]
  dimensions: [{name: ordered_at, type: time, type_params: {time_granularity: day}}]
---
metric:
  name: amount
  type: simple
  type_params: {expr: amount, metric_aggregation_params: {semantic_model: orders, agg: median}}
---
metric:
  name: filled_tax
  type: simple
  type_params:
    expr: tax
    join_to_timespine: true
    fill_nulls_with: 0
    metric_aggregation_params: {semantic_model: orders, agg: median}
---
metric:
  name: tax
  type: simple
  type_params: {expr: tax, metric_aggregation_params: {semantic_model: taxes, agg: median}}
"""


@pytest.mark.duckdb_only
@pytest.mark.parametrize("other_metric", ("filled_tax", "tax"))
@pytest.mark.parametrize("engine", (SqlEngine.DUCKDB, SqlEngine.POSTGRES, SqlEngine.REDSHIFT))
def test_medians_of_different_values(engine: SqlEngine, other_metric: str) -> None:
    """Only Redshift can't have both in a SELECT, so the other engines still read the table once."""
    manifest = parse_yaml_files_to_validation_ready_semantic_manifest(
        [YamlConfigFile(filepath="shop.yaml", contents=_MEDIAN_YAML)], apply_transformations=False
    ).semantic_manifest
    sql = EhatCompiler(manifest, engine).compile(("amount", other_metric), ("metric_time__day",)).sql
    assert sql.count("PERCENTILE_CONT(") == 2
    if sql.count("shop.orders") != (2 if engine is SqlEngine.REDSHIFT else 1):
        pytest.fail(f"Got another number of reads in:\n{sql}")


def test_same_name_for_different_values(it_helpers: IntegrationTestHelpers) -> None:
    """Both steps have a column called `result`."""
    steps = tuple(_step(it_helpers, {"result": _aggregate(x)}) for x in (SqlFunction.SUM, SqlFunction.MAX))
    sql, _ = _optimize_and_query(it_helpers, steps, _column("step_0", "result"), _column("step_1", "result"))
    _check_step_count(sql, 2)

    # ClickHouse could use a new column called `booking_value` in the sum.
    first = _step(
        it_helpers, {"total": SqlStringExpression.create("SUM(booking_value)", used_columns=("booking_value",))}
    )
    second = _step(it_helpers, {"booking_value": _aggregate(SqlFunction.MAX)})
    sql, _ = _optimize_and_query(
        it_helpers, (first, second), _column("step_0", "total"), _column("step_1", "booking_value")
    )
    _check_step_count(sql, 2)


def test_random_values_are_not_shared(it_helpers: IntegrationTestHelpers) -> None:
    """Each step has its own random values, as it did before."""
    engine_type = it_helpers.sql_client.sql_engine_type
    if engine_type in (SqlEngine.BIGQUERY, SqlEngine.CLICKHOUSE, SqlEngine.DATABRICKS):
        pytest.skip("The engine doesn't have RANDOM(), or can't add up random values")
    if engine_type is SqlEngine.REDSHIFT:
        pytest.skip("RANDOM() returns the same values in two equal subqueries")

    random = SqlStringExpression.create("RANDOM()", used_columns=(), is_row_level=True)
    total = SqlAggregateFunctionExpression.create(SqlFunction.SUM, (random,))
    steps = (_step(it_helpers, {"a": total}, False), _step(it_helpers, {"b": total}, False))
    sql, rows = _optimize_and_query(it_helpers, steps, _column("step_0", "a"), _column("step_1", "b"))
    if any(row[0] == row[1] for row in rows):
        pytest.fail(f"Got the same random value twice from:\n{sql}")

    # Some functions return several rows, e.g. `UNNEST(...)`, so nothing is added to a step with unknown functions.
    steps = (_step(it_helpers, {"a": total}, False), _step(it_helpers, {"b": _aggregate(SqlFunction.SUM)}, False))
    sql, _ = _optimize_and_query(it_helpers, steps, _column("step_0", "a"), _column("step_1", "b"))
    _check_step_count(sql, 2)


def test_name_in_raw_sql_is_kept(it_helpers: IntegrationTestHelpers) -> None:
    """`AGAIN + 1` can't be rewritten to `total + 1`, so the step has the sum under both names."""
    if it_helpers.sql_client.sql_engine_type is SqlEngine.CLICKHOUSE:
        pytest.skip("In ClickHouse, `AGAIN` isn't the column `again`")

    first = _step(it_helpers, {"total": _aggregate(SqlFunction.SUM)}, False)
    second = _step(it_helpers, {"again": _aggregate(SqlFunction.SUM)}, False)
    add_one = SqlSelectStatementNode.create(
        description="Add one",
        select_columns=(SqlSelectColumn(SqlStringExpression.create("AGAIN + 1", used_columns=("again",)), "more"),),
        from_source=second,
        from_source_alias="src",
    )
    sql, _ = _optimize_and_query(it_helpers, (first, add_one), _column("step_0", "total"), _column("step_1", "more"))
    _check_step_count(sql, 2)


def test_raw_sql_stays_unambiguous(it_helpers: IntegrationTestHelpers) -> None:
    """If the first step got the column `highest`, then `highest + 1` could mean two columns."""
    first = _step(it_helpers, {"total": _aggregate(SqlFunction.SUM)}, False)
    second = _step(it_helpers, {"highest": _aggregate(SqlFunction.MAX)}, False)
    raw = SqlStringExpression.create("highest + 1", used_columns=("highest",))
    sql, _ = _optimize_and_query(it_helpers, (first, second), _column("step_0", "total"), raw)
    _check_step_count(sql, 2)


def test_raw_sql_with_copied_columns(it_helpers: IntegrationTestHelpers) -> None:
    """A copy is needed if raw SQL uses its names, or if the source has a column that makes raw SQL ambiguous."""
    total = _step(it_helpers, {"total": _aggregate(SqlFunction.SUM)}, False)
    renamed = SqlStringExpression.create("renamed + 1", used_columns=("renamed",))
    sql, _ = _optimize_and_query(it_helpers, (total, _copy({"renamed": "total"})), _column("step_0", "total"), renamed)
    _check_step_count(sql, 2)

    sql, _ = _optimize_and_query(
        it_helpers,
        (
            _step(it_helpers, {"total": _aggregate(SqlFunction.SUM), "highest": _aggregate(SqlFunction.MAX)}, False),
            _copy({"total": "total"}),
            _copy({"top": "highest"}, limit=1),
            _step(it_helpers, {"highest": _aggregate(SqlFunction.MAX, "guest_id")}, False),
        ),
        _column("step_1", "total"),
        _column("step_2", "top"),
        SqlStringExpression.create("highest || '!'", used_columns=("highest",)),
        first_joined_step=1,
    )
    _check_step_count(sql, 4)


def test_raw_sql_with_more_columns_in_first_step(it_helpers: IntegrationTestHelpers) -> None:
    """If the second step was replaced with the first one, then `highest + 1` could mean two columns."""
    highest = {"highest": _aggregate(SqlFunction.MAX)}
    steps = (
        _step(it_helpers, {"total": _aggregate(SqlFunction.SUM), **highest}, False),
        _step(it_helpers, {"total": _aggregate(SqlFunction.SUM)}, False),
        _step(it_helpers, highest, False, limit=1),
        _copy({"first_highest": "highest"}, limit=1),
    )
    raw = SqlStringExpression.create("highest + 1", used_columns=("highest",))
    columns = (_column("step_1", "total"), raw, _column("step_3", "first_highest"))
    sql, _ = _optimize_and_query(it_helpers, steps, *columns, first_joined_step=1)
    _check_step_count(sql, 4)


def test_group_by_alias(it_helpers: IntegrationTestHelpers) -> None:
    """`GROUP BY bucket` means the column `bucket` of a source if there is one, and otherwise the one in the SELECT."""
    first = _step(it_helpers, {"total": _aggregate(SqlFunction.SUM), "bucket": _aggregate(SqlFunction.MAX, "guest_id")})
    for second in (_copy({"day": "day", "total": "total"}), _step(it_helpers, {"total": _aggregate(SqlFunction.SUM)})):
        bucket = SqlSelectColumn(SqlIntegerExpression.create(1), "bucket")
        grouped = SqlSelectStatementNode.create(
            description="Group by alias",
            select_columns=(
                bucket,
                SqlSelectColumn(
                    SqlAggregateFunctionExpression.create(SqlFunction.SUM, (_column("src", "total"),)), "grand_total"
                ),
            ),
            from_source=SqlTableNode.create(SqlTable(None, "cte_1")),
            from_source_alias="src",
            group_bys=(SqlSelectColumn(SqlColumnAliasReferenceExpression.create("bucket"), "bucket"),),
        )
        sql, _ = _optimize_and_query(
            it_helpers, (first, second, grouped), _column("step_0", "bucket"), _column("step_2", "grand_total")
        )
        _check_step_count(sql, 3)


def test_ctes_in_a_subquery(it_helpers: IntegrationTestHelpers) -> None:
    """Both the query and a subquery have a CTE called `totals`."""
    table = SqlTableNode.create(SqlTable(None, "totals"))

    def select_from_cte(function: SqlFunction, *joins: SqlJoinDescription) -> SqlSelectStatementNode:
        return SqlSelectStatementNode.create(
            description="Read CTE",
            select_columns=tuple(
                SqlSelectColumn(_column(alias, "value"), f"{alias}_value" if joins else "value")
                for alias in ("src", *(join.right_source_alias for join in joins))
            ),
            from_source=table,
            from_source_alias="src",
            join_descs=joins,
            cte_sources=tuple(
                SqlCteNode.create(_step(it_helpers, {"value": _aggregate(function)}, False), cte_alias)
                for cte_alias in ("totals", "same_totals")
            ),
        )

    subquery = select_from_cte(SqlFunction.MAX)
    node = select_from_cte(SqlFunction.SUM, SqlJoinDescription(subquery, "subquery", SqlJoinType.CROSS_JOIN))
    render = it_helpers.sql_client.sql_plan_renderer.render_sql_plan
    sql = render(SqlPlan(SqlSharedStepOptimizer(next_optimizers=()).optimize(node))).sql
    expected, actual = (it_helpers.sql_client.query(x).rows for x in (render(SqlPlan(node)).sql, sql))
    if not expected or actual != expected:
        pytest.fail(f"Expected {expected}, got {actual} from:\n{sql}")
