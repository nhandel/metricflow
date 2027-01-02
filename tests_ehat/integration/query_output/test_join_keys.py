"""Metrics that are combined with `USING` have the same rows as with `COALESCE` for each column that they're joined on."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import pytest
from ehat_semantics.sql.sql_exprs import (
    SqlAggregateFunctionExpression,
    SqlColumnReferenceExpression,
    SqlComparison,
    SqlComparisonExpression,
    SqlExpressionNode,
    SqlFunction,
    SqlIsNullExpression,
    SqlStringExpression,
    SqlStringLiteralExpression,
)
from ehat_semantics.sql.sql_join_type import SqlJoinType
from ehat_semantics.sql.sql_table import SqlTable

from ehat.engine.ehat_engine import EhatQueryRequest
from ehat.protocols.sql_client import SqlEngine
from ehat.sql.optimizer.join_key_merger import SqlJoinKeyMerger
from ehat.sql.optimizer.optimization_levels import SqlOptimizationLevel
from ehat.sql.sql_plan import SqlPlan, SqlSelectColumn
from ehat.sql.sql_select_node import SqlJoinDescription, SqlOrderByDescription, SqlSelectStatementNode
from ehat.sql.sql_table_node import SqlTableNode
from tests_ehat.integration.conftest import IntegrationTestHelpers

logger = logging.getLogger(__name__)

# The other engines don't say which side the merged key comes from, so they keep `COALESCE`.
_ENGINES_WITH_USING = (
    SqlEngine.BIGQUERY,
    SqlEngine.DATABRICKS,
    SqlEngine.DUCKDB,
    SqlEngine.POSTGRES,
    SqlEngine.REDSHIFT,
)


@pytest.mark.parametrize(
    "metric_names, group_by_names",
    (
        (("bookings", "views"), ("metric_time__day",)),
        # Some bookings and some views have no country, so both sides have a row without one.
        (("bookings", "views"), ("listing__country_latest",)),
        # Each side has countries that the others don't have.
        (("views", "bookings", "listings"), ("metric_time__day", "listing__country_latest")),
    ),
)
def test_metrics_of_different_tables(
    it_helpers: IntegrationTestHelpers, metric_names: Sequence[str], group_by_names: Sequence[str]
) -> None:
    """Keys can be missing on either side, and can be NULL."""
    results = []
    sql = ""
    for level in (SqlOptimizationLevel.O0, SqlOptimizationLevel.O5):
        request = EhatQueryRequest.create(
            metric_names=metric_names, group_by_names=group_by_names, sql_optimization_level=level
        )
        table = it_helpers.ehat_engine.query(request).result_df
        if table is None or not table.rows:
            pytest.fail("No rows")
        results.append(sorted(table.rows, key=str))
        sql = it_helpers.ehat_engine.explain(request).sql_statement.sql
    if results[0] != results[1]:
        pytest.fail(f"Expected {results[0]}, got {results[1]} from:\n{sql}")
    has_using = it_helpers.sql_client.sql_engine_type in _ENGINES_WITH_USING
    if sql.count("USING (") != (len(metric_names) - 1 if has_using else 0) or ("COALESCE" in sql) is has_using:
        pytest.fail(f"Expected {has_using=} in:\n{sql}")


def _column(table_alias: str, name: str) -> SqlColumnReferenceExpression:
    return SqlColumnReferenceExpression.from_column_reference(table_alias, name)


def _coalesce(*args: SqlExpressionNode) -> SqlExpressionNode:
    return SqlAggregateFunctionExpression.create(SqlFunction.COALESCE, args)


@pytest.mark.parametrize(
    "case, is_merged",
    (
        ("same_names", True),
        ("other_names", False),
        ("left_join", False),
        # The second view has to be joined to the rows of both sides, and not only to those of the first one.
        ("first_table_only", False),
        # PostgreSQL wouldn't see this as a column of the GROUP BY.
        ("key_in_calculation", False),
        ("key_of_one_side", False),
        ("where", False),
        ("raw_sql", False),
        # `ORDER BY listing_id` would sort by this column.
        ("other_column_has_key_name", False),
    ),
)
def test_join_is_changed(it_helpers: IntegrationTestHelpers, case: str, is_merged: bool) -> None:
    """A join is only changed if each side has the key with the same name, and the merged key is the only use of it."""
    if it_helpers.sql_client.sql_engine_type not in _ENGINES_WITH_USING:
        pytest.skip("This engine doesn't have `USING`")
    right_name = "user_id" if case == "other_names" else "listing_id"
    join_type = SqlJoinType.LEFT_OUTER if case == "left_join" else SqlJoinType.FULL_OUTER
    first, second, third = _column("a", "listing_id"), _column("b", right_name), _column("c", "listing_id")
    key = _coalesce(first, second, third)
    values = {
        "key_in_calculation": _coalesce(key, SqlStringLiteralExpression.create("none")),
        "key_of_one_side": SqlAggregateFunctionExpression.create(SqlFunction.MAX, (second,)),
        "raw_sql": SqlStringExpression.create("MAX(a.capacity)"),
    }
    third_join_key = first if case == "first_table_only" else _coalesce(first, second)
    listings, views, bookings = (
        SqlTableNode.create(SqlTable(it_helpers.source_schema, name))
        for name in ("dim_listings_latest", "fct_views", "fct_bookings")
    )
    node = SqlSelectStatementNode.create(
        description="Combine",
        select_columns=(
            SqlSelectColumn(key, "key" if case == "other_column_has_key_name" else "listing_id"),
            SqlSelectColumn(
                values.get(case, SqlAggregateFunctionExpression.create(SqlFunction.MAX, (_column("a", "capacity"),))),
                "listing_id" if case == "other_column_has_key_name" else "value",
            ),
        ),
        from_source=listings,
        from_source_alias="a",
        join_descs=(
            SqlJoinDescription(
                views, "b", join_type, SqlComparisonExpression.create(first, SqlComparison.EQUALS, second)
            ),
            SqlJoinDescription(
                bookings, "c", join_type, SqlComparisonExpression.create(third_join_key, SqlComparison.EQUALS, third)
            ),
        ),
        group_bys=(SqlSelectColumn(key, "listing_id"),),
        order_bys=(SqlOrderByDescription(key, desc=False),),
        where=SqlIsNullExpression.create(second) if case == "where" else None,
        limit=5,
    )
    render = it_helpers.sql_client.sql_plan_renderer.render_sql_plan
    sql = render(SqlPlan(SqlJoinKeyMerger().optimize(node))).sql
    if (sql.count("USING (listing_id)") == 2 and "COALESCE" not in sql) is not is_merged or (
        not is_merged and "USING" in sql
    ):
        pytest.fail(f"Expected {is_merged=} in:\n{sql}")
    if it_helpers.sql_client.sql_engine_type.features.use_column_alias_in_group_by and case in (
        "key_in_calculation",
        "other_column_has_key_name",
    ):
        # `GROUP BY listing_id` is the column in the SELECT here, so neither query is valid. ehat doesn't write such queries
        # for these engines, see `test_formula_with_group.py`.
        return
    expected, actual = (sorted(it_helpers.sql_client.query(x).rows, key=str) for x in (render(SqlPlan(node)).sql, sql))
    if not expected or actual != expected:
        pytest.fail(f"Expected {expected}, got {actual} from:\n{sql}")
