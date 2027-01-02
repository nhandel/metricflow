"""Tests writing a LEFT OUTER JOIN as an INNER JOIN if the query removes the rows without a match anyway."""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import pytest
from ehat_semantics.sql.sql_exprs import (
    SqlColumnReference,
    SqlColumnReferenceExpression,
    SqlComparison,
    SqlComparisonExpression,
    SqlDateTruncExpression,
    SqlStringExpression,
)
from ehat_semantics.sql.sql_join_type import SqlJoinType

from ehat.protocols.sql_client import SqlClient, SqlEngine
from ehat.sql.optimizer.inner_joins import SqlInnerJoinOptimizer
from ehat.sql.sql_plan import SqlPlan, SqlSelectColumn
from ehat.sql.sql_select_node import SqlJoinDescription, SqlSelectStatementNode
from ehat.sql.sql_select_text_node import SqlSelectTextNode
from ehat_semantic_interfaces.type_enums import TimeGranularity

logger = logging.getLogger(__name__)

_LEFT = SqlJoinType.LEFT_OUTER
_INNER = SqlJoinType.INNER


def _column(table_alias: str, column_name: str) -> SqlColumnReferenceExpression:
    return SqlColumnReferenceExpression.from_column_reference(table_alias, column_name)


def _join(alias: str, rows_sql: str, left: SqlColumnReference, join_type: SqlJoinType = _LEFT) -> SqlJoinDescription:
    return SqlJoinDescription(
        right_source=SqlSelectTextNode.create(rows_sql),
        right_source_alias=alias,
        join_type=join_type,
        on_condition=SqlComparisonExpression.create(
            left_expr=SqlColumnReferenceExpression.create(left),
            comparison=SqlComparison.EQUALS,
            right_expr=_column(alias, "id"),
        ),
    )


def _trips_with_stations_and_cities(where: Optional[str], city_join_type: SqlJoinType) -> SqlSelectStatementNode:
    """Trip 2 has no station, trip 3 has a station without a name and a city, and trip 4 has a station without a city."""
    return SqlSelectStatementNode.create(
        description="trips",
        select_columns=tuple(
            SqlSelectColumn(expr=_column(table_alias, column_name), column_alias=f"{table_alias}_{column_name}")
            for table_alias, column_name in (("t", "id"), ("s", "name"), ("c", "name"))
        ),
        from_source=SqlSelectTextNode.create(
            "SELECT 1 AS id, 1 AS station_id UNION ALL SELECT 2, 9 UNION ALL SELECT 3, 3 UNION ALL SELECT 4, 4"
        ),
        from_source_alias="t",
        join_descs=(
            _join(
                "s",
                "SELECT 1 AS id, 'a' AS name, 1 AS city_id, TRUE AS is_big, CAST('2024-05-01' AS TIMESTAMP) AS opened "
                "UNION ALL SELECT 3, NULL, 1, FALSE, NULL UNION ALL SELECT 4, 'b', 9, NULL, NULL",
                left=SqlColumnReference("t", "station_id"),
            ),
            _join("c", "SELECT 1 AS id, 'x' AS name", SqlColumnReference("s", "city_id"), city_join_type),
        ),
        where=SqlStringExpression.create(where) if where else None,
    )


@pytest.mark.parametrize(
    "where, expected_join_types",
    # Some engines can't run the filters that are only for DuckDB.
    (
        ("s.name = 'a'", (_INNER, _LEFT)),
        ("'a' = s.name", (_INNER, _LEFT)),
        ("s.name <> 'z'", (_INNER, _LEFT)),
        ("s.name IN ('a', 'b')", (_INNER, _LEFT)),
        ("s.name LIKE 'a%'", (_INNER, _LEFT)),
        ("s.id BETWEEN 1 AND 3", (_INNER, _LEFT)),
        ("s.id + 1 > 1", (_INNER, _LEFT)),
        ("s.name IS NOT NULL", (_INNER, _LEFT)),
        ("LOWER(s.name) = 'a'", (_INNER, _LEFT)),
        ("s.id - 1 > -5", (_INNER, _LEFT)),
        pytest.param("CAST(s.id AS INT) > 0", (_INNER, _LEFT), marks=pytest.mark.duckdb_only),
        ("DATE_TRUNC('day', s.opened) + INTERVAL '1 day' > '2020-01-01'", (_INNER, _LEFT)),
        ("s.is_big", (_INNER, _LEFT)),
        ("s.is_big = TRUE", (_INNER, _LEFT)),
        ("NOT s.is_big", (_INNER, _LEFT)),
        ("NOT (s.name = 'a')", (_INNER, _LEFT)),
        ("s.id NOT BETWEEN 2 AND 3", (_INNER, _LEFT)),
        ("t.id > 0 AND (s.name = 'a' OR s.name = 'b')", (_INNER, _LEFT)),
        # A city needs a station.
        ("c.name = 'x'", (_INNER, _INNER)),
        # These are true for some trips without a station or a city.
        ("s.name IS NULL", (_LEFT, _LEFT)),
        ("NOT s.name = 'a' OR t.id = 2", (_LEFT, _LEFT)),
        ("s.name = 'a' OR t.id = 2", (_LEFT, _LEFT)),
        ("s.name = 'a' OR c.name IS NULL", (_LEFT, _LEFT)),
        ("COALESCE(s.name, 'a') = 'a'", (_LEFT, _LEFT)),
        ("CASE WHEN s.name = 'a' THEN 1 ELSE 2 END = 2", (_LEFT, _LEFT)),
        ("(s.name = 'a') IS NULL", (_LEFT, _LEFT)),
        pytest.param("s.name = 'a' IS NULL", (_LEFT, _LEFT), marks=pytest.mark.duckdb_only),
        pytest.param("s.name = 'a' IS NOT TRUE", (_LEFT, _LEFT), marks=pytest.mark.duckdb_only),
        pytest.param("s.name IN ('a') IS NOT TRUE", (_LEFT, _LEFT), marks=pytest.mark.duckdb_only),
        pytest.param("s.id BETWEEN 1 AND 3 IS NOT TRUE", (_LEFT, _LEFT), marks=pytest.mark.duckdb_only),
        ("t.id BETWEEN 1 AND COALESCE(s.id, 5)", (_LEFT, _LEFT)),
        ("t.id NOT BETWEEN 3 AND s.id", (_LEFT, _LEFT)),
        pytest.param("s.name <> ALL (SELECT 'a' WHERE 1 = 2)", (_LEFT, _LEFT), marks=pytest.mark.duckdb_only),
        # In ClickHouse, a setting can make this true for NULL.
        ("s.name NOT IN ('a', 'z')", (_LEFT, _LEFT)),
        ("s.name IS DISTINCT FROM 'a'", (_LEFT, _LEFT)),
        ("t.id > 1", (_LEFT, _LEFT)),
        (None, (_LEFT, _LEFT)),
        # In some databases, this is the one string `' OR s.name = `, so it isn't certain what it means.
        pytest.param(r"t.id = 2 AND s.name = '\'", (_LEFT, _LEFT), marks=pytest.mark.duckdb_only),
    ),
)
def test_where(sql_client: SqlClient, where: Optional[str], expected_join_types: Tuple[SqlJoinType, ...]) -> None:
    """The join changes only if the WHERE can't be true for a row without a match."""
    if where is not None and "INTERVAL '" in where and sql_client.sql_engine_type is SqlEngine.BIGQUERY:
        pytest.skip("BigQuery doesn't support an interval as text")
    _check(sql_client, _trips_with_stations_and_cities(where, city_join_type=_LEFT), expected_join_types)


def test_long_where(sql_client: SqlClient) -> None:
    """A filter that is too long to read doesn't change the join, and doesn't raise an error."""
    where = " OR ".join(f"s.id = {i}" for i in range(1100))
    _check(sql_client, _trips_with_stations_and_cities(where, city_join_type=_LEFT), (_LEFT, _LEFT))


def test_nanosecond_where() -> None:
    """A filter that DuckDB doesn't support doesn't raise an error. Snowflake has nanoseconds."""
    select_node = _trips_with_stations_and_cities(None, city_join_type=_LEFT).with_where_clause(
        SqlComparisonExpression.create(
            left_expr=SqlDateTruncExpression.create(
                time_granularity=TimeGranularity.NANOSECOND, arg=_column("s", "opened")
            ),
            comparison=SqlComparison.GREATER_THAN,
            right_expr=SqlStringExpression.create("'2020-01-01'"),
        )
    )
    if SqlInnerJoinOptimizer().optimize(select_node).as_select_node is None:
        pytest.fail("Expected a SELECT")


def test_inner_join_needs_earlier_join(sql_client: SqlClient) -> None:
    """Every trip that is left has a city, and only stations have a city."""
    _check(sql_client, _trips_with_stations_and_cities(None, city_join_type=_INNER), (_INNER, _INNER))


def _check(
    sql_client: SqlClient, select_node: SqlSelectStatementNode, expected_join_types: Tuple[SqlJoinType, ...]
) -> None:
    """Check the join types, and that the query returns the same rows as before."""
    optimized_node = SqlInnerJoinOptimizer().optimize(select_node)
    optimized_select_node = optimized_node.as_select_node
    if optimized_select_node is None:
        pytest.fail("Expected a SELECT")
    join_types = tuple(join_desc.join_type for join_desc in optimized_select_node.join_descs)
    if join_types != expected_join_types:
        pytest.fail(f"Expected {expected_join_types}, got {join_types}")

    renderer = sql_client.sql_plan_renderer
    rows, optimized_rows = (
        sorted(sql_client.query(renderer.render_sql_plan(SqlPlan(node)).sql).rows, key=str)
        for node in (select_node, optimized_select_node)
    )
    if rows != optimized_rows:
        pytest.fail(f"Expected {rows}, got {optimized_rows}")
