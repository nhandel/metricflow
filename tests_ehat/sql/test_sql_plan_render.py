from __future__ import annotations

import logging
from typing import List

import pytest
from _pytest.fixtures import FixtureRequest
from ehat_semantics.sql.sql_exprs import (
    SqlAggregateFunctionExpression,
    SqlColumnReference,
    SqlColumnReferenceExpression,
    SqlComparison,
    SqlComparisonExpression,
    SqlFunction,
    SqlStringExpression,
)
from ehat_semantics.sql.sql_join_type import SqlJoinType
from ehat_semantics.sql.sql_table import SqlTable
from ehat_semantics.test_helpers.config_helpers import EhatTestConfiguration

from ehat.protocols.sql_client import SqlClient
from ehat.sql.render.big_query import BigQuerySqlPlanRenderer
from ehat.sql.render.postgres import PostgresSQLSqlPlanRenderer
from ehat.sql.render.sql_plan_renderer import SqlPlanRenderer
from ehat.sql.sql_plan import (
    SqlPlan,
    SqlSelectColumn,
)
from ehat.sql.sql_select_node import SqlJoinDescription, SqlOrderByDescription, SqlSelectStatementNode
from ehat.sql.sql_table_node import SqlTableNode
from tests_ehat.sql.compare_sql_plan import assert_rendered_sql_equal

logger = logging.getLogger(__name__)


@pytest.mark.sql_engine_snapshot
def test_component_rendering(
    request: FixtureRequest,
    ehat_test_configuration: EhatTestConfiguration,
    sql_client: SqlClient,
) -> None:
    """Checks that all components of SELECT query are rendered for the 0, 1, >1 component count cases."""
    # Test single SELECT column
    select_columns = [
        SqlSelectColumn(
            expr=SqlAggregateFunctionExpression.create(
                sql_function=SqlFunction.SUM, sql_function_args=[SqlStringExpression.create("1")]
            ),
            column_alias="bookings",
        ),
    ]

    from_source = SqlTableNode.create(sql_table=SqlTable(schema_name="demo", table_name="fct_bookings"))

    from_source = from_source
    from_source_alias = "a"
    joins_descs: List[SqlJoinDescription] = []
    where = None
    group_bys: List[SqlSelectColumn] = []
    order_bys: List[SqlOrderByDescription] = []

    assert_rendered_sql_equal(
        request=request,
        ehat_test_configuration=ehat_test_configuration,
        sql_plan_node=SqlSelectStatementNode.create(
            description="test0",
            select_columns=tuple(select_columns),
            from_source=from_source,
            from_source_alias=from_source_alias,
            join_descs=tuple(joins_descs),
            where=where,
            group_bys=tuple(group_bys),
            order_bys=tuple(order_bys),
        ),
        plan_id="plan0",
        sql_client=sql_client,
    )

    # Test multiple select column
    select_columns.extend(
        [
            SqlSelectColumn(
                expr=SqlColumnReferenceExpression.create(SqlColumnReference("b", "country")),
                column_alias="user__country",
            ),
            SqlSelectColumn(
                expr=SqlColumnReferenceExpression.create(SqlColumnReference("c", "country")),
                column_alias="listing__country",
            ),
        ]
    )

    assert_rendered_sql_equal(
        request=request,
        ehat_test_configuration=ehat_test_configuration,
        sql_plan_node=SqlSelectStatementNode.create(
            description="test1",
            select_columns=tuple(select_columns),
            from_source=from_source,
            from_source_alias=from_source_alias,
            join_descs=tuple(joins_descs),
            where=where,
            group_bys=tuple(group_bys),
            order_bys=tuple(order_bys),
        ),
        plan_id="plan1",
        sql_client=sql_client,
    )

    # Test single join
    joins_descs.append(
        SqlJoinDescription(
            right_source=SqlTableNode.create(sql_table=SqlTable(schema_name="demo", table_name="dim_users")),
            right_source_alias="b",
            on_condition=SqlComparisonExpression.create(
                left_expr=SqlColumnReferenceExpression.create(SqlColumnReference("a", "user_id")),
                comparison=SqlComparison.EQUALS,
                right_expr=SqlColumnReferenceExpression.create(SqlColumnReference("b", "user_id")),
            ),
            join_type=SqlJoinType.LEFT_OUTER,
        )
    )

    assert_rendered_sql_equal(
        request=request,
        ehat_test_configuration=ehat_test_configuration,
        sql_plan_node=SqlSelectStatementNode.create(
            description="test2",
            select_columns=tuple(select_columns),
            from_source=from_source,
            from_source_alias=from_source_alias,
            join_descs=tuple(joins_descs),
            where=where,
            group_bys=tuple(group_bys),
            order_bys=tuple(order_bys),
        ),
        plan_id="plan2",
        sql_client=sql_client,
    )

    # Test multiple join
    joins_descs.append(
        SqlJoinDescription(
            right_source=SqlTableNode.create(sql_table=SqlTable(schema_name="demo", table_name="dim_listings")),
            right_source_alias="c",
            on_condition=SqlComparisonExpression.create(
                left_expr=SqlColumnReferenceExpression.create(SqlColumnReference("a", "user_id")),
                comparison=SqlComparison.EQUALS,
                right_expr=SqlColumnReferenceExpression.create(SqlColumnReference("c", "user_id")),
            ),
            join_type=SqlJoinType.LEFT_OUTER,
        )
    )

    assert_rendered_sql_equal(
        request=request,
        ehat_test_configuration=ehat_test_configuration,
        sql_plan_node=SqlSelectStatementNode.create(
            description="test3",
            select_columns=tuple(select_columns),
            from_source=from_source,
            from_source_alias=from_source_alias,
            join_descs=tuple(joins_descs),
            where=where,
            group_bys=tuple(group_bys),
            order_bys=tuple(order_bys),
        ),
        plan_id="plan3",
        sql_client=sql_client,
    )

    # Test single group by
    group_bys.append(
        SqlSelectColumn(
            expr=SqlColumnReferenceExpression.create(SqlColumnReference("b", "country")),
            column_alias="user__country",
        ),
    )

    assert_rendered_sql_equal(
        request=request,
        ehat_test_configuration=ehat_test_configuration,
        sql_plan_node=SqlSelectStatementNode.create(
            description="test4",
            select_columns=tuple(select_columns),
            from_source=from_source,
            from_source_alias=from_source_alias,
            join_descs=tuple(joins_descs),
            where=where,
            group_bys=tuple(group_bys),
            order_bys=tuple(order_bys),
        ),
        plan_id="plan4",
        sql_client=sql_client,
    )

    # Test multiple group bys
    group_bys.append(
        SqlSelectColumn(
            expr=SqlColumnReferenceExpression.create(SqlColumnReference("c", "country")),
            column_alias="listing__country",
        ),
    )

    assert_rendered_sql_equal(
        request=request,
        ehat_test_configuration=ehat_test_configuration,
        sql_plan_node=SqlSelectStatementNode.create(
            description="test5",
            select_columns=tuple(select_columns),
            from_source=from_source,
            from_source_alias=from_source_alias,
            join_descs=tuple(joins_descs),
            where=where,
            group_bys=tuple(group_bys),
            order_bys=tuple(order_bys),
        ),
        plan_id="plan5",
        sql_client=sql_client,
    )


@pytest.mark.sql_engine_snapshot
def test_render_where(  # noqa: D103
    request: FixtureRequest,
    ehat_test_configuration: EhatTestConfiguration,
    sql_client: SqlClient,
) -> None:
    assert_rendered_sql_equal(
        request=request,
        ehat_test_configuration=ehat_test_configuration,
        sql_plan_node=SqlSelectStatementNode.create(
            description="test0",
            select_columns=(
                SqlSelectColumn(
                    expr=SqlColumnReferenceExpression.create(
                        col_ref=SqlColumnReference(table_alias="a", column_name="booking_value")
                    ),
                    column_alias="booking_value",
                ),
            ),
            from_source=SqlTableNode.create(sql_table=SqlTable(schema_name="demo", table_name="fct_bookings")),
            from_source_alias="a",
            where=SqlComparisonExpression.create(
                left_expr=SqlColumnReferenceExpression.create(
                    col_ref=SqlColumnReference(table_alias="a", column_name="booking_value")
                ),
                comparison=SqlComparison.GREATER_THAN,
                right_expr=SqlStringExpression.create(
                    sql_expr="100",
                    requires_parenthesis=False,
                    used_columns=(),
                ),
            ),
        ),
        plan_id="plan0",
        sql_client=sql_client,
    )


@pytest.mark.sql_engine_snapshot
def test_render_order_by(  # noqa: D103
    request: FixtureRequest,
    ehat_test_configuration: EhatTestConfiguration,
    sql_client: SqlClient,
) -> None:
    assert_rendered_sql_equal(
        request=request,
        ehat_test_configuration=ehat_test_configuration,
        sql_plan_node=SqlSelectStatementNode.create(
            description="test0",
            select_columns=(
                SqlSelectColumn(
                    expr=SqlColumnReferenceExpression.create(
                        col_ref=SqlColumnReference(table_alias="a", column_name="booking_value")
                    ),
                    column_alias="booking_value",
                ),
                SqlSelectColumn(
                    expr=SqlColumnReferenceExpression.create(
                        col_ref=SqlColumnReference(table_alias="a", column_name="bookings")
                    ),
                    column_alias="bookings",
                ),
            ),
            from_source=SqlTableNode.create(sql_table=SqlTable(schema_name="demo", table_name="fct_bookings")),
            from_source_alias="a",
            order_bys=(
                SqlOrderByDescription(
                    expr=SqlColumnReferenceExpression.create(
                        col_ref=SqlColumnReference(table_alias="a", column_name="booking_value")
                    ),
                    desc=False,
                ),
                SqlOrderByDescription(
                    expr=SqlColumnReferenceExpression.create(
                        col_ref=SqlColumnReference(table_alias="a", column_name="bookings")
                    ),
                    desc=True,
                ),
            ),
        ),
        plan_id="plan0",
        sql_client=sql_client,
    )


@pytest.mark.sql_engine_snapshot
def test_render_limit(  # noqa: D103
    request: FixtureRequest,
    ehat_test_configuration: EhatTestConfiguration,
    sql_client: SqlClient,
) -> None:
    assert_rendered_sql_equal(
        request=request,
        ehat_test_configuration=ehat_test_configuration,
        sql_plan_node=SqlSelectStatementNode.create(
            description="test0",
            select_columns=(
                SqlSelectColumn(
                    expr=SqlColumnReferenceExpression.create(
                        col_ref=SqlColumnReference(table_alias="a", column_name="bookings")
                    ),
                    column_alias="bookings",
                ),
            ),
            from_source=SqlTableNode.create(sql_table=SqlTable(schema_name="demo", table_name="fct_bookings")),
            from_source_alias="a",
            limit=1,
        ),
        plan_id="plan0",
        sql_client=sql_client,
    )


@pytest.mark.parametrize(
    "renderer, expected_where",
    (
        pytest.param(
            PostgresSQLSqlPlanRenderer(),
            "WHERE EXISTS (\n  SELECT 1\n  FROM demo.shops b\n  WHERE shop = 'north' OR ds = '2020-02-10' -- note\n)",
            id="postgres",
        ),
        # BigQuery refuses an `EXISTS` without an equality between a column of each table.
        pytest.param(
            BigQuerySqlPlanRenderer(),
            "WHERE (\n  SELECT COUNTIF(\n    shop = 'north' OR ds = '2020-02-10' -- note\n  )\n  FROM demo.shops b\n) > 0",
            id="bigquery",
        ),
    ),
)
@pytest.mark.parametrize("has_other_filter", (False, True))
def test_semi_join(renderer: SqlPlanRenderer, expected_where: str, has_other_filter: bool) -> None:
    """Engines without a semi-join look for a match in the WHERE. A comment in the filter doesn't hide what follows."""
    sql = renderer.render_sql_plan(
        SqlPlan(
            SqlSelectStatementNode.create(
                description="test",
                select_columns=(
                    SqlSelectColumn(
                        expr=SqlColumnReferenceExpression.create(SqlColumnReference("a", "ds")), column_alias="ds"
                    ),
                ),
                from_source=SqlTableNode.create(SqlTable(schema_name="demo", table_name="days")),
                from_source_alias="a",
                join_descs=(
                    SqlJoinDescription(
                        right_source=SqlTableNode.create(SqlTable(schema_name="demo", table_name="shops")),
                        right_source_alias="b",
                        join_type=SqlJoinType.SEMI,
                        on_condition=SqlStringExpression.create("shop = 'north' OR ds = '2020-02-10' -- note"),
                    ),
                ),
                where=SqlStringExpression.create("ds > '2020-02-01' OR ds IS NULL") if has_other_filter else None,
            )
        )
    ).sql
    if has_other_filter:
        expected_where += "\n  AND (\n    ds > '2020-02-01' OR ds IS NULL\n  )"
    if not sql.endswith(f"FROM demo.days a\n{expected_where}"):
        pytest.fail(f"Expected {expected_where}, got:\n{sql}")
