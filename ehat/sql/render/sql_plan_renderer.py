from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Sequence

from ehat_semantics.sql.sql_bind_parameters import SqlBindParameterSet
from ehat_semantics.sql.sql_exprs import (
    SqlExpressionNode,
)
from ehat_semantics.sql.sql_join_type import SqlJoinType
from ehat_semantics.toolkit.string_helpers import ehat_indent
from typing_extensions import override

from ehat.sql.render.expr_renderer import (
    DefaultSqlExpressionRenderer,
    SqlExpressionRenderer,
    SqlExpressionRenderResult,
    render_clause,
    restore_line_breaks,
)
from ehat.sql.render.rendering_constants import SqlRenderingConstants
from ehat.sql.sql_cte_node import SqlCteNode
from ehat.sql.sql_plan import (
    SqlPlan,
    SqlPlanNode,
    SqlPlanNodeVisitor,
    SqlSelectColumn,
)
from ehat.sql.sql_select_node import SqlJoinDescription, SqlOrderByDescription, SqlSelectStatementNode
from ehat.sql.sql_select_text_node import SqlSelectTextNode
from ehat.sql.sql_table_node import SqlTableNode

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SqlPlanRenderResult:  # noqa: D101
    # The SQL string that could be run.
    sql: str
    # The execution parameters that should be specified along with the SQL str to execute()
    bind_parameter_set: SqlBindParameterSet

    @property
    def without_descriptions(self) -> SqlPlanRenderResult:
        """Return the SQL query without the inline descriptions."""
        return SqlPlanRenderResult(
            sql="\n".join(line for line in self.sql.split("\n") if not line.strip().startswith("--")),
            bind_parameter_set=self.bind_parameter_set,
        )


class SqlPlanRenderer(SqlPlanNodeVisitor[SqlPlanRenderResult], ABC):
    """Renders SQL plans to a string."""

    def _render_node(self, node: SqlPlanNode) -> SqlPlanRenderResult:
        return node.accept(self)

    def render_sql_plan(self, sql_query_plan: SqlPlan) -> SqlPlanRenderResult:  # noqa: D102
        result = self._render_node(sql_query_plan.render_node)
        return SqlPlanRenderResult(restore_line_breaks(result.sql), result.bind_parameter_set)

    @property
    @abstractmethod
    def expr_renderer(self) -> SqlExpressionRenderer:
        """Return the renderer that this uses to render expressions."""
        pass


@dataclass
class StringJoinDescription:
    """Helper class to store the join clause as a string. Useful to avoid logic in the Jinja template."""

    join_source_str: str
    join_source_is_a_table: bool
    join_source_alias: str
    on_condition_str: str


class DefaultSqlPlanRenderer(SqlPlanRenderer):
    """Renders an SQL plan following ANSI SQL."""

    # The renderer that is used to render the SQL expressions.
    EXPR_RENDERER = DefaultSqlExpressionRenderer()

    # Whether a SELECT with joins needs `src.foo AS foo` instead of `src.foo`.
    REQUIRES_COLUMN_ALIAS_WITH_JOINS = False

    def _render_description_section(self, description: str) -> Optional[SqlPlanRenderResult]:
        """Render the description section as a comment.

        e.g.
        -- Description of the node.

        """
        if len(description) == 0:
            return None
        description_lines = [f"-- {x}" for x in description.split("\n") if x]
        return SqlPlanRenderResult("\n".join(description_lines), SqlBindParameterSet())

    @override
    def visit_cte_node(self, node: SqlCteNode) -> SqlPlanRenderResult:
        lines = []
        collected_bind_parameters = []
        lines.append(f"{node.cte_alias} AS (")
        select_statement_render_result = node.select_statement.accept(self)
        lines.append(ehat_indent(select_statement_render_result.sql, indent_prefix=SqlRenderingConstants.INDENT))
        collected_bind_parameters.append(select_statement_render_result.bind_parameter_set)
        lines.append(")")

        return SqlPlanRenderResult(
            sql="\n".join(lines), bind_parameter_set=SqlBindParameterSet.merge_iterable(collected_bind_parameters)
        )

    def _render_cte_sections(self, cte_nodes: Sequence[SqlCteNode]) -> Optional[SqlPlanRenderResult]:
        """Convert the CTEs into a series of `WITH` clauses.

        e.g.
            WITH cte_alias_0 AS (
                ...
            )
            cte_alias_1 AS (
                ...
            )
            ...
        """
        if len(cte_nodes) == 0:
            return None

        cte_render_results = tuple(self.visit_cte_node(cte_node) for cte_node in cte_nodes)

        return SqlPlanRenderResult(
            sql="WITH " + "\n, ".join(cte_render_result.sql + "\n" for cte_render_result in cte_render_results),
            bind_parameter_set=SqlBindParameterSet.merge_iterable(
                [cte_render_result.bind_parameter_set for cte_render_result in cte_render_results]
            ),
        )

    def _get_select_expr_renderer(self, node: SqlSelectStatementNode) -> SqlExpressionRenderer:
        """The renderer for the select columns of the given node. Override for engines where it depends on the node."""
        return self.EXPR_RENDERER

    def _render_select_columns_section(
        self,
        select_columns: Sequence[SqlSelectColumn],
        num_parents: int,
        distinct: bool,
        expr_renderer: SqlExpressionRenderer,
    ) -> SqlPlanRenderResult:
        """Convert the select columns into a "SELECT" section.

        e.g.
        SELECT
          1 AS bookings
          , listing_id AS listing
          ...

        Returns a tuple of the "SELECT" section as a string and the associated execution parameters.
        """
        params = SqlBindParameterSet()
        select_section_lines = ["SELECT DISTINCT" if distinct else "SELECT"]
        first_column = True
        for select_column in select_columns:
            expr_rendered = expr_renderer.render_sql_expr(select_column.expr)
            # Merge all execution parameters together. Similar pattern follows below.
            params = params.merge(expr_rendered.bind_parameter_set)

            column_select_str = f"{expr_rendered.sql} AS {expr_renderer.render_column_name(select_column.column_alias)}"

            # For cases where the alias is the same as column like "src.foo AS foo", just render it as "src.foo"
            column_reference_expression = select_column.expr.as_column_reference_expression
            if (
                column_reference_expression is not None
                and column_reference_expression.col_ref.column_name == select_column.column_alias
                and (
                    num_parents <= 1
                    or not column_reference_expression.should_render_table_alias
                    or not self.REQUIRES_COLUMN_ALIAS_WITH_JOINS
                )
            ):
                column_select_str = expr_rendered.sql

            if first_column:
                first_column = False
                select_section_lines.append(ehat_indent(column_select_str, indent_prefix=SqlRenderingConstants.INDENT))
            else:
                select_section_lines.append(
                    ehat_indent(", " + column_select_str, indent_prefix=SqlRenderingConstants.INDENT)
                )

        return SqlPlanRenderResult("\n".join(select_section_lines), params)

    def _render_aliased_table_expression(self, table_sql: str, alias: str) -> str:
        # A table can be referred to by its name without an alias, e.g. `trips.fare` for `FROM demo.trips`.
        if table_sql.split(".")[-1] == alias:
            return table_sql
        return f"{table_sql} {alias}"

    def _render_from_section(self, from_source: SqlPlanNode, from_source_alias: str) -> SqlPlanRenderResult:
        """Convert the node into a "FROM" section.

        e.g.
        FROM (
          SELECT
            1 AS bookings
            ...
        )

        Returns a tuple of the "FROM" section as a string and the associated execution parameters.
        """
        from_section_lines = []

        if from_source.as_sql_table_node is not None:
            table_node_render_result = from_source.as_sql_table_node.accept(self)

            from_section_lines.append(
                f"FROM {self._render_aliased_table_expression(table_sql=table_node_render_result.sql, alias=from_source_alias)}"
            )
            return SqlPlanRenderResult(
                sql="\n".join(from_section_lines),
                bind_parameter_set=table_node_render_result.bind_parameter_set,
            )

        from_render_result = self._render_node(from_source)

        from_section_lines.append("FROM (")
        from_section_lines.append(ehat_indent(from_render_result.sql, indent_prefix=SqlRenderingConstants.INDENT))
        from_section_lines.append(f") {from_source_alias}")
        from_section = "\n".join(from_section_lines)

        return SqlPlanRenderResult(from_section, from_render_result.bind_parameter_set)

    def _render_joins_section(self, join_descriptions: Sequence[SqlJoinDescription]) -> Optional[SqlPlanRenderResult]:
        """Convert the join descriptions into a "JOIN" section.

        e.g.
        JOIN (
          SELECT...
        ) right
          ON left.ds = right.ds

        Returns a tuple of the "JOIN" section as a string and the associated execution parameters.
        """
        if len(join_descriptions) == 0:
            return None

        params = SqlBindParameterSet()
        join_section_lines = []
        for join_description in join_descriptions:
            # Render the source for the join
            right_source_rendered = self._render_node(join_description.right_source)
            params = params.merge(right_source_rendered.bind_parameter_set)

            # Render the on condition for the join
            on_condition_rendered: Optional[SqlExpressionRenderResult] = None
            if join_description.on_condition:
                on_condition_rendered = self.EXPR_RENDERER.render_sql_expr(join_description.on_condition)
                params = params.merge(on_condition_rendered.bind_parameter_set)

            if join_description.right_source.as_sql_table_node is not None:
                table = self._render_aliased_table_expression(
                    table_sql=right_source_rendered.sql, alias=join_description.right_source_alias
                )
                join_section_lines.append(f"{join_description.join_type.value} {table}")
            else:
                join_section_lines.append(f"{join_description.join_type.value} (")
                join_section_lines.append(
                    ehat_indent(right_source_rendered.sql, indent_prefix=SqlRenderingConstants.INDENT)
                )
                join_section_lines.append(f") {join_description.right_source_alias}")

            if on_condition_rendered:
                join_section_lines.append(
                    ehat_indent(f"ON {on_condition_rendered.sql}", indent_prefix=SqlRenderingConstants.INDENT)
                )
            if join_description.using_column_names:
                column_names = ", ".join(
                    self.EXPR_RENDERER.render_column_name(name) for name in join_description.using_column_names
                )
                join_section_lines.append(f"{SqlRenderingConstants.INDENT}USING ({column_names})")

        return SqlPlanRenderResult("\n".join(join_section_lines), params)

    def _render_where(self, where_expression: Optional[SqlExpressionNode]) -> Optional[SqlPlanRenderResult]:
        if where_expression is None:
            return None

        where_expression_render_result = self.EXPR_RENDERER.render_sql_expr(where_expression)
        where_section = f"WHERE {where_expression_render_result.sql}"
        return SqlPlanRenderResult(where_section, where_expression_render_result.bind_parameter_set)

    def _render_group_by_section(self, group_by_columns: Sequence[SqlSelectColumn]) -> Optional[SqlPlanRenderResult]:
        """Convert the group by columns into a "GROUP BY" section, e.g. `GROUP BY a.ds, a.country`."""
        if len(group_by_columns) == 0:
            return None
        rendered = tuple(self.EXPR_RENDERER.render_group_by_expr(column) for column in group_by_columns)
        return SqlPlanRenderResult(
            sql=render_clause("GROUP BY", [x.sql for x in rendered]),
            bind_parameter_set=SqlBindParameterSet.merge_iterable([x.bind_parameter_set for x in rendered]),
        )

    def _render_order_by_section(self, order_bys: Sequence[SqlOrderByDescription]) -> Optional[SqlPlanRenderResult]:
        """Convert the group by columns into a "GROUP BY" section.

        e.g.
        ORDER BY
          a.ds DESC
        """
        if len(order_bys) == 0:
            return None

        order_by_items: List[str] = []
        bind_parameters = []

        for order_by in order_bys:
            expression_render_result = self.EXPR_RENDERER.render_sql_expr(order_by.expr)
            order_by_items.append(expression_render_result.sql + (" DESC" if order_by.desc else ""))
            bind_parameters.append(expression_render_result.bind_parameter_set)

        return SqlPlanRenderResult(
            "ORDER BY " + ", ".join(order_by_items), SqlBindParameterSet.merge_iterable(bind_parameters)
        )

    def _render_limit_section(self, limit_value: Optional[int]) -> Optional[SqlPlanRenderResult]:
        """Convert the limit value into a LIMIT section.

        e.g.
        LIMIT 1
        """
        if limit_value is None:
            return None
        return SqlPlanRenderResult(sql=f"LIMIT {limit_value}", bind_parameter_set=SqlBindParameterSet())

    def _render_exists(self, join: SqlJoinDescription, where: Optional[SqlExpressionNode]) -> SqlPlanRenderResult:
        """Render a semi-join as a condition in the WHERE, for engines without native semi-join syntax."""
        source = self._render_from_section(join.right_source, join.right_source_alias)
        assert join.on_condition
        predicate = self.EXPR_RENDERER.render_sql_expr(join.on_condition)
        params = source.bind_parameter_set.merge(predicate.bind_parameter_set)
        sql = f"WHERE {self._render_has_match(source.sql, predicate.sql)}"
        if where:
            condition = self.EXPR_RENDERER.render_sql_expr(where)
            sql += f"\n  AND (\n{ehat_indent(condition.sql, indent_level=2)}\n  )"
            params = params.merge(condition.bind_parameter_set)
        return SqlPlanRenderResult(sql, params)

    def _render_has_match(self, from_section: str, condition: str) -> str:
        """Return a condition that is true if `condition` is true for a row of `from_section`."""
        inner = ehat_indent(f"SELECT 1\n{from_section}\nWHERE {condition}", indent_prefix=SqlRenderingConstants.INDENT)
        return f"EXISTS (\n{inner}\n)"

    def visit_select_statement_node(self, node: SqlSelectStatementNode) -> SqlPlanRenderResult:  # noqa: D102
        joins = node.join_descs
        where = self._render_where(node.where)
        if joins and joins[0].join_type is SqlJoinType.SEMI:
            # SqlClient imports the plan renderer.
            from ehat.protocols.sql_client import SqlEngine

            if self.EXPR_RENDERER.sql_engine not in (SqlEngine.DUCKDB, SqlEngine.DATABRICKS):
                (join,) = joins
                where = self._render_exists(join, node.where)
                joins = ()
        render_results = [
            self._render_description_section(node.description),
            self._render_cte_sections(node.cte_sources),
            self._render_select_columns_section(
                node.select_columns, 1 + len(node.join_descs), node.distinct, self._get_select_expr_renderer(node)
            ),
            self._render_from_section(node.from_source, node.from_source_alias),
            self._render_joins_section(joins),
            where,
            self._render_group_by_section(node.group_bys),
            self._render_order_by_section(node.order_bys),
            self._render_limit_section(node.limit),
        ]

        valid_render_results = tuple(render_result for render_result in render_results if render_result is not None)
        return SqlPlanRenderResult(
            sql="\n".join(render_result.sql for render_result in valid_render_results),
            bind_parameter_set=SqlBindParameterSet.merge_iterable(
                [render_result.bind_parameter_set for render_result in valid_render_results]
            ),
        )

    def visit_table_node(self, node: SqlTableNode) -> SqlPlanRenderResult:  # noqa: D102
        return SqlPlanRenderResult(
            sql=node.sql_table.sql,
            bind_parameter_set=SqlBindParameterSet(),
        )

    def visit_query_from_clause_node(self, node: SqlSelectTextNode) -> SqlPlanRenderResult:  # noqa: D102
        return SqlPlanRenderResult(
            sql=node.select_query.rstrip(),
            bind_parameter_set=SqlBindParameterSet(),
        )

    @property
    def expr_renderer(self) -> SqlExpressionRenderer:  # noqa: D102
        return self.EXPR_RENDERER
