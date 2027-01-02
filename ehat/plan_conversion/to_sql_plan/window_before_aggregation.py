from __future__ import annotations

import dataclasses
import itertools
import logging
from collections.abc import Mapping, Sequence
from functools import cached_property

from ehat_semantics.dag.id_prefix import StaticIdPrefix
from ehat_semantics.dag.sequential_id import SequentialIdGenerator
from ehat_semantics.sql.sql_exprs import (
    SqlAggregateFunctionExpression,
    SqlCastToDoubleExpression,
    SqlColumnReference,
    SqlColumnReferenceExpression,
    SqlColumnReplacements,
    SqlExpressionNode,
    SqlFunction,
    SqlPercentileFunctionType,
    SqlStringExpression,
    SqlWindowFunction,
    SqlWindowFunctionExpression,
    SqlWindowOrderByArgument,
)

from ehat.sql.sql_plan import SqlSelectColumn
from ehat.sql.sql_select_node import SqlSelectStatementNode

logger = logging.getLogger(__name__)

# Approximate percentiles aren't here, as they work with GROUP BY.
_FUNCTION_TYPE_TO_WINDOW_FUNCTION: Mapping[SqlPercentileFunctionType, SqlWindowFunction] = {
    SqlPercentileFunctionType.CONTINUOUS: SqlWindowFunction.PERCENTILE_CONT,
    SqlPercentileFunctionType.DISCRETE: SqlWindowFunction.PERCENTILE_DISC,
}


class WindowBeforeAggregationSqlBuilder:
    """Calculates values in a SELECT with a window function if there's no aggregation for them.

    That's `min_by` and `max_by`, and exact percentiles for engines without an aggregation for that, like BigQuery.

    The function returns the value of a group in each row of the group, and `MAX` keeps one of them. e.g. from

        SELECT b.status, COUNT(b.id) AS orders, <median of b.amount> AS median_amount
        FROM (...) b
        WHERE b.amount > 0
        GROUP BY b.status

    to

        SELECT b.status, COUNT(b.id) AS orders, MAX(b.ehat__percentile_0) AS median_amount
        FROM (
          SELECT
            a.status
            , a.id
            , a.amount
            , PERCENTILE_CONT(CAST(a.amount AS FLOAT64), 0.5) OVER (PARTITION BY a.status) AS ehat__percentile_0
          FROM (...) a
          WHERE a.amount > 0
        ) b
        GROUP BY b.status

    `max_by` is similar, with `FIRST_VALUE(a.price) OVER (PARTITION BY a.status ORDER BY ...) AS ehat__first_value_0`. In the
    SELECT that this gets, it doesn't have the `PARTITION BY` yet.

    Without a GROUP BY, this returns one row even if there are no rows to read, which `SELECT DISTINCT` doesn't.
    """

    def __init__(self, select_node: SqlSelectStatementNode, has_percentile_for_group_by: bool) -> None:
        """Initializer.

        Args:
            select_node: The SELECT with the aggregations. It reads from one subquery, without joins.
            has_percentile_for_group_by: Whether the engine has an aggregation for exact percentiles.
        """
        source_node = select_node.from_source.as_select_node
        assert source_node is not None and not select_node.join_descs, "Expected a SELECT from one subquery"
        self._select_node = select_node
        self._source_columns = source_node.select_columns
        self._has_percentile_for_group_by = has_percentile_for_group_by
        self._window_columns: list[SqlSelectColumn] = []
        self._description = "Calculate Percentiles"
        self._used_names = {column.column_alias.lower() for column in self._source_columns}

    @cached_property
    def _source_alias(self) -> str:
        """This is `a` in the example. It's only created if it's needed, so that other queries keep their aliases."""
        return SequentialIdGenerator.create_next_id(StaticIdPrefix.SUB_QUERY).str_value

    def build(self) -> SqlSelectStatementNode:
        """Return the new SELECT, or the same one if it only has aggregations of the engine."""
        node = self._select_node
        select_columns = tuple(
            dataclasses.replace(column, expr=self._replace_windows(column.expr)) for column in node.select_columns
        )
        if len(self._window_columns) == 0:
            return node
        return SqlSelectStatementNode.create(
            description=node.description,
            select_columns=select_columns,
            from_source=SqlSelectStatementNode.create(
                description=self._description,
                select_columns=(
                    *(
                        SqlSelectColumn(column.reference_from(self._source_alias), column.column_alias)
                        for column in self._source_columns
                    ),
                    *self._window_columns,
                ),
                from_source=node.from_source,
                from_source_alias=self._source_alias,
                where=self._read_from_source(node.where) if node.where else None,
            ),
            from_source_alias=node.from_source_alias,
            group_bys=node.group_bys,
        )

    def _replace_windows(self, expr: SqlExpressionNode) -> SqlExpressionNode:
        """Replace window functions, which can also be in a function, e.g. `COALESCE(<median of b.amount>, 0)`."""
        window_expr = expr.as_window_function_expression
        if window_expr is not None:
            self._description = "Calculate Values With Window Functions"
            return self._select_window(
                "first_value",
                window_expr.sql_function,
                sql_function_args=tuple(self._read_from_source(argument) for argument in window_expr.sql_function_args),
                order_by_args=tuple(
                    dataclasses.replace(argument, expr=self._read_from_source(argument.expr))
                    for argument in window_expr.order_by_args
                ),
            )
        function_expr = expr.as_aggregate_function_expression
        if function_expr is not None:
            arguments = tuple(self._replace_windows(argument) for argument in function_expr.sql_function_args)
            if all(new is old for new, old in zip(arguments, function_expr.sql_function_args)):
                return expr
            return SqlAggregateFunctionExpression.create(function_expr.sql_function, arguments)
        percentile_expr = expr.as_percentile_expression
        if percentile_expr is None or self._has_percentile_for_group_by:
            return expr
        window_function = _FUNCTION_TYPE_TO_WINDOW_FUNCTION.get(percentile_expr.percentile_args.function_type)
        if window_function is None:
            return expr

        value_expr = self._read_from_source(percentile_expr.order_by_arg)
        if window_function is SqlWindowFunction.PERCENTILE_CONT:
            value_expr = SqlCastToDoubleExpression.create(value_expr)
        return self._select_window(
            "percentile",
            window_function,
            sql_function_args=(
                value_expr,
                SqlStringExpression.create(str(percentile_expr.percentile_args.percentile), used_columns=()),
            ),
        )

    def _select_window(
        self,
        name: str,
        sql_function: SqlWindowFunction,
        sql_function_args: Sequence[SqlExpressionNode],
        order_by_args: Sequence[SqlWindowOrderByArgument] = (),
    ) -> SqlExpressionNode:
        """Add the value of each group to the subquery, and return the aggregation that reads it."""
        # A dimension can have such a name as well, e.g. `percentile_0` of the entity `ehat`.
        column_names = (f"ehat__{name}_{number}" for number in itertools.count())
        column_name = next(column_name for column_name in column_names if column_name not in self._used_names)
        self._used_names.add(column_name)
        window_column = SqlSelectColumn(
            expr=SqlWindowFunctionExpression.create(
                sql_function=sql_function,
                sql_function_args=sql_function_args,
                partition_by_args=tuple(self._read_from_source(column.expr) for column in self._select_node.group_bys),
                order_by_args=order_by_args,
            ),
            column_alias=column_name,
        )
        self._window_columns.append(window_column)
        return SqlAggregateFunctionExpression.create(
            SqlFunction.MAX, (window_column.reference_from(self._select_node.from_source_alias),)
        )

    def _read_from_source(self, expr: SqlExpressionNode) -> SqlExpressionNode:
        return expr.rewrite(
            SqlColumnReplacements(
                {
                    SqlColumnReference(
                        self._select_node.from_source_alias, column.column_alias
                    ): SqlColumnReferenceExpression.from_column_reference(self._source_alias, column.column_alias)
                    for column in self._source_columns
                },
                only_table_aliases=True,
            )
        )
