from __future__ import annotations

import dataclasses
import itertools
import logging
from collections.abc import Mapping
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
)

from ehat.sql.sql_plan import SqlSelectColumn
from ehat.sql.sql_select_node import SqlSelectStatementNode

logger = logging.getLogger(__name__)

# Approximate percentiles aren't here, as they work with GROUP BY.
_FUNCTION_TYPE_TO_WINDOW_FUNCTION: Mapping[SqlPercentileFunctionType, SqlWindowFunction] = {
    SqlPercentileFunctionType.CONTINUOUS: SqlWindowFunction.PERCENTILE_CONT,
    SqlPercentileFunctionType.DISCRETE: SqlWindowFunction.PERCENTILE_DISC,
}


class PercentileWindowSqlBuilder:
    """Calculates exact percentiles in a SELECT with a window function, for engines that only have that, like BigQuery.

    The function returns the percentile of a group in each row of the group, and `MAX` keeps one of them. e.g. from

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

    Without a GROUP BY, this returns one row even if there are no rows to read, which `SELECT DISTINCT` doesn't.
    """

    def __init__(self, select_node: SqlSelectStatementNode) -> None:
        """Initializer.

        Args:
            select_node: The SELECT with the percentiles. It reads from one subquery, without joins.
        """
        source_node = select_node.from_source.as_select_node
        assert source_node is not None and not select_node.join_descs, "Expected a SELECT from one subquery"
        self._select_node = select_node
        self._source_columns = source_node.select_columns
        self._percentile_columns: list[SqlSelectColumn] = []
        # A dimension can have such a name as well, e.g. `percentile_0` of the entity `ehat`.
        source_names = {column.column_alias.lower() for column in self._source_columns}
        names = (f"ehat__percentile_{number}" for number in itertools.count())
        self._unused_names = (name for name in names if name not in source_names)

    @cached_property
    def _source_alias(self) -> str:
        """This is `a` in the example. It's only created for a percentile, so that other queries keep their aliases."""
        return SequentialIdGenerator.create_next_id(StaticIdPrefix.SUB_QUERY).str_value

    def build(self) -> SqlSelectStatementNode:
        """Return the new SELECT, or the same one if it has no exact percentiles."""
        node = self._select_node
        select_columns = tuple(
            dataclasses.replace(column, expr=self._replace_percentiles(column.expr)) for column in node.select_columns
        )
        if len(self._percentile_columns) == 0:
            return node
        return SqlSelectStatementNode.create(
            description=node.description,
            select_columns=select_columns,
            from_source=SqlSelectStatementNode.create(
                description="Calculate Percentiles",
                select_columns=(
                    *(
                        SqlSelectColumn(column.reference_from(self._source_alias), column.column_alias)
                        for column in self._source_columns
                    ),
                    *self._percentile_columns,
                ),
                from_source=node.from_source,
                from_source_alias=self._source_alias,
                where=self._read_from_source(node.where) if node.where else None,
            ),
            from_source_alias=node.from_source_alias,
            group_bys=node.group_bys,
        )

    def _replace_percentiles(self, expr: SqlExpressionNode) -> SqlExpressionNode:
        """Replace exact percentiles, which can also be in a function, e.g. `COALESCE(<median of b.amount>, 0)`."""
        function_expr = expr.as_aggregate_function_expression
        if function_expr is not None:
            arguments = tuple(self._replace_percentiles(argument) for argument in function_expr.sql_function_args)
            if all(new is old for new, old in zip(arguments, function_expr.sql_function_args)):
                return expr
            return SqlAggregateFunctionExpression.create(function_expr.sql_function, arguments)
        percentile_expr = expr.as_percentile_expression
        if percentile_expr is None:
            return expr
        window_function = _FUNCTION_TYPE_TO_WINDOW_FUNCTION.get(percentile_expr.percentile_args.function_type)
        if window_function is None:
            return expr

        value_expr = self._read_from_source(percentile_expr.order_by_arg)
        if window_function is SqlWindowFunction.PERCENTILE_CONT:
            value_expr = SqlCastToDoubleExpression.create(value_expr)
        percentile_column = SqlSelectColumn(
            expr=SqlWindowFunctionExpression.create(
                sql_function=window_function,
                sql_function_args=(
                    value_expr,
                    SqlStringExpression.create(str(percentile_expr.percentile_args.percentile), used_columns=()),
                ),
                partition_by_args=tuple(self._read_from_source(column.expr) for column in self._select_node.group_bys),
            ),
            column_alias=next(self._unused_names),
        )
        self._percentile_columns.append(percentile_column)
        return SqlAggregateFunctionExpression.create(
            SqlFunction.MAX, (percentile_column.reference_from(self._select_node.from_source_alias),)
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
