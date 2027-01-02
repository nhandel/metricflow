from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from ehat_semantics.sql.sql_exprs import (
    SqlAggregateFunctionExpression,
    SqlColumnAliasReferenceExpression,
    SqlColumnReference,
    SqlColumnReferenceExpression,
    SqlColumnReplacements,
    SqlComparison,
    SqlExpressionNode,
    SqlExpressionTreeLineage,
    SqlFunction,
    SqlLogicalExpression,
    SqlLogicalOperator,
)
from ehat_semantics.sql.sql_join_type import SqlJoinType
from ehat_semantics.toolkit.ehat_logging.lazy_formattable import LazyFormat
from ehat_semantics.toolkit.string_helpers import ehat_indent
from typing_extensions import override

from ehat.sql.optimizer.sql_query_plan_optimizer import SqlPlanOptimizer
from ehat.sql.sql_cte_node import SqlCteNode
from ehat.sql.sql_plan import (
    SqlPlanNode,
    SqlPlanNodeVisitor,
    SqlSelectColumn,
)
from ehat.sql.sql_select_node import SqlJoinDescription, SqlOrderByDescription, SqlSelectStatementNode
from ehat.sql.sql_select_text_node import SqlSelectTextNode
from ehat.sql.sql_table_node import SqlTableNode
from ehat_semantic_interfaces.transformations.convert_count import ConvertCountMetricToSumRule

logger = logging.getLogger(__name__)


@dataclass
class RewritableSqlClauses:
    """Stores clauses in a SQL query that should be rewritten when a node is reduced."""

    select_columns: List[SqlSelectColumn]
    wheres: List[SqlExpressionNode]
    group_bys: List[SqlSelectColumn]
    order_bys: List[SqlOrderByDescription]

    def rewrite(self, column_replacements: SqlColumnReplacements) -> None:
        """Rewrite all clauses using the given replacements."""
        self.select_columns = [
            SqlSelectColumn(expr=x.expr.rewrite(column_replacements), column_alias=x.column_alias)
            for x in self.select_columns
        ]
        self.wheres = [x.rewrite(column_replacements=column_replacements) for x in self.wheres]
        self.group_bys = [
            SqlSelectColumn(expr=x.expr.rewrite(column_replacements), column_alias=x.column_alias)
            for x in self.group_bys
        ]
        self.order_bys = [
            SqlOrderByDescription(
                expr=x.expr.rewrite(column_replacements=column_replacements),
                desc=x.desc,
            )
            for x in self.order_bys
        ]

    def combine_wheres(self, additional_where_clauses: List[SqlExpressionNode]) -> Optional[SqlExpressionNode]:
        """Combine the WHERE clauses in this with the additional clauses to form a single WHERE clause."""
        all_where_clauses = self.wheres + additional_where_clauses
        if len(all_where_clauses) == 1:
            return all_where_clauses[0]
        elif len(all_where_clauses) > 1:
            return SqlLogicalExpression.create(
                operator=SqlLogicalOperator.AND,
                args=tuple(all_where_clauses),
            )
        return None

    @property
    def contains_ambiguous_exprs(self) -> bool:
        """Returns true if any of the clauses have ambiguous expressions that will be difficult to re-write."""
        return any(
            [x.expr.lineage.contains_ambiguous_exprs for x in self.select_columns]
            + [x.lineage.contains_ambiguous_exprs for x in self.wheres]
            + [x.expr.lineage.contains_ambiguous_exprs for x in self.group_bys]
            + [x.expr.lineage.contains_ambiguous_exprs for x in self.order_bys]
        )


def _captures_raw_sql_alias(node: SqlSelectStatementNode, source: SqlSelectStatementNode) -> bool:
    """Keep raw SQL in its original scope when SELECT aliases can shadow unqualified inputs."""
    # ClickHouse can substitute a new alias in WHERE or SELECT, e.g. day AS orders, revenue / orders.
    if source.where is not None and source.where.lineage.contains_string_exprs:
        return True
    new_aliases = {
        column.column_alias
        for column in node.select_columns
        if column.expr.as_column_reference_expression is None
        or column.expr.as_column_reference_expression.col_ref.column_name != column.column_alias
    }
    # Absence proves no capture. A substring match (e.g. id in order_id) is conservative.
    return bool(new_aliases) and any(
        alias in raw.sql_expr
        for column in source.select_columns
        for raw in column.expr.lineage.string_exprs
        if not raw.has_known_columns
        for alias in new_aliases
    )


class SqlRewritingSubQueryReducerVisitor(SqlPlanNodeVisitor[SqlPlanNode]):
    """Visits the SQL query plan to simplify sub-queries. On each visit, return a simplified node.

    Unlike SqlSubQueryReducerVisitor, this will re-write expressions to realize more reductions.
    """

    def __init__(  # noqa: D107
        self, has_ambiguous_alias_resolution: bool = False, use_column_alias_in_group_bys: bool = False
    ) -> None:
        self._has_ambiguous_alias_resolution = has_ambiguous_alias_resolution
        self._use_column_alias_in_group_bys = use_column_alias_in_group_bys

    def _reduce_parents(
        self,
        node: SqlSelectStatementNode,
    ) -> SqlSelectStatementNode:
        """Apply the reducing operation to the parent select statements."""
        return SqlSelectStatementNode.create(
            description=node.description,
            select_columns=node.select_columns,
            from_source=node.from_source.accept(self),
            from_source_alias=node.from_source_alias,
            cte_sources=tuple(
                cte_source.with_new_select(cte_source.select_statement.accept(self)) for cte_source in node.cte_sources
            ),
            join_descs=tuple(
                SqlJoinDescription(
                    right_source=join_desc.right_source.accept(self),
                    right_source_alias=join_desc.right_source_alias,
                    on_condition=join_desc.on_condition,
                    join_type=join_desc.join_type,
                )
                for join_desc in node.join_descs
            ),
            group_bys=node.group_bys,
            order_bys=node.order_bys,
            where=node.where,
            limit=node.limit,
            distinct=node.distinct,
        )

    @staticmethod
    def _combined_lineage(node: SqlSelectStatementNode) -> SqlExpressionTreeLineage:
        return SqlExpressionTreeLineage.merge_iterable(
            tuple(x.expr.lineage for x in node.select_columns)
            + ((node.where.lineage,) if node.where else ())
            + tuple(x.expr.lineage for x in node.group_bys)
            + tuple(x.expr.lineage for x in node.order_bys)
        )

    @staticmethod
    def _statement_contains_difficult_expressions(node: SqlSelectStatementNode) -> bool:
        combined_lineage = SqlRewritingSubQueryReducerVisitor._combined_lineage(node)
        return combined_lineage.contains_string_exprs or combined_lineage.contains_column_alias_exprs

    @staticmethod
    def _strings_can_replace_aliases(node: SqlSelectStatementNode, string_columns: Sequence[SqlSelectColumn]) -> bool:
        """Whether `node` can use the SQL text in the source columns, e.g. `SUM(src.x)` -> `SUM(price * quantity)`.

        The text can't be in the GROUP BY as it can have a special meaning there, e.g. `GROUP BY 1`. As it might be long
        or not deterministic, it can be used only once. If it might have an aggregate, e.g. `COUNT(*)`, it can only be
        selected.
        """
        string_aliases = {column.column_alias for column in string_columns}
        lineage = SqlExpressionTreeLineage.merge_iterable(
            tuple(x.expr.lineage for x in node.select_columns) + ((node.where.lineage,) if node.where else ())
        )
        used_aliases = [
            x.col_ref.column_name for x in lineage.column_reference_exprs if x.col_ref.column_name in string_aliases
        ]
        only_selects = not (node.where or node.group_bys or lineage.contains_aggregate_exprs)
        return (
            (only_selects or all(x.is_row_level for column in string_columns for x in column.expr.lineage.string_exprs))
            and len(used_aliases) == len(set(used_aliases))
            and string_aliases.isdisjoint(
                x.col_ref.column_name for column in node.group_bys for x in column.expr.lineage.column_reference_exprs
            )
        )

    @staticmethod
    def _use_count(node: SqlSelectStatementNode) -> SqlSelectStatementNode:
        """Write a sum of `CASE WHEN x IS NOT NULL THEN 1 ELSE 0 END` as `COUNT(x)`.

        Without a GROUP BY, the results differ for an empty input: the sum is NULL and the count is 0.
        """
        if not node.group_bys:
            return node

        select_columns = []
        for column in node.select_columns:
            aggregate = column.expr.as_aggregate_function_expression
            summed = (
                aggregate.sql_function_args[0].as_string_expression
                if aggregate and aggregate.sql_function is SqlFunction.SUM
                else None
            )
            if (
                summed
                and summed.has_known_columns
                and ConvertCountMetricToSumRule.COUNT_CONVERSION_RE.match(summed.sql_expr)
            ):
                count = SqlAggregateFunctionExpression.create(SqlFunction.COUNT, summed.parent_nodes)
                column = SqlSelectColumn(expr=count, column_alias=column.column_alias)
            select_columns.append(column)
        return node.with_select_columns(select_columns)

    @staticmethod
    def _select_columns_are_column_references(select_columns: Tuple[SqlSelectColumn, ...]) -> bool:
        for select_column in select_columns:
            if not select_column.expr.as_column_reference_expression:
                return False
        return True

    @staticmethod
    def _only_copies_columns(node: SqlSelectStatementNode, parent_node: SqlSelectStatementNode) -> bool:
        """Whether `node` has the columns of its parent and the same rows, except for the order and a limit."""
        return (
            node.where is None
            and len(node.group_bys) == 0
            and len(parent_node.order_bys) == 0
            and [column.column_alias for column in node.select_columns]
            == [column.column_alias for column in parent_node.select_columns]
            and all(
                column.expr.matches(
                    SqlColumnReferenceExpression.from_column_reference(node.from_source_alias, column.column_alias)
                )
                for column in node.select_columns
            )
        )

    @staticmethod
    def _select_column_for_alias(column_alias: str, select_columns: Sequence[SqlSelectColumn]) -> SqlSelectColumn:
        for select_column in select_columns:
            if select_column.column_alias == column_alias:
                return select_column
        raise RuntimeError(f"Column alias {repr(column_alias)} not in SELECT columns: {select_columns}")

    @staticmethod
    def _is_simple_source(node: SqlSelectStatementNode, *, nullable: bool, can_move_filter: bool) -> bool:
        """Returns true if the node is simple.

        Simple is defined as having no DISTINCT, JOINs, GROUP BYs, ORDER BYs, LIMIT, functions, random values or
        strings in the column select, and no WHERE that has to be evaluated before the join. Strings are avoided so
        that the child node doesn't use the string expression in a group by or cause aliasing issues when used in the
        child query. Aggregate functions are avoided due to the nature of applying on grouped rows which is
        essentially the effect as group bys and should be treated in here as such.

        e.g.

        Reducing

        SELECT
          a.col AS a_col
          , b.col AS b_col
        FROM (
           SELECT
             col AS col -- "col" is a string expression, not a column reference expression.
             , src0.join_key AS join_key
           FROM foo src0
        ) a
        JOIN b
        ON a.join_key = b.join_key

        to

        SELECT
          col AS a_col
          , b.col AS b_col
        FROM foo src0
        JOIN b
        ON a.join_key = b.join_key

        will throw an ambiguous column error on "col".
        """
        for select_column in node.select_columns:
            # A constant on the nullable side of an outer join must still become NULL
            # for an unmatched row. Inlining it would give that row the constant.
            if nullable and not select_column.expr.lineage.column_reference_exprs:
                return False
            # Likewise, `CASE WHEN x IS NOT NULL THEN 1 ELSE 0 END` must be NULL instead of 0 for an unmatched row.
            if nullable and select_column.expr.lineage.string_exprs:
                return False
            if select_column.expr.lineage.contains_string_exprs:
                return False
            if select_column.expr.lineage.contains_column_alias_exprs:
                return False
            # Inlining even a scalar function like COALESCE(x, 0) across an outer join can
            # turn a missing row's NULL into a value. Window functions also depend on row scope.
            if select_column.expr.lineage.function_exprs:
                return False
            # Same reasoning as in _current_node_can_be_reduced: substituting a
            # non-deterministic expression past its alias changes query semantics.
            if not select_column.expr.is_deterministic:
                return False
        return (
            not node.distinct
            and len(node.join_descs) == 0
            and len(node.group_bys) == 0
            and len(node.order_bys) == 0
            and node.limit is None
            and (
                not node.where
                or (
                    can_move_filter
                    and not nullable
                    and node.where.is_deterministic
                    # A name without a table could mean a column of another table after the join.
                    and not node.where.lineage.string_exprs
                    and not node.where.lineage.contains_column_alias_exprs
                )
            )
        )

    def _current_node_can_be_reduced(self, node: SqlSelectStatementNode) -> bool:
        """Returns true if the given node can be reduced with the parent node.

        Reducing this node means eliminating the SELECT of this node and merging it with the parent SELECT. This
        checks for the cases where we are able to reduce.
        """
        # If this node has joins, then don't collapse this as it can be complex.
        if len(node.join_descs) > 0:
            return False

        # If the parent node defines CTEs, don't reduce for simplicity. It's possible to improve this by keeping track
        # of the CTE-alias mapping as the SQL plan is traversed and then allowing for reduction if there are no
        # alias collisions (e.g. with other CTEs or the alias in the FROM clause).
        from_clause_node = node.from_source.as_select_node
        if from_clause_node is not None:
            if len(from_clause_node.cte_sources) > 0:
                return False

        # If the parent node is not a SELECT statement, then this can't be collapsed. e.g. with a table as a parent like
        # SELECT foo FROM bar
        from_source_node_as_select_node = node.from_source.as_select_node
        if from_source_node_as_select_node is None:
            return False

        # Moving LIMIT past a filter, aggregation or sort can change the rows.
        # A plain projection may still merge consecutive limits, including zero.
        if from_source_node_as_select_node.limit is not None and (
            node.distinct
            or node.where is not None
            or node.group_bys
            or node.order_bys
            or not self._select_columns_are_column_references(node.select_columns)
        ):
            return False

        # More conditions where we don't want to collapse. It's not impossible with these cases, but not reducing in
        # these cases for simplicity.

        # Re-writing string expressions / column alias expressions not yet supported, so don't reduce in those cases.
        if SqlRewritingSubQueryReducerVisitor._statement_contains_difficult_expressions(node):
            return False

        # Filters can have text that names a column in a way that can't be rewritten, e.g. a name that a user typed.
        if any(
            column.column_alias.lower() in text.lower()
            for string_expr in self._combined_lineage(node).string_exprs
            for text in string_expr.text_around_columns
            for column in from_source_node_as_select_node.select_columns
        ):
            return False

        # Aggregates can't be in a WHERE, in a GROUP BY or in another aggregate.
        if any(
            col.expr.lineage.contains_aggregate_exprs for col in from_source_node_as_select_node.select_columns
        ) and (
            node.where
            or node.group_bys
            or any(col.expr.lineage.contains_aggregate_exprs for col in node.select_columns)
        ):
            return False

        # Don't reduce if the ORDER BYs aren't column reference expressions or column alias reference expressions for simplicity.
        # Also for simplicity, the ORDER BY must match one of the SELECT expressions.
        for order_by in node.order_bys or from_source_node_as_select_node.order_bys:
            try:
                if not self._get_matching_column_for_order_by(
                    order_by_expr=order_by.expr, select_columns=node.select_columns
                ):
                    return False
            except RuntimeError:
                return False

        # Only a SELECT that copies the columns of a distinct select can be dropped.
        if from_source_node_as_select_node.distinct:
            return self._only_copies_columns(node, from_source_node_as_select_node)

        # Flattening only substitutes referenced columns. Dropping the last aggregate here
        # would undo the pruner's cardinality protection, e.g. SELECT 1 FROM (SELECT SUM(x) ...).
        projected_aliases = {
            reference.col_ref.column_name
            for column in node.select_columns
            for reference in column.expr.lineage.column_reference_exprs
            if reference.col_ref.table_alias == node.from_source_alias
        }
        if from_source_node_as_select_node.missing_aggregate_aliases(projected_aliases):
            return False

        # Skip this case for simplicity of reasoning.
        if len(node.order_bys) > 0 and len(from_source_node_as_select_node.order_bys) > 0:
            return False

        # Skip this case for simplicity of reasoning.
        if len(from_source_node_as_select_node.group_bys) > 0 and len(node.group_bys) > 0:
            return False

        current_select_column_refs = {
            select_column.expr.as_column_reference_expression.col_ref.column_name
            for select_column in node.select_columns
            if select_column.expr.as_column_reference_expression
        }

        # Skip this case for readability. The keys of joined metrics are long as well, e.g. `COALESCE(a.day, b.day)`. They are
        # fine if this only copies them.
        if any(
            col.expr.is_verbose
            and not (from_source_node_as_select_node.join_descs and col.column_alias in current_select_column_refs)
            for col in from_source_node_as_select_node.select_columns
        ):
            return False

        # A window function needs all rows of the parent, so a filter or a group can't be in the same SELECT.
        if any(
            function_expr.as_window_function_expression
            for col in from_source_node_as_select_node.select_columns
            for function_expr in col.expr.lineage.function_exprs
        ):
            return False

        # Reducing substitutes the parent's select expressions into the places that
        # reference them. A non-deterministic expression (e.g. GEN_RANDOM_UUID() selected
        # as a de-duplication key) would then be re-evaluated at every reference site
        # instead of once, which changes the meaning of the query.
        if any(not col.expr.is_deterministic for col in from_source_node_as_select_node.select_columns):
            return False

        # If there is a column in the parent group by that is not used in the current select statement, don't reduce or it
        # would leave an unselected column in the group by and change the meaning of the query. For example, in the SQL
        # below, reducing would remove the `is_instant` from the select statement.
        #
        # SELECT
        #   bookings
        #   , 2 * bookings AS twice_bookings
        # FROM (
        #   SELECT,
        #     SUM(bookings) AS bookings
        #     , fct_bookings_src.is_instant
        #   FROM demo.fct_bookings fct_bookings_src
        #   GROUP BY fct_bookings_src.is_instant
        # ) src
        #
        # Note: this is not as fine-tuned as it could be. This checks if all parent group bys are used in the current select
        # columns as column reference expressions. If any are used in different types of expressions, we could reduce but
        # won't. This is just limited by the complexity of different expressions that might be used.
        all_parent_group_bys_used_in_current_select = True
        for group_by in from_source_node_as_select_node.group_bys:
            parent_group_by_select = SqlGroupByRewritingVisitor._find_matching_select(
                expr=group_by.expr, select_columns=from_source_node_as_select_node.select_columns
            )
            if parent_group_by_select and parent_group_by_select.column_alias not in current_select_column_refs:
                all_parent_group_bys_used_in_current_select = False
        if not all_parent_group_bys_used_in_current_select:
            return False

        # If the parent has a GROUP BY and this has a WHERE, avoid reducing as the WHERE could reference an
        # aggregation expression.
        if len(from_source_node_as_select_node.group_bys) > 0 and node.where:
            return False

        if self._has_ambiguous_alias_resolution and _captures_raw_sql_alias(node, from_source_node_as_select_node):
            return False

        if not self._select_columns_are_column_references(node.select_columns):
            # Merge only if that doesn't repeat an aggregate, a formula or a ratio, e.g. `trips / NULLIF(trips, 0)` ->
            # `SUM(ones) / NULLIF(SUM(ones), 0)`.
            column_name_to_use_count = Counter(
                column.col_ref.column_name
                for select in node.select_columns
                for column in select.expr.lineage.column_reference_exprs
            )
            if any(
                column_name_to_use_count[column.column_alias] > 1
                and (
                    column.expr.lineage.contains_aggregate_exprs
                    or any(not x.is_row_level for x in column.expr.lineage.string_exprs)
                    or any(x.as_ratio_computation_expression for x in column.expr.lineage.other_exprs)
                )
                for column in from_source_node_as_select_node.select_columns
            ):
                return False

            # With `GROUP BY month`, BigQuery only allows the whole expression of `month` in the SELECT, and not a formula with
            # it, e.g. `CASE WHEN DATE_TRUNC(ds, month) > '2020-01-01' THEN SUM(a) END`.
            if self._use_column_alias_in_group_bys:
                calculated_group_by_names = {
                    column.column_alias
                    for column in from_source_node_as_select_node.select_columns
                    if not column.expr.as_column_reference_expression
                    and any(column.expr.matches(x.expr) for x in from_source_node_as_select_node.group_bys)
                }
                if any(
                    column.col_ref.column_name in calculated_group_by_names
                    for select in node.select_columns
                    if not select.expr.as_column_reference_expression
                    for column in select.expr.lineage.column_reference_exprs
                ):
                    return False

            # After joining metrics, only the formula of a user stays readable, e.g. `a - b` -> `MAX(x.a) - MAX(y.b)`. The
            # division for a ratio has casts as well.
            if (
                from_source_node_as_select_node.group_bys
                and from_source_node_as_select_node.join_descs
                and not all(
                    select.expr.as_column_reference_expression or select.expr.as_string_expression
                    for select in node.select_columns
                )
            ):
                return False

        # If this has a GROUP BY that uses string columns from the parent select node, don't reduce as string columns can
        # have special meanings in a GROUP BY. For example,
        #
        # SELECT
        #   a.col1 AS col1
        #   , a.col2 AS col2
        # FROM (
        #   SELECT
        #     b.col1 AS col1
        #     , 1 AS col2
        #   FROM foo b
        # ) a
        # GROUP BY a.col2
        #
        # would be rewritten in the current algorithm to
        #
        # SELECT
        #   b.col1 AS col1
        #   , 1 AS col2
        # FROM foo b
        # GROUP by 1
        #
        # However, the GROUP BY would be wrong as the "1" string expression would be interpreted as selecting the 1st
        # item in the SELECT to group by.

        if not self._strings_can_replace_aliases(
            node=node,
            string_columns=[
                x for x in from_source_node_as_select_node.select_columns if x.expr.lineage.contains_string_exprs
            ],
        ):
            return False

        return True

    @staticmethod
    def _find_matching_table_alias(node: SqlSelectStatementNode, column_alias: str) -> Optional[str]:
        for select_column in node.select_columns:
            if select_column.column_alias == column_alias:
                column_reference_expr = select_column.expr.as_column_reference_expression
                if column_reference_expr:
                    return column_reference_expr.col_ref.table_alias
        return None

    @staticmethod
    def _get_column_replacements(parent_node: SqlSelectStatementNode, parent_node_alias: str) -> SqlColumnReplacements:
        column_replacements = {}
        for select_column in parent_node.select_columns:
            column_reference = SqlColumnReference(
                table_alias=parent_node_alias,
                column_name=select_column.column_alias,
            )
            column_replacements[column_reference] = select_column.expr.rewrite(should_render_table_alias=True)

        return SqlColumnReplacements(column_replacements)

    @staticmethod
    def _rewrite_select_columns(
        old_select_columns: Tuple[SqlSelectColumn, ...], column_replacements: SqlColumnReplacements
    ) -> Tuple[SqlSelectColumn, ...]:
        return tuple(
            SqlSelectColumn(expr=x.expr.rewrite(column_replacements), column_alias=x.column_alias)
            for x in old_select_columns
        )

    @staticmethod
    def _rewrite_where(
        column_replacements: SqlColumnReplacements,
        node_where: Optional[SqlExpressionNode] = None,
        parent_node_where: Optional[SqlExpressionNode] = None,
    ) -> Optional[SqlExpressionNode]:
        if node_where is None and parent_node_where is None:
            return None
        elif node_where and parent_node_where is None:
            return node_where.rewrite(column_replacements)
        elif node_where is None and parent_node_where:
            return parent_node_where

        # For type checking. The above conditionals should ensure the below.
        assert node_where
        assert parent_node_where
        rewritten_where = node_where.rewrite(column_replacements)
        # Both can have the same range of dates. Text could have a function with random values.
        if rewritten_where.matches(parent_node_where) and not rewritten_where.lineage.string_exprs:
            return parent_node_where
        return SqlLogicalExpression.create(
            operator=SqlLogicalOperator.AND,
            args=(rewritten_where, parent_node_where),
        )

    @staticmethod
    def _without_repeated_range(node: SqlSelectStatementNode) -> SqlSelectStatementNode:
        """Remove the WHERE if the subquery in FROM already has the same one, e.g. both have `day BETWEEN ...`.

        Only for filters without SQL text, as text could have a random function.
        """
        source = node.from_source.as_select_node
        if (
            node.where is None
            or source is None
            or source.where is None
            or node.where.lineage.string_exprs
            or source.where.lineage.string_exprs
            # A total has a row even if its WHERE is always false.
            or not node.where.lineage.column_reference_exprs
            # A table in a join can have the same alias as the table in the subquery.
            or any(
                reference.col_ref.table_alias != node.from_source_alias
                for reference in node.where.lineage.column_reference_exprs
            )
            # Adds rows where the columns of the subquery are NULL.
            or any(join.join_type is SqlJoinType.FULL_OUTER for join in node.join_descs)
        ):
            return node
        column_replacements = SqlRewritingSubQueryReducerVisitor._get_column_replacements(
            parent_node=source, parent_node_alias=node.from_source_alias
        )
        return node.with_where_clause(None) if node.where.rewrite(column_replacements).matches(source.where) else node

    @staticmethod
    def _find_matching_select_column(
        col_ref: SqlColumnReference, select_columns: Sequence[SqlSelectColumn]
    ) -> Optional[SqlSelectColumn]:
        for select_column in select_columns:
            column_reference_expression = select_column.expr.as_column_reference_expression
            if column_reference_expression and column_reference_expression.col_ref == col_ref:
                return select_column
        return None

    @staticmethod
    def _find_matching_select_column_from_alias_ref_expr(
        col_alias_ref_expr: SqlColumnAliasReferenceExpression, select_columns: Sequence[SqlSelectColumn]
    ) -> Optional[SqlSelectColumn]:
        for select_column in select_columns:
            column_reference_expression = select_column.expr.as_column_reference_expression
            if (
                column_reference_expression
                and column_reference_expression.col_ref.column_name == col_alias_ref_expr.column_alias
            ):
                return select_column
        return None

    def _rewrite_node_with_join(self, node: SqlSelectStatementNode) -> SqlSelectStatementNode:
        """Reduces nodes with joins if the join source is simple to reduce.

        Converts this:

        SELECT
          SUM(bookings_src.bookings) AS bookings
          listings_src.country_latest AS listing__country_latest
          bookings_src.ds AS ds
        FROM (
          SELECT
            fct_bookings_src.booking AS bookings
            , fct_bookings_src.ds AS ds
            , fct_bookings_src.listing_id AS listing
          FROM demo.fct_bookings fct_bookings_src
        ) bookings_src
        JOIN (
          SELECT
            dim_listings_src.country_latest AS country_latest
            , listing_id AS listing
          FROM demo.dim_listings dim_listings_src
        ) listings_src
        ON bookings_src.listing = listings_src.listing
        GROUP BY bookings_src.ds

        to:

        SELECT
          SUM(bookings_src.booking) AS bookings
          dim_listings_src.country_latest AS listing__country_latest
          bookings_src.ds AS ds
        FROM demo.fct_bookings fct_bookings_src
        JOIN demo.dim_listings dim_listings_src
        ON bookings_src.listing_id = dim_listings_src.listing_id
        GROUP BY bookings_src.ds
        """
        # An existence predicate can use raw SQL names from either side. Keep both
        # projections in scope, e.g. the inner listing and the outer shifted date.
        if any(join.join_type is SqlJoinType.SEMI for join in node.join_descs):
            return node

        # Check that there aren't any duplicates in source aliases, or else there would be a collision when reduced.
        # This check is conservative as it checks for duplicates in this node and parent nodes, but depending on
        # on which sources get reduced, there may not be a collision.
        from_source = node.from_source
        from_source_select = from_source.as_select_node
        from_source_alias = node.from_source_alias

        all_source_aliases = [from_source_alias]
        source_alias_set = {from_source_alias}

        if from_source_select:
            all_source_aliases.append(from_source_select.from_source_alias)
            source_alias_set.add(from_source_select.from_source_alias)

        for join_desc in node.join_descs:
            all_source_aliases.append(join_desc.right_source_alias)
            source_alias_set.add(join_desc.right_source_alias)
            joined_node_select = join_desc.right_source.as_select_node
            # A source with a GROUP BY stays in its subquery, so the alias inside it can't collide.
            if joined_node_select and not joined_node_select.group_bys:
                all_source_aliases.append(joined_node_select.from_source_alias)
                source_alias_set.add(joined_node_select.from_source_alias)

        # Some duplicate aliases, so safer to not reduce.
        if len(all_source_aliases) != len(source_alias_set):
            return node

        # See if any of the joined sources can be reduced.
        new_join_descs = []

        clauses_to_rewrite = RewritableSqlClauses(
            select_columns=list(node.select_columns),
            wheres=[node.where] if node.where else [],
            group_bys=list(node.group_bys),
            order_bys=list(node.order_bys),
        )

        # Can't re-write ambiguous expressions.
        if clauses_to_rewrite.contains_ambiguous_exprs:
            return node

        additional_where_clauses = []
        column_replacements_from_all_joins = []

        has_full_join = any(join.join_type is SqlJoinType.FULL_OUTER for join in node.join_descs)
        # Without a separate step for the filtered rows, DuckDB can join a range of dates last, with many more rows.
        can_move_filters = not any(
            (comparison := expr.as_comparison_expression) is not None
            and comparison.comparison is not SqlComparison.EQUALS
            for join in node.join_descs
            if join.join_type is SqlJoinType.INNER and join.on_condition is not None
            for expr in join.on_condition.lineage.other_exprs
        )
        for join_desc in node.join_descs:
            join_select_node = join_desc.right_source.as_select_node

            # Verifying that it's simple makes it easier to reason about the logic.
            if (
                not join_select_node
                or not self._is_simple_source(
                    join_select_node,
                    nullable=has_full_join or join_desc.join_type is SqlJoinType.LEFT_OUTER,
                    can_move_filter=can_move_filters,
                )
                or any(col.expr.is_verbose for col in join_select_node.select_columns)
            ):
                new_join_descs.append(join_desc)
                continue

            column_replacements = SqlRewritingSubQueryReducerVisitor._get_column_replacements(
                parent_node=join_select_node,
                parent_node_alias=join_desc.right_source_alias,
            )
            column_replacements_from_all_joins.append(column_replacements)

            new_join_descs.append(
                SqlJoinDescription(
                    right_source=join_select_node.from_source,
                    right_source_alias=join_select_node.from_source_alias,
                    on_condition=(
                        join_desc.on_condition.rewrite(column_replacements) if join_desc.on_condition else None
                    ),
                    join_type=join_desc.join_type,
                )
            )

            if join_select_node.where:
                # Other tables can have a column with the same name.
                additional_where_clauses.append(join_select_node.where.rewrite(should_render_table_alias=True))

            clauses_to_rewrite.rewrite(column_replacements)

        # While the above re-wrote each individual join when that join was reduced, the ON condition could reference
        # columns from other joins, so the column replacements have to be applied to all join ON conditions.
        for column_replacements in column_replacements_from_all_joins:
            new_join_descs = [
                SqlJoinDescription(
                    right_source=x.right_source,
                    right_source_alias=x.right_source_alias,
                    on_condition=(
                        x.on_condition.rewrite(column_replacements=column_replacements) if x.on_condition else None
                    ),
                    join_type=x.join_type,
                )
                for x in new_join_descs
            ]

        if from_source_select and self._is_simple_source(
            from_source_select, nullable=has_full_join, can_move_filter=can_move_filters
        ):
            column_replacements = SqlRewritingSubQueryReducerVisitor._get_column_replacements(
                parent_node=from_source_select,
                parent_node_alias=node.from_source_alias,
            )

            if from_source_select.where:
                additional_where_clauses.append(from_source_select.where.rewrite(should_render_table_alias=True))

            clauses_to_rewrite.rewrite(column_replacements=column_replacements)
            # This was already checked in _is_simple_source().
            assert len(from_source_select.join_descs) == 0
            from_source = from_source_select.from_source
            from_source_alias = from_source_select.from_source_alias

            new_join_descs = [
                SqlJoinDescription(
                    right_source=x.right_source,
                    right_source_alias=x.right_source_alias,
                    on_condition=(
                        x.on_condition.rewrite(column_replacements=column_replacements) if x.on_condition else None
                    ),
                    join_type=x.join_type,
                )
                for x in new_join_descs
            ]

        return SqlSelectStatementNode.create(
            description=node.description,
            select_columns=tuple(clauses_to_rewrite.select_columns),
            from_source=from_source,
            from_source_alias=from_source_alias,
            cte_sources=tuple(
                cte_source.with_new_select(cte_source.select_statement.accept(self)) for cte_source in node.cte_sources
            ),
            join_descs=tuple(new_join_descs),
            group_bys=tuple(clauses_to_rewrite.group_bys),
            order_bys=tuple(clauses_to_rewrite.order_bys),
            where=clauses_to_rewrite.combine_wheres(additional_where_clauses),
            limit=node.limit,
            distinct=node.distinct,
        )

    @override
    def visit_cte_node(self, node: SqlCteNode) -> SqlPlanNode:
        return SqlCteNode.create(
            select_statement=node.accept(self),
            cte_alias=node.cte_alias,
        )

    def visit_select_statement_node(self, node: SqlSelectStatementNode) -> SqlPlanNode:  # noqa: D102
        node_with_reduced_parents = self._reduce_parents(node)

        if len(node_with_reduced_parents.join_descs) > 0:
            return self._use_count(self._rewrite_node_with_join(node_with_reduced_parents))

        if not self._current_node_can_be_reduced(node_with_reduced_parents):
            return node_with_reduced_parents

        # Note that just because this node can't be reduced doesn't mean the parent node can't. In this example, the
        # outer query can't be reduced because there is a join, but sub-query d can be.
        #
        # SELECT a.bookings, b.listing__country
        # FROM (
        #   SELECT d.bookings, d.listing_id
        #   FROM (
        #     SELECT e.bookings, e.listing_id
        #     FROM fct_bookings
        #   ) d
        #   LIMIT 10
        # ) b
        # JOIN dim_listings c
        # ON a.listing_id = b.listing_id

        from_source_node = node_with_reduced_parents.from_source
        from_source_select_node = from_source_node.as_select_node
        assert (
            from_source_select_node is not None
        ), f"{from_source_select_node=} should be set as `_current_node_can_be_reduced()` returned True"

        # At this point, the query should look similar to
        #
        #     SELECT b.foo, b.baz
        #     FROM (
        #       SELECT 1 AS foo, a.baz FROM bar a
        #       LIMIT 10
        #     ) b
        #     GROUP BY b.foo
        #     ORDER by b.baz
        #     LIMIT 1

        column_replacements = SqlRewritingSubQueryReducerVisitor._get_column_replacements(
            parent_node=from_source_select_node,
            parent_node_alias=node.from_source_alias,
        )
        new_order_bys: List[SqlOrderByDescription] = []
        # Handle ORDER BY differently to avoid this hazard with expression rewriting:
        #
        # SELECT a.bookings AS bookings
        # FROM (
        #   SELECT SUM(b.bookings) AS bookings
        #   FROM fct_bookings b
        # ) a
        # ORDER BY a.bookings
        #
        # ->
        #
        # SELECT SUM(b.bookings) AS bookings
        # FROM fct_bookings b
        # ORDER BY SUM(b.bookings) -- Throws an error in some engines. Instead, use the column alias.

        # We don't reduce if both this node and the parent have an ORDER BY, so here pick the order by from either.
        order_bys_to_use = node_with_reduced_parents.order_bys or from_source_select_node.order_bys
        if order_bys_to_use:
            for order_by_item in order_bys_to_use:
                matching_select_column = self._get_matching_column_for_order_by(
                    order_by_expr=order_by_item.expr, select_columns=node_with_reduced_parents.select_columns
                )
                new_order_bys.append(
                    SqlOrderByDescription(
                        expr=SqlColumnAliasReferenceExpression.create(column_alias=matching_select_column.column_alias),
                        desc=order_by_item.desc,
                    )
                )

        # The limit should be the min of this SELECT limit and the parent SELECT limit.
        new_limit: Optional[int] = node_with_reduced_parents.limit
        if new_limit is None:
            new_limit = from_source_select_node.limit
        elif from_source_select_node.limit is not None:
            new_limit = min(new_limit, from_source_select_node.limit)

        new_group_bys: Tuple[SqlSelectColumn, ...] = ()
        if node.group_bys and from_source_select_node.group_bys:
            raise RuntimeError(
                "Attempting to reduce sub-queries when this and the parent have GROUP BYs. This should have been "
                "prevented by _current_node_can_be_reduced()"
            )
        elif node.group_bys:
            new_group_bys = SqlRewritingSubQueryReducerVisitor._rewrite_select_columns(
                old_select_columns=node.group_bys, column_replacements=column_replacements
            )
        elif from_source_select_node.group_bys:
            new_group_bys = from_source_select_node.group_bys

        reduced_node = SqlSelectStatementNode.create(
            description="\n".join([from_source_select_node.description, node_with_reduced_parents.description]),
            select_columns=SqlRewritingSubQueryReducerVisitor._rewrite_select_columns(
                old_select_columns=node.select_columns, column_replacements=column_replacements
            ),
            from_source=from_source_select_node.from_source,
            from_source_alias=from_source_select_node.from_source_alias,
            cte_sources=tuple(
                cte_source.with_new_select(cte_source.select_statement.accept(self)) for cte_source in node.cte_sources
            ),
            join_descs=from_source_select_node.join_descs,
            group_bys=new_group_bys,
            order_bys=tuple(new_order_bys),
            where=SqlRewritingSubQueryReducerVisitor._rewrite_where(
                column_replacements=column_replacements,
                node_where=node.where,
                parent_node_where=from_source_select_node.where,
            ),
            limit=new_limit,
            distinct=node.distinct or from_source_select_node.distinct,
        )
        return self._use_count(self._without_repeated_range(reduced_node))

    def _get_matching_column_for_order_by(
        self, order_by_expr: SqlExpressionNode, select_columns: Sequence[SqlSelectColumn]
    ) -> SqlSelectColumn:
        order_by_col_ref_expr = order_by_expr.as_column_reference_expression
        order_by_col_alias_ref_expr = order_by_expr.as_column_alias_reference_expression
        if order_by_col_ref_expr:
            matching_select_column = SqlRewritingSubQueryReducerVisitor._find_matching_select_column(
                col_ref=order_by_col_ref_expr.col_ref, select_columns=select_columns
            )
        elif order_by_col_alias_ref_expr:
            matching_select_column = (
                SqlRewritingSubQueryReducerVisitor._find_matching_select_column_from_alias_ref_expr(
                    col_alias_ref_expr=order_by_col_alias_ref_expr, select_columns=select_columns
                )
            )
        else:
            raise RuntimeError(
                f"Expected a column reference expression or a column alias reference expression in ORDER BY but got: {order_by_expr}."
                "This indicates internal misconfiguration."
            )

        if not matching_select_column:
            raise RuntimeError(
                "Did not find matching select column for order by. This indicates internal misconfiguration."
            )
        return matching_select_column

    def visit_table_node(self, node: SqlTableNode) -> SqlPlanNode:  # noqa: D102
        return node

    def visit_query_from_clause_node(self, node: SqlSelectTextNode) -> SqlPlanNode:  # noqa: D102
        return node


class SqlGroupByRewritingVisitor(SqlPlanNodeVisitor[SqlPlanNode]):
    """Re-writes the GROUP BY to use a SqlColumnAliasReferenceExpression."""

    @staticmethod
    def _find_matching_select(
        expr: SqlExpressionNode, select_columns: Sequence[SqlSelectColumn]
    ) -> Optional[SqlSelectColumn]:
        """Given an expression, find the SELECT column that has the same expression."""
        for select_column in select_columns:
            if select_column.expr.matches(expr):
                return select_column
        return None

    @override
    def visit_cte_node(self, node: SqlCteNode) -> SqlPlanNode:
        return node.with_new_select(node.select_statement.accept(self))

    def visit_select_statement_node(self, node: SqlSelectStatementNode) -> SqlPlanNode:  # noqa: D102
        new_group_bys = []
        for group_by in node.group_bys:
            matching_select_column = SqlGroupByRewritingVisitor._find_matching_select(
                group_by.expr, node.select_columns
            )
            if matching_select_column:
                new_group_bys.append(
                    SqlSelectColumn(
                        expr=SqlColumnAliasReferenceExpression.create(column_alias=matching_select_column.column_alias),
                        column_alias=matching_select_column.column_alias,
                    )
                )
            else:
                logger.debug(
                    LazyFormat(
                        lambda: f"Did not find matching select for {group_by} in:\n{ehat_indent(node.structure_text())}"
                    )
                )
                new_group_bys.append(group_by)

        return SqlSelectStatementNode.create(
            description=node.description,
            select_columns=node.select_columns,
            from_source=node.from_source.accept(self),
            from_source_alias=node.from_source_alias,
            cte_sources=tuple(
                cte_source.with_new_select(cte_source.select_statement.accept(self)) for cte_source in node.cte_sources
            ),
            join_descs=tuple(
                SqlJoinDescription(
                    right_source=x.right_source.accept(self),
                    right_source_alias=x.right_source_alias,
                    on_condition=x.on_condition,
                    join_type=x.join_type,
                )
                for x in node.join_descs
            ),
            group_bys=tuple(new_group_bys),
            order_bys=node.order_bys,
            where=node.where,
            limit=node.limit,
            distinct=node.distinct,
        )

    def visit_table_node(self, node: SqlTableNode) -> SqlPlanNode:  # noqa: D102
        return node

    def visit_query_from_clause_node(self, node: SqlSelectTextNode) -> SqlPlanNode:  # noqa: D102
        return node


class SqlRewritingSubQueryReducer(SqlPlanOptimizer):
    """Simplify queries by eliminating sub-queries when possible by rewriting expressions.

     Expressions in the SELECT, GROUP BY, and WHERE are can be rewritten.

    e.g. from

    SELECT b.col0 AS foo
    FROM (
      SELECT SUM(a.col0) AS bar
      FROM table0 a
    ) b
    GROUP BY b.col0

    to

    SELECT SUM(a.col0) AS foo
    FROM table0 a
    GROUP BY foo
    """

    def __init__(  # noqa: D107
        self,
        use_column_alias_in_group_bys: bool = False,
        has_ambiguous_alias_resolution: bool = False,
    ) -> None:
        self._use_column_alias_in_group_bys = use_column_alias_in_group_bys
        self._has_ambiguous_alias_resolution = has_ambiguous_alias_resolution

    def optimize(self, node: SqlPlanNode) -> SqlPlanNode:  # noqa: D102
        result = node.accept(
            SqlRewritingSubQueryReducerVisitor(
                has_ambiguous_alias_resolution=self._has_ambiguous_alias_resolution,
                use_column_alias_in_group_bys=self._use_column_alias_in_group_bys,
            )
        )
        if self._use_column_alias_in_group_bys:
            return result.accept(SqlGroupByRewritingVisitor())
        return result
