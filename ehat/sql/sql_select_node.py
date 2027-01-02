from __future__ import annotations

import dataclasses
import typing
from collections.abc import Set
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple

from ehat_semantics.dag.ehat_dag import DisplayedProperty
from ehat_semantics.dag.id_prefix import IdPrefix, StaticIdPrefix
from ehat_semantics.sql.sql_exprs import SqlColumnAliasReferenceExpression, SqlExpressionNode
from ehat_semantics.sql.sql_join_type import SqlJoinType
from ehat_semantics.toolkit.visitor import VisitorOutputT
from typing_extensions import override

from ehat.sql.sql_plan import SqlPlanNode, SqlPlanNodeVisitor, SqlSelectColumn
from ehat.sql.sql_table_node import SqlTableNode

if typing.TYPE_CHECKING:
    from ehat.sql.sql_cte_node import SqlCteAliasMapping, SqlCteNode


@dataclass(frozen=True)
class SqlJoinDescription:
    """Describes how sources should be joined together."""

    # The source that goes on the right side of the JOIN keyword.
    right_source: SqlPlanNode
    right_source_alias: str
    join_type: SqlJoinType
    on_condition: Optional[SqlExpressionNode] = None
    # If set, the join uses `USING` with these columns instead of `on_condition`.
    using_column_names: Tuple[str, ...] = ()

    def with_right_source(self, new_right_source: SqlPlanNode) -> SqlJoinDescription:
        """Return a copy of this but with the right source replaced."""
        return dataclasses.replace(self, right_source=new_right_source)


@dataclass(frozen=True)
class SqlOrderByDescription:  # noqa: D101
    expr: SqlExpressionNode
    desc: bool


@dataclass(frozen=True, eq=False)
class SqlSelectStatementNode(SqlPlanNode):
    """Represents an SQL Select statement.

    Attributes:
        select_columns: The columns to select.
        from_source: The source of the data for the select statement.
        from_source_alias: Alias for the from source.
        join_descs: Descriptions of the joins to perform.
        group_bys: The columns to group by.
        order_bys: The columns to order by.
        where: The where clause expression.
        limit: The limit of the number of rows to return.
        distinct: Whether the select statement should return distinct rows.
    """

    _description: str
    select_columns: Tuple[SqlSelectColumn, ...]
    from_source: SqlPlanNode
    from_source_alias: str
    cte_sources: Tuple[SqlCteNode, ...]
    join_descs: Tuple[SqlJoinDescription, ...]
    group_bys: Tuple[SqlSelectColumn, ...]
    order_bys: Tuple[SqlOrderByDescription, ...]
    where: Optional[SqlExpressionNode]
    limit: Optional[int]
    distinct: bool

    @staticmethod
    def create(  # noqa: D102
        description: str,
        select_columns: Iterable[SqlSelectColumn],
        from_source: SqlPlanNode,
        from_source_alias: str,
        cte_sources: Tuple[SqlCteNode, ...] = (),
        join_descs: Tuple[SqlJoinDescription, ...] = (),
        group_bys: Tuple[SqlSelectColumn, ...] = (),
        order_bys: Tuple[SqlOrderByDescription, ...] = (),
        where: Optional[SqlExpressionNode] = None,
        limit: Optional[int] = None,
        distinct: bool = False,
    ) -> SqlSelectStatementNode:
        parent_nodes = (from_source,) + tuple(x.right_source for x in join_descs) + cte_sources
        return SqlSelectStatementNode(
            parent_nodes=parent_nodes,
            _description=description,
            select_columns=tuple(select_columns),
            from_source=from_source,
            from_source_alias=from_source_alias,
            cte_sources=cte_sources,
            join_descs=join_descs,
            group_bys=group_bys,
            order_bys=order_bys,
            where=where,
            limit=limit,
            distinct=distinct,
        )

    @classmethod
    def id_prefix(cls) -> IdPrefix:  # noqa: D102
        return StaticIdPrefix.SQL_PLAN_SELECT_STATEMENT_ID_PREFIX

    @property
    def displayed_properties(self) -> Sequence[DisplayedProperty]:  # noqa: D102
        return (
            tuple(super().displayed_properties)
            + tuple(DisplayedProperty(f"col{i}", column) for i, column in enumerate(self.select_columns))
            + (DisplayedProperty("from_source", self.from_source),)
            + tuple(DisplayedProperty(f"join_{i}", join_desc) for i, join_desc in enumerate(self.join_descs))
            + tuple(DisplayedProperty(f"group_by{i}", group_by) for i, group_by in enumerate(self.group_bys))
            + (DisplayedProperty("where", self.where),)
            + tuple(DisplayedProperty(f"order_by{i}", order_by) for i, order_by in enumerate(self.order_bys))
            + (DisplayedProperty("distinct", self.distinct),)
        )

    def accept(self, visitor: SqlPlanNodeVisitor[VisitorOutputT]) -> VisitorOutputT:  # noqa: D102
        return visitor.visit_select_statement_node(self)

    @property
    def as_select_node(self) -> Optional[SqlSelectStatementNode]:  # noqa: D102
        return self

    @property
    @override
    def as_sql_table_node(self) -> Optional[SqlTableNode]:
        return None

    @property
    @override
    def description(self) -> str:
        return self._description

    @override
    def nearest_select_columns(self, cte_source_mapping: SqlCteAliasMapping) -> Optional[Sequence[SqlSelectColumn]]:
        return self.select_columns

    @override
    def copy(self) -> SqlSelectStatementNode:
        return SqlSelectStatementNode.create(
            description=self._description,
            select_columns=self.select_columns,
            from_source=self.from_source.copy(),
            from_source_alias=self.from_source_alias,
            cte_sources=tuple(node.copy() for node in self.cte_sources),
            join_descs=tuple(
                join_desc.with_right_source(join_desc.right_source.copy()) for join_desc in self.join_descs
            ),
            group_bys=self.group_bys,
            order_bys=self.order_bys,
            where=self.where,
            limit=self.limit,
            distinct=self.distinct,
        )

    def missing_aggregate_aliases(self, projected_aliases: Set[str]) -> Tuple[str, ...]:
        """Return projections needed to keep an ungrouped aggregate's single row, even on empty input."""
        if self.group_bys:
            return ()

        aggregate_aliases = tuple(
            column.column_alias for column in self.select_columns if column.expr.lineage.contains_aggregate_exprs
        )
        if aggregate_aliases:
            return aggregate_aliases[:1] if projected_aliases.isdisjoint(aggregate_aliases) else ()

        # A bare input column rules out an ungrouped aggregate. Otherwise SQL strings may
        # hide one, e.g. SELECT 1 AS one, SUM(x) AS total. Keep each possible aggregate.
        if any(column.expr.as_column_reference_expression for column in self.select_columns):
            return ()
        return tuple(
            column.column_alias
            for column in self.select_columns
            if column.column_alias not in projected_aliases
            and any(not expr.is_row_level for expr in column.expr.lineage.string_exprs)
        )

    def with_select_columns(self, select_columns: Iterable[SqlSelectColumn]) -> SqlSelectStatementNode:
        """Return a copy with the select columns replaced."""
        return SqlSelectStatementNode.create(
            description=self.description,
            select_columns=tuple(select_columns),
            from_source=self.from_source,
            from_source_alias=self.from_source_alias,
            cte_sources=self.cte_sources,
            join_descs=self.join_descs,
            group_bys=self.group_bys,
            order_bys=self.order_bys,
            where=self.where,
            limit=self.limit,
            distinct=self.distinct,
        )

    def project_output_columns(
        self, description: str, select_columns: Sequence[SqlSelectColumn], source_alias: str
    ) -> SqlSelectStatementNode:
        """Rename or reorder output columns without hiding an explicit sort inside a subquery."""
        if not self.order_bys:
            return SqlSelectStatementNode.create(
                description=description, select_columns=select_columns, from_source=self, from_source_alias=source_alias
            )

        # An engine can discard ORDER BY inside FROM. Keep the final projection in the
        # ordered SELECT, where both the ordering and any LIMIT apply to the result.
        expressions = {column.column_alias: column.expr for column in self.select_columns}
        projected = []
        renamed = {}
        shadowing_aliases = set()
        for column in select_columns:
            reference = column.expr.as_column_reference_expression
            if reference is None or reference.col_ref.table_alias != source_alias:
                raise ValueError(f"Expected an output column reference to {source_alias!r}, got {column.expr!r}")
            expr = expressions[reference.col_ref.column_name]
            projected.append(SqlSelectColumn(expr=expr, column_alias=column.column_alias))

            source = expr.as_column_reference_expression
            if source and source.col_ref.column_name.casefold() != column.column_alias.casefold():
                renamed[source.col_ref] = column.column_alias
                shadowing_aliases.add(column.column_alias.casefold())

        # After table qualifiers are removed, ORDER BY bookings sorts the day in
        # SELECT day AS bookings, bookings AS total. Bind that sort key to total.
        order_bys = []
        for order in self.order_bys:
            key = order.expr.as_column_reference_expression
            if key and key.col_ref in renamed and key.col_ref.column_name.casefold() in shadowing_aliases:
                order = SqlOrderByDescription(
                    expr=SqlColumnAliasReferenceExpression.create(renamed[key.col_ref]), desc=order.desc
                )
            order_bys.append(order)

        return dataclasses.replace(
            self,
            _description=f"{self.description}\n{description}",
            select_columns=tuple(projected),
            order_bys=tuple(order_bys),
        )

    def with_where_clause(self, where: Optional[SqlExpressionNode]) -> SqlSelectStatementNode:
        """Return a copy with the `WHERE` clause replaced."""
        return SqlSelectStatementNode.create(
            description=self.description,
            select_columns=self.select_columns,
            from_source=self.from_source,
            from_source_alias=self.from_source_alias,
            cte_sources=self.cte_sources,
            join_descs=self.join_descs,
            group_bys=self.group_bys,
            order_bys=self.order_bys,
            where=where,
            limit=self.limit,
            distinct=self.distinct,
        )
