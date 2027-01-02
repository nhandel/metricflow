from __future__ import annotations

from collections.abc import Set
from typing import Collection

from ehat_semantics.errors.error_classes import UnsupportedEngineFeatureError
from ehat_semantics.sql.reserved_words import RESERVED_WORDS_AND_USER
from ehat_semantics.sql.sql_bind_parameters import SqlBindParameterSet
from ehat_semantics.sql.sql_exprs import (
    SqlAddTimeExpression,
    SqlAggregateFunctionExpression,
    SqlExtractExpression,
    SqlFunction,
    SqlGenerateUuidExpression,
    SqlPercentileExpression,
    SqlPercentileFunctionType,
    SqlSubtractTimeIntervalExpression,
    SqlWindowFunction,
)
from typing_extensions import override

from ehat.protocols.sql_client import SqlEngine
from ehat.sql.render.expr_renderer import (
    DefaultSqlExpressionRenderer,
    SqlExpressionRenderer,
    SqlExpressionRenderResult,
)
from ehat.sql.render.sql_plan_renderer import DefaultSqlPlanRenderer
from ehat_semantic_interfaces.enum_extension import assert_values_exhausted
from ehat_semantic_interfaces.type_enums import TimeGranularity
from ehat_semantic_interfaces.type_enums.date_part import DatePart


class RedshiftSqlExpressionRenderer(DefaultSqlExpressionRenderer):
    """Expression renderer for the Redshift engine."""

    sql_engine = SqlEngine.REDSHIFT

    @property
    @override
    def reserved_words(self) -> Set[str]:
        return RESERVED_WORDS_AND_USER

    @override
    def quote_name(self, name: str) -> str:
        # Redshift reads names without quotes as lowercase.
        return super().quote_name(name.lower())

    @property
    @override
    def double_data_type(self) -> str:
        """Custom double data type for the Redshift engine."""
        return "DOUBLE PRECISION"

    @property
    @override
    def supported_percentile_function_types(self) -> Collection[SqlPercentileFunctionType]:
        return {SqlPercentileFunctionType.CONTINUOUS, SqlPercentileFunctionType.APPROXIMATE_DISCRETE}

    @property
    @override
    def can_filter_dates_without_truncation(self) -> bool:
        """DATE_TRUNC returns a TIMESTAMP for a TIMESTAMPTZ column, and it's not documented in which time zone."""
        return False

    @override
    def visit_percentile_expr(self, node: SqlPercentileExpression) -> SqlExpressionRenderResult:
        """Render a percentile expression for Redshift."""
        arg_rendered = self.render_sql_expr(node.order_by_arg)
        params = arg_rendered.bind_parameter_set
        percentile = node.percentile_args.percentile

        if node.percentile_args.function_type is SqlPercentileFunctionType.CONTINUOUS:
            function_str = "PERCENTILE_CONT"
            # This returns a DECIMAL for a DECIMAL or a whole number. Its scale isn't documented, and with 38 digits, the
            # documentation warns of inaccurate results.
            arg_rendered = self._render_as_double(node.order_by_arg)
        elif node.percentile_args.function_type is SqlPercentileFunctionType.DISCRETE:
            raise UnsupportedEngineFeatureError(
                "Discrete percentile aggregate not supported for Redshift. Use "
                + "continuous or approximate discrete percentile in all percentile simple-metrics."
            )
        elif node.percentile_args.function_type is SqlPercentileFunctionType.APPROXIMATE_CONTINUOUS:
            raise UnsupportedEngineFeatureError(
                "Approximate continuous percentile aggregate not supported for Redshift. Use "
                + "continuous or approximate discrete percentile in all percentile simple-metrics."
            )
        elif node.percentile_args.function_type is SqlPercentileFunctionType.APPROXIMATE_DISCRETE:
            function_str = "APPROXIMATE PERCENTILE_DISC"
        else:
            assert_values_exhausted(node.percentile_args.function_type)

        return SqlExpressionRenderResult(
            sql=f"{function_str}({percentile}) WITHIN GROUP (ORDER BY {arg_rendered.sql})",
            bind_parameter_set=params,
        )

    @override
    def render_date_part(self, date_part: DatePart) -> str:
        return date_part.value

    @override
    def visit_extract_expr(self, node: SqlExtractExpression) -> SqlExpressionRenderResult:
        """Renders extract expressions with required output conversions for Redshift.

        Redshift does not have native support for the ISO standard day of week output of 1 (Monday) - 7 (Sunday).
        Instead, Redshift returns 0 (Sunday) - 6 (Monday). Therefore, we need custom rendering logic to normalize
        the return values to the ISO standard.
        """
        extract_rendering_result = super().visit_extract_expr(node)

        if node.date_part is not DatePart.DOW:
            return extract_rendering_result

        extract_stmt = extract_rendering_result.sql
        case_expr = f"CASE WHEN {extract_stmt} = 0 THEN {extract_stmt} + 7 ELSE {extract_stmt} END"

        return SqlExpressionRenderResult(
            sql=case_expr,
            bind_parameter_set=extract_rendering_result.bind_parameter_set,
        )

    @override
    def visit_function_expr(self, node: SqlAggregateFunctionExpression) -> SqlExpressionRenderResult:
        rendered = super().visit_function_expr(node)
        if node.sql_function is not SqlFunction.AVERAGE:
            return rendered
        (argument,) = node.sql_function_args
        return SqlExpressionRenderResult(
            sql=self._render_average(self.render_sql_expr(argument).sql), bind_parameter_set=rendered.bind_parameter_set
        )

    @override
    def _render_window_call(self, function: SqlWindowFunction, args: tuple[str, ...]) -> tuple[str, bool]:
        call, use_frame_clause = super()._render_window_call(function, args)
        return self._render_average(*args) if function is SqlWindowFunction.AVERAGE else call, use_frame_clause

    def _render_average(self, argument: str) -> str:
        """Average floating-point numbers, as ratios do, since Redshift gives the average the scale of the numbers.

        The average of the whole numbers 1 and 2 is 1, and the one of 0.01 and 0.02 as `DECIMAL(10, 2)` has 2 decimals.
        """
        return f"AVG(CAST({argument} AS {self.double_data_type}))"

    @override
    def visit_generate_uuid_expr(self, node: SqlGenerateUuidExpression) -> SqlExpressionRenderResult:
        """Number the rows to give each one an ID, since Redshift has no function for a UUID.

        `RANDOM()` is not an option. Redshift can keep a copy of a table on each node, and runs `RANDOM()` for each copy.
        A row that joins rows on two nodes then has two IDs, and a conversion is counted twice.
        """
        return SqlExpressionRenderResult(sql="ROW_NUMBER() OVER ()", bind_parameter_set=SqlBindParameterSet())

    @override
    def _render_add_time_count(self, node: SqlAddTimeExpression) -> tuple[TimeGranularity, SqlExpressionRenderResult]:
        """Add 12 months instead of a year, e.g. `DATEADD(month, (1 * 12), ds)`.

        With a year, Redshift returns March 1 for February 29. With months, it's February 28, as in other engines.
        """
        granularity, count = super()._render_add_time_count(node)
        if granularity is not TimeGranularity.YEAR:
            return granularity, count
        return TimeGranularity.MONTH, SqlExpressionRenderResult(
            sql=f"({count.sql} * 12)", bind_parameter_set=count.bind_parameter_set
        )

    @override
    def visit_subtract_time_interval_expr(self, node: SqlSubtractTimeIntervalExpression) -> SqlExpressionRenderResult:
        """Subtract 12 months instead of a year. See `_render_add_time_count`."""
        if node.granularity is TimeGranularity.YEAR:
            node = SqlSubtractTimeIntervalExpression.create(
                arg=node.arg, count=node.count * 12, granularity=TimeGranularity.MONTH
            )
        return super().visit_subtract_time_interval_expr(node)


class RedshiftSqlPlanRenderer(DefaultSqlPlanRenderer):
    """Plan renderer for the Redshift engine."""

    EXPR_RENDERER = RedshiftSqlExpressionRenderer()

    @property
    @override
    def expr_renderer(self) -> SqlExpressionRenderer:
        return self.EXPR_RENDERER
