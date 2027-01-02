from __future__ import annotations

from fractions import Fraction
from typing import Collection

from ehat_semantics.errors.error_classes import UnsupportedEngineFeatureError
from ehat_semantics.sql.sql_bind_parameters import SqlBindParameterSet
from ehat_semantics.sql.sql_exprs import (
    SqlAddTimeExpression,
    SqlCastToTimestampExpression,
    SqlDateTruncExpression,
    SqlExtractExpression,
    SqlGenerateUuidExpression,
    SqlPercentileExpression,
    SqlPercentileFunctionType,
    SqlSubtractTimeIntervalExpression,
)
from ehat_semantics.toolkit.string_helpers import ehat_indent
from typing_extensions import override

from ehat.protocols.sql_client import SqlEngine
from ehat.sql.render.expr_renderer import (
    DefaultSqlExpressionRenderer,
    SqlExpressionRenderer,
    SqlExpressionRenderResult,
)
from ehat.sql.render.rendering_constants import SqlRenderingConstants
from ehat.sql.render.sql_plan_renderer import DefaultSqlPlanRenderer
from ehat.sql.sql_plan import SqlSelectColumn
from ehat_semantic_interfaces.enum_extension import assert_values_exhausted
from ehat_semantic_interfaces.type_enums.date_part import DatePart
from ehat_semantic_interfaces.type_enums.time_granularity import TimeGranularity


class BigQuerySqlExpressionRenderer(DefaultSqlExpressionRenderer):
    """Expression renderer for the BigQuery engine."""

    sql_engine = SqlEngine.BIGQUERY

    @override
    def quote_name(self, name: str) -> str:
        return f"`{name}`"

    @property
    @override
    def double_data_type(self) -> str:
        """Custom double data type for BigQuery engine."""
        return "FLOAT64"

    @property
    @override
    def timestamp_data_type(self) -> str:
        """Custom timestamp type override for use in BigQuery.

        We use DATETIME for BigQuery because it is time zone agnostic, which more closely matches the
        runtime behavior of the TIMESTAMP types as used in other engines. This, however, is a choice we
        may need to re-examine in the future.
        """
        return "DATETIME"

    @property
    @override
    def supported_percentile_function_types(self) -> Collection[SqlPercentileFunctionType]:
        return {SqlPercentileFunctionType.APPROXIMATE_CONTINUOUS}

    @override
    def render_group_by_expr(self, group_by_column: SqlSelectColumn) -> SqlExpressionRenderResult:
        """Custom rendering of group by column expressions.

        BigQuery requires group bys to be referenced by alias, rather than duplicating the expression from the SELECT

        e.g.,
          SELECT COALESCE(x, y) AS x_or_y, SUM(1)
          FROM source_table
          GROUP BY x_or_y

        By default we would render GROUP BY COALESCE(x, y) on that last line, and BigQuery will throw an exception
        """
        return SqlExpressionRenderResult(
            sql=self.render_column_name(group_by_column.column_alias),
            bind_parameter_set=group_by_column.expr.bind_parameter_set,
        )

    @override
    def visit_percentile_expr(self, node: SqlPercentileExpression) -> SqlExpressionRenderResult:
        """Render a percentile expression for BigQuery.

        Use the fraction class to determine numerator and denominator for offset and quantile.
        For example - 0.5 or median would be 1/2 - generate two quantiles and pick the 1-indexed value
        from the result list [min, median, max].
        """
        if node.percentile_args.function_type is SqlPercentileFunctionType.APPROXIMATE_CONTINUOUS:
            arg_rendered = self.render_sql_expr(node.order_by_arg)
            params = arg_rendered.bind_parameter_set
            percentile = node.percentile_args.percentile

            fraction = Fraction(percentile).limit_denominator()

            return SqlExpressionRenderResult(
                sql=f"APPROX_QUANTILES({arg_rendered.sql}, {fraction.denominator})[OFFSET({fraction.numerator})]",
                bind_parameter_set=params,
            )
        elif (
            node.percentile_args.function_type is SqlPercentileFunctionType.APPROXIMATE_DISCRETE
            or node.percentile_args.function_type is SqlPercentileFunctionType.CONTINUOUS
            or node.percentile_args.function_type is SqlPercentileFunctionType.DISCRETE
        ):
            raise UnsupportedEngineFeatureError(
                "BigQuery can only aggregate approximate continuous percentiles. Exact percentiles need the window "
                + "function. For an approximate percentile, disable use_discrete_percentile."
            )
        else:
            assert_values_exhausted(node.percentile_args.function_type)

    @override
    def visit_cast_to_timestamp_expr(self, node: SqlCastToTimestampExpression) -> SqlExpressionRenderResult:
        """Casts the time value expression to DATETIME.

        BigQuery's TIMESTAMP type requires timezone inputs to convert to and from different formats, whereas its
        DATETIME data type does not. This is different from Databricks, which simply returns and renders inUTC by
        default, or Snowflake which does something user-configurable but defaults to TIMESTAMP_NTZ, or PostgreSQL,
        which adheres to the SQL standard of TIMESTAMP_NTZ.
        """
        arg_rendered = self.render_sql_expr(node.arg)
        return SqlExpressionRenderResult(
            sql=f"CAST({arg_rendered.sql} AS {self.timestamp_data_type})",
            bind_parameter_set=arg_rendered.bind_parameter_set,
        )

    @override
    def visit_date_trunc_expr(self, node: SqlDateTruncExpression) -> SqlExpressionRenderResult:
        """Render the DATE_TRUNC analog (TIMESTAMP_TRUNC) for BigQuery.

        In BigQuery, both DATETIME_TRUNC and TIMESTAMP_TRUNC are overloaded to accept DATETIME and TIMESTAMP types
        and return the same type. Both default to UTC for TIMESTAMP inputs if the argument is a TIMESTAMP and no
        timezone is provided.

        However, TIMESTAMP_TRUNC is used as it allows for partition pruning when used with partition columns.
        """
        self._validate_granularity_for_engine(node.time_granularity)

        arg_rendered = self.render_sql_expr(node.arg)

        prefix = ""
        if node.time_granularity == TimeGranularity.WEEK:
            prefix = "iso"

        return SqlExpressionRenderResult(
            sql=f"TIMESTAMP_TRUNC({arg_rendered.sql}, {prefix}{node.time_granularity.value})",
            bind_parameter_set=arg_rendered.bind_parameter_set,
        )

    @override
    def render_date_part(self, date_part: DatePart) -> str:
        if date_part == DatePart.DOY:
            return "dayofyear"
        if date_part == DatePart.DOW:
            return "dayofweek"

        return super().render_date_part(date_part)

    @override
    def visit_extract_expr(self, node: SqlExtractExpression) -> SqlExpressionRenderResult:
        """Renders extract expressions with required output conversions for BigQuery.

        BigQuery does not have native support for the ISO standard day of week output of 1 (Monday) - 7 (Sunday).
        Instead, BigQuery returns 1 (Sunday) - 7 (Monday). Therefore, we need custom rendering logic to normalize
        the return values to the ISO standard.
        """
        extract_rendering_result = super().visit_extract_expr(node)

        if node.date_part is not DatePart.DOW:
            return extract_rendering_result

        extract_stmt = extract_rendering_result.sql
        case_expr = f"IF({extract_stmt} = 1, 7, {extract_stmt} - 1)"

        return SqlExpressionRenderResult(
            sql=case_expr,
            bind_parameter_set=extract_rendering_result.bind_parameter_set,
        )

    @override
    def visit_subtract_time_interval_expr(self, node: SqlSubtractTimeIntervalExpression) -> SqlExpressionRenderResult:
        """Render time delta for BigQuery, which requires ISO prefixing for the WEEK granularity value."""
        column = node.arg.accept(self)

        return SqlExpressionRenderResult(
            sql=f"DATE_SUB(CAST({column.sql} AS {self.timestamp_data_type}), INTERVAL {node.count} {node.granularity.value})",
            bind_parameter_set=column.bind_parameter_set,
        )

    @override
    def visit_add_time_expr(self, node: SqlAddTimeExpression) -> SqlExpressionRenderResult:
        """Render time delta for BigQuery, which requires ISO prefixing for the WEEK granularity value."""
        column = node.arg.accept(self)
        count = node.count_expr.accept(self)

        return SqlExpressionRenderResult(
            sql=f"DATE_ADD(CAST({column.sql} AS {self.timestamp_data_type}), INTERVAL {count.sql} {node.granularity.value})",
            bind_parameter_set=column.bind_parameter_set.merge(count.bind_parameter_set),
        )

    @override
    def visit_generate_uuid_expr(self, node: SqlGenerateUuidExpression) -> SqlExpressionRenderResult:
        return SqlExpressionRenderResult(
            sql="GENERATE_UUID()",
            bind_parameter_set=SqlBindParameterSet(),
        )


class BigQuerySqlPlanRenderer(DefaultSqlPlanRenderer):
    """Plan renderer for the BigQuery engine."""

    EXPR_RENDERER = BigQuerySqlExpressionRenderer()

    # GROUP BY uses the names of the output columns, and the joined tables can have columns with the same names.
    REQUIRES_COLUMN_ALIAS_WITH_JOINS = True

    @property
    @override
    def expr_renderer(self) -> SqlExpressionRenderer:
        return self.EXPR_RENDERER

    @override
    def _render_has_match(self, from_section: str, condition: str) -> str:
        """Count the matches, because BigQuery only runs a correlated `EXISTS` if it can join on an equal column.

        e.g. it refuses `EXISTS (SELECT 1 FROM shops WHERE shop = 'north' OR day = '2020-02-10')`, where `day` is a column of
        the outer query. It also refuses `(SELECT COUNT(*) FROM shops WHERE ...) > 0`, which it changes to an `EXISTS`.
        """
        # The condition has its own lines, so that a comment at its end doesn't hide the parenthesis.
        condition = ehat_indent(condition, indent_prefix=SqlRenderingConstants.INDENT)
        inner = ehat_indent(
            f"SELECT COUNTIF(\n{condition}\n)\n{from_section}", indent_prefix=SqlRenderingConstants.INDENT
        )
        return f"(\n{inner}\n) > 0"
