"""Checks the SQL of a top-level dimension, which can only use the values of its inputs."""

from __future__ import annotations

import logging
from typing import FrozenSet, Mapping, Optional, Sequence

import sqlglot
from sqlglot import exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.errors import SqlglotError
from sqlglot.tokens import Token, TokenType

logger = logging.getLogger(__name__)

# The expression only has to be valid in one of these, as a manifest doesn't say which warehouse it's for. `None` is the general
# one of SQLGlot.
_DIALECTS = (None, "bigquery", "clickhouse", "databricks", "duckdb", "postgres", "redshift", "snowflake")
# The ones with a list of reserved words in SQLGlot.
_DIALECTS_WITH_RESERVED_WORDS = ("bigquery", "duckdb", "redshift")
# SQLGlot reads these as columns. They're functions of PostgreSQL and Redshift, and the numbers of ClickHouse.
_UNKNOWN_TO_PARSER = frozenset(
    ("current_role", "system_user", "current_namespace", "current_aws_account", "inf", "infinity", "nan")
)
# These return many rows too, but SQLGlot doesn't know them, or not in the form `status.unnest()`.
_FUNCTIONS_WITH_MANY_ROWS = frozenset(("generate_subscripts", "regexp_split_to_table", "unlist", "unnest"))
# These find a column by a text, e.g. `COLUMNS('status')` in DuckDB and `IDENTIFIER('status')` in Snowflake.
_FUNCTIONS_WITH_COLUMN_NAMES = frozenset(("columns", "identifier"))
# The words for a unit of a date, e.g. `DAY`, `DD` and `DAYS`. SQLGlot doesn't have the ones in quotes here. The weekdays are for
# BigQuery, e.g. `DATE_TRUNC(signup, WEEK(MONDAY))`.
_DATE_PARTS = frozenset(
    (
        *Dialect.DATE_PART_MAPPING,
        *Dialect.DATE_PART_MAPPING.values(),
        *("DATE", "ISODOW", "ISOWEEK", "ISOYEAR", "JULIAN", "NANOSECONDS", "TIME", "TIMEZONE"),
        *("YEARDAY", "YEAROFWEEK", "YEAROFWEEKISO"),
        *("MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY"),
    )
)

_INVALID_SQL = "It isn't valid SQL for one value."
_HAS_SUBQUERY = (
    "It can't have a subquery. To use the rows of another table, add a measure to its semantic model, and a dimension with that "
    "`measure` and this `entity`. Then list the dimension in `dimensions`."
)
_HAS_MANY_ROWS = "It can't have a function that returns many rows, as there is one value for each entity."


def find_expr_problem(expr: str, input_names: Sequence[str]) -> Optional[str]:
    """Return why the SQL can't be used with these inputs, or None if it can.

    e.g. with the inputs `is_gift` and `status`, `LEFT(priority, 1)` has a problem, as `priority` isn't one of them. This doesn't
    know all functions and types of the warehouses. If warehouses can read it in different ways, each of them has to be fine.
    """
    if "{{" in expr or "{%" in expr:
        return "It can't have a template. List the name in `dimensions` or `metrics`, and write only the name, e.g. `status`."
    if "\\'" in expr:
        return "It can't have `\\'`, as warehouses read that in different ways. Write `''` for a quote in a text."
    try:
        tokens = sqlglot.tokenize(expr)
    except SqlglotError:
        return _INVALID_SQL
    if any(token.comments for token in tokens):
        return "It can't have a comment. Use the `description` of the dimension instead."
    # `EXISTS(order__tags WHERE ...)` is only for filters. It isn't SQL, so it can't be parsed.
    if any(token.token_type is TokenType.EXISTS for token in tokens):
        return _HAS_SUBQUERY
    dialect_to_parsed_expr = _parse_in_each_dialect(expr)
    if len(dialect_to_parsed_expr) == 0:
        return _INVALID_SQL
    parsed_exprs = tuple(dialect_to_parsed_expr.values())
    # The names come last, as e.g. `status` in `(SELECT status FROM orders)` isn't the problem.
    problems = (
        *(_find_problem_with_rows(parsed_expr) for parsed_expr in parsed_exprs),
        _find_problem_with_functions(dialect_to_parsed_expr, tokens),
        _find_problem_with_names(parsed_exprs, tokens, input_names),
    )
    return next((problem for problem in problems if problem is not None), None)


def find_unused_names(expr: str, input_names: Sequence[str]) -> Sequence[str]:
    """Return the inputs that aren't in valid SQL. e.g. a text such as 'status' isn't the input."""
    used_names = {
        column.name
        for parsed_expr in _parse_in_each_dialect(expr).values()
        for column in parsed_expr.find_all(exp.Column)
    }
    return tuple(input_name for input_name in input_names if input_name not in used_names)


def is_name_of_column(name: str) -> bool:
    """Return whether the name can be used as a column without quotes.

    If a warehouse reads something else, the value would be wrong without an error. e.g. `true` is a value, and `user` is a
    function in PostgreSQL. `group` needs quotes in all warehouses. `type` is fine, as only Redshift reserves it, and that gives
    an error there.
    """
    if name in _UNKNOWN_TO_PARSER:
        return False
    parsed_names = _parse_in_each_dialect(name).values()
    if len(parsed_names) == 0 or any(parsed_name.key != "column" for parsed_name in parsed_names):
        return False
    # If a word is reserved, SQLGlot writes a column with that name in quotes.
    return any(exp.column(name).sql(dialect=dialect) == name for dialect in _DIALECTS_WITH_RESERVED_WORDS)


def _parse(expr: str, dialect: Optional[str]) -> Optional[exp.Expression]:
    """Return the expression, or None if it isn't exactly one, e.g. `is_gift, status` or `status; SELECT 1`."""
    try:
        # It's used like this in a query, so the end of the expression has to be the end of the `ELSE` here.
        statements = sqlglot.parse(f"SELECT CASE WHEN 1 = 0 THEN NULL ELSE {expr} END", dialect=dialect)
    except SqlglotError:
        return None
    if len(statements) != 1 or statements[0] is None:
        return None
    # An `expr` can also end the `CASE` by itself, and go on with a second value or a `FROM`.
    values = statements[0].expressions
    has_other_parts = any(part for name, part in statements[0].args.items() if name != "expressions")
    return values[0].args.get("default") if len(values) == 1 and not has_other_parts else None


def _parse_in_each_dialect(expr: str) -> Mapping[Optional[str], exp.Expression]:
    """Return the expression for each of the dialects that can read it."""
    dialect_to_parsed_expr = {dialect: _parse(expr, dialect) for dialect in _DIALECTS}
    return {dialect: parsed_expr for dialect, parsed_expr in dialect_to_parsed_expr.items() if parsed_expr is not None}


def _find_problem_with_rows(parsed_expr: exp.Expression) -> Optional[str]:
    """It has to be one value, which is calculated from the values of one entity."""
    if parsed_expr.find(exp.Select, exp.Subquery) is not None:
        return _HAS_SUBQUERY
    if parsed_expr.find(exp.Window) is not None:
        return "It can't have a window function, as it's calculated from the values of one entity."
    # The ones after `AggFunc` are only used in aggregations, which can have a function that SQLGlot doesn't know.
    if (
        parsed_expr.find(
            exp.AggFunc,
            exp.Star,
            exp.Distinct,
            exp.Filter,
            exp.IgnoreNulls,
            exp.Limit,
            exp.Order,
            exp.RespectNulls,
        )
        is not None
    ):
        return (
            "It can't have an aggregation, as it's calculated from the values of one entity. List a metric in `metrics`. Or "
            "add a measure to the semantic model with the rows, and a dimension with that `measure` and this `entity`."
        )
    return None


def _find_problem_with_functions(
    dialect_to_parsed_expr: Mapping[Optional[str], exp.Expression], tokens: Sequence[Token]
) -> Optional[str]:
    """A function can't return many rows, or find a column that the check of the names doesn't see."""
    # A word before a `(` is a function, e.g. `unnest` in `unnest([status])` and `[status].unnest()`.
    words_before_parenthesis = {
        token.text.lower()
        for token, next_token in zip(tokens, tokens[1:])
        if next_token.token_type is TokenType.L_PAREN
    }
    if not _FUNCTIONS_WITH_MANY_ROWS.isdisjoint(words_before_parenthesis) or any(
        # e.g. `explode`. In Snowflake, `flatten` is one too, but it only works in a `FROM` there. It returns one value in others.
        dialect != "snowflake" and parsed_expr.find(exp.UDTF) is not None
        for dialect, parsed_expr in dialect_to_parsed_expr.items()
    ):
        return _HAS_MANY_ROWS
    if not _FUNCTIONS_WITH_COLUMN_NAMES.isdisjoint(words_before_parenthesis):
        return "It can't have `COLUMNS` or `IDENTIFIER`, as they can find any column by a text. Write the name of the input."
    return None


def _find_problem_with_names(
    parsed_exprs: Sequence[exp.Expression], tokens: Sequence[Token], input_names: Sequence[str]
) -> Optional[str]:
    """Every name that isn't the one of a function, a type or a unit has to be an input.

    e.g. `DATE_TRUNC(status, MONTH)` is for BigQuery. For PostgreSQL, `MONTH` is a column there, but that only gives an error. So
    the units are from the warehouse that knows most of them. Other names have to be fine for each of them.
    """
    words = frozenset(token.text.upper() for token in tokens if token.token_type is not TokenType.STRING)
    units = max((_find_units(parsed_expr, words, input_names) for parsed_expr in parsed_exprs), key=len)
    problems = (_find_problem_with_name(parsed_expr, words, units, input_names) for parsed_expr in parsed_exprs)
    return next((problem for problem in problems if problem is not None), None)


def _find_units(parsed_expr: exp.Expression, words: FrozenSet[str], input_names: Sequence[str]) -> FrozenSet[str]:
    """Return the date parts that aren't columns here, e.g. `MONTH` in `DATE_TRUNC(status, MONTH)` for BigQuery."""
    unknown_columns = {
        column.name.upper() for column in parsed_expr.find_all(exp.Column) if column.name not in input_names
    }
    return words.intersection(_DATE_PARTS) - unknown_columns


def _is_unit(node: exp.Expression) -> bool:
    # The second one is for `EXTRACT(MONTH FROM status)` and `WEEK(MONDAY)`.
    return node.arg_key == "unit" or (node.parent is not None and node.parent.key in ("extract", "week", "weekstart"))


def _find_problem_with_name(
    parsed_expr: exp.Expression, words: FrozenSet[str], units: FrozenSet[str], input_names: Sequence[str]
) -> Optional[str]:
    names = ", ".join(f"`{input_name}`" for input_name in input_names)
    # A `Var` is a word that isn't a column for one warehouse, and may be one for others, e.g. `day` in `DATE_TRUNC(day, status)`.
    # It can also be from a text, as in `DATE_TRUNC('day', status)`. SQLGlot writes some of them in upper case.
    unknown_words = words.difference(input_name.upper() for input_name in input_names)
    for node in parsed_expr.find_all(exp.Identifier, exp.Var, exp.Placeholder):
        if node.find_ancestor(exp.DataType) is not None or (
            node.key == "var" and node.name.upper() not in unknown_words
        ):
            continue
        if node.args.get("quoted"):
            return f"It can't have a name in quotes, such as `{node.name}`. Write a name without them, and a text in single quotes."
        if node.parent is not None and node.parent.args.get("table") is not None:
            return f"It can't have a name with a `.`, such as the name of a table. Write only the name of an input: {names}."
        if node.name not in input_names and not (
            node.name.upper() in units and (_is_unit(node) or node.find_ancestor(exp.Column) is node.parent)
        ):
            return (
                f"`{node.sql()}` isn't one of its `dimensions` or `metrics`: {names}. If it's a dimension of the entity or a "
                f"metric, add it there."
            )
    return None
