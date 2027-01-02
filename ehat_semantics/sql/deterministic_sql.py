from __future__ import annotations

import logging
import re
from typing import FrozenSet

import sqlglot
from sqlglot.errors import SqlglotError
from sqlglot.tokens import TokenType

logger = logging.getLogger(__name__)

# Strict allowlist of deterministic, side-effect-free core SQL operator AST node keys permitted in
# expressions of steps that are shared. Deliberately excludes named
# scalar functions (which can be shadowed by user macros or dialect-specific volatile functions),
# qualified column references (e.g. Snowflake `seq.NEXTVAL`), and non-literal temporal casts.
_SAFE_DETERMINISTIC_FILTER_AST_KEYS: FrozenSet[str] = frozenset(
    (
        "and",
        "or",
        "not",
        "paren",
        "eq",
        "neq",
        "gt",
        "gte",
        "lt",
        "lte",
        "is",
        "in",
        "between",
        "like",
        "ilike",
        "nullsafeeq",
        "literal",
        "boolean",
        "null",
        "neg",
        "column",
        "identifier",
        "placeholder",
        "parameter",
        "cast",
        "trycast",
        "datatype",
        "datatypeparam",
        "interval",
        "var",
        "tuple",
        "add",
        "sub",
        "mul",
        "div",
        "case",
        "if",
    )
)

# Strict ISO-8601 date/time literal pattern permitted inside temporal `CAST` / `TRY_CAST` expressions.
# Rejects relative clock strings (`'now'`, `'today'`, `'yesterday'`, etc.) and any non-literal temporal casts.
_ISO_TEMPORAL_LITERAL_RE = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?|\d{2}:\d{2}:\d{2}(?:\.\d+)?)$"
)

_VALUE_PREDECESSOR_TOKEN_TYPES: FrozenSet[TokenType] = frozenset(
    (
        TokenType.VAR,
        TokenType.IDENTIFIER,
        TokenType.STRING,
        TokenType.NUMBER,
        TokenType.R_PAREN,
        TokenType.NULL,
        TokenType.TRUE,
        TokenType.FALSE,
    )
)


def is_deterministic_sql(where_sql: str) -> bool:
    """Return True iff `where_sql` uses only pure deterministic core SQL operators and unqualified columns.

    Rejects named functions/macros (including forms SQLGlot normalizes to operators/casts such as `mod(...)`,
    `if(...)`, `iif(...)`, `date_to_date_str(...)`, `like(a, b)`), qualified column/sequence references
    (e.g. Snowflake `calls.NEXTVAL`), bare `Var` nodes outside `INTERVAL`/`DataType`, and temporal casts whose
    operand is not a strict ISO date/time literal, numeric literal, or `NULL`.

    Example:
        "is_instant = true AND user__country IN ('US', 'CA')" -> True
        "CAST('2020-01-01' AS DATE) <= ds" -> True
        "mod(1, 2) <= 62" -> False
        "calls.NEXTVAL <= 1000" -> False
        "nextval('calls') <= 1000000" -> False
        "CAST(('now') AS TIMESTAMP) > ds" -> False
    """
    try:
        tokens = sqlglot.Tokenizer().tokenize(where_sql)
        parsed = sqlglot.parse_one(where_sql)
    except SqlglotError:
        return False

    # Reject named function-call syntax (`ident(...)`, `"ident"(...)`, or call-form `LIKE(...)`) except
    # `CAST(...)` / `TRY_CAST(...)`.
    for idx in range(len(tokens) - 1):
        tok = tokens[idx]
        if tokens[idx + 1].token_type != TokenType.L_PAREN:
            continue
        if tok.token_type == TokenType.IDENTIFIER:
            return False
        upper_text = tok.text.upper()
        if tok.token_type == TokenType.VAR and upper_text not in ("CAST", "TRY_CAST"):
            return False
        if upper_text in ("LIKE", "ILIKE"):
            if idx == 0 or tokens[idx - 1].token_type not in _VALUE_PREDECESSOR_TOKEN_TYPES:
                return False

    for ast_node in parsed.find_all(sqlglot.exp.Expression):
        if ast_node.key not in _SAFE_DETERMINISTIC_FILTER_AST_KEYS:
            return False
        # Allow `if` only as a `WHEN ... THEN ...` branch inside `CASE`, never as standalone `IF(...)` / `IIF(...)`.
        if ast_node.key == "if" and (ast_node.parent is None or ast_node.parent.key != "case"):
            return False
        # Reject qualified references such as Snowflake sequence `calls.NEXTVAL`.
        if ast_node.key == "column" and ast_node.args.get("table"):
            return False
        # Reject bare `Var` outside `INTERVAL` units or `DataType` specifications.
        if ast_node.key == "var":
            parent = ast_node.parent
            allowed_var = parent is not None and (
                (parent.key == "interval" and ast_node is parent.args.get("unit")) or parent.key == "datatype"
            )
            if not allowed_var:
                return False
        # Conservatively reject temporal casts unless the unwrapped operand is provably a static ISO literal or NULL.
        if ast_node.key in ("cast", "trycast"):
            to_expr = ast_node.args.get("to")
            if to_expr is None:
                return False
            to_sql = to_expr.sql().lower()
            if "date" in to_sql or "time" in to_sql:
                inner_expr = ast_node.this
                while inner_expr is not None and inner_expr.key == "paren":
                    inner_expr = inner_expr.this
                if inner_expr is None:
                    return False
                if inner_expr.key == "null":
                    continue
                if inner_expr.key != "literal":
                    return False
                if inner_expr.is_string and _ISO_TEMPORAL_LITERAL_RE.fullmatch(str(inner_expr.this).strip()) is None:
                    return False
    return True
