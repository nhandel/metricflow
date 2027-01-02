"""Tests the definition of dimensions that are calculated from other dimensions, from loading the YAML to the validation."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import pytest

from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.parsing.dir_to_model import (
    SemanticManifestBuildResult,
    parse_yaml_files_to_validation_ready_semantic_manifest,
)
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from ehat_semantic_interfaces.type_enums import DimensionType
from ehat_semantic_interfaces.validations.semantic_manifest_validator import SemanticManifestValidator
from ehat_semantic_interfaces.validations.top_level_dimension_expr import (
    find_expr_problem,
    find_unused_names,
    is_name_of_column,
)
from ehat_semantic_interfaces.validations.top_level_dimensions import TopLevelDimensionRule
from ehat_semantic_interfaces.validations.validator_helpers import (
    SemanticManifestValidationException,
    ValidationIssueLevel,
)
from tests_ehat_semantic_interfaces.example_project_configuration import (
    EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE,
)

logger = logging.getLogger(__name__)

_ORDER_KIND = """
  name: order_kind
  entity: order
  type: categorical
  dimensions: [is_gift, status]
  expr: "CASE WHEN is_gift THEN 'gift' ELSE status END"
"""
_YAML = """
semantic_model:
  name: orders
  node_relation: {schema_name: shop, alias: orders}
  defaults: {agg_time_dimension: ordered_at}
  entities:
    - {name: order, type: primary, expr: order_id}
    - {name: customer, role: buyer, type: foreign, expr: buyer_id}
  dimensions:
    - {name: ordered_at, type: time, type_params: {time_granularity: day}}
    - {name: status, type: categorical}
    - {name: country, type: categorical}
    - {name: user, type: categorical}
---
semantic_model:
  name: order_details
  node_relation: {schema_name: shop, alias: order_details}
  primary_entity: detail
  entities: [{name: order, type: unique, expr: order_id}]
  dimensions:
    - {name: country, type: categorical}
    - {name: priority, type: categorical}
---
# Each row is an order, but there's no column that says which one.
semantic_model:
  name: archived_orders
  node_relation: {schema_name: shop, alias: archived_orders}
  primary_entity: order
  dimensions: [{name: archive, type: categorical}]
---
semantic_model:
  name: tags
  node_relation: {schema_name: shop, alias: tags}
  entities:
    - {name: tag, type: primary, expr: tag_id}
    - {name: order, type: foreign, expr: order_id}
  measures: [{name: gift_tags, agg: any, expr: tag_name = 'gift'}]
  dimensions:
    - {name: tag_name, type: categorical}
    - {name: is_gift, type: categorical, measure: gift_tags, entity: order}
---
metric:
  name: order_count
  type: simple
  type_params:
    expr: order_id
    metric_aggregation_params: {semantic_model: orders, agg: count, agg_time_dimension: ordered_at}
"""


def _build(*dimensions: str) -> SemanticManifestBuildResult:
    return parse_yaml_files_to_validation_ready_semantic_manifest(
        [
            EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE,
            YamlConfigFile(
                filepath="shop.yaml",
                contents=_YAML + "".join(f"---\ndimension:{dimension}" for dimension in dimensions),
            ),
        ],
        apply_transformations=False,
    )


def _find_problems(manifest: PydanticSemanticManifest) -> Sequence[str]:
    """Return the messages of the rule for errors, which also have to be errors in the full validation."""
    messages = [
        issue.message
        for issue in TopLevelDimensionRule.validate_manifest(manifest)
        if issue.level is ValidationIssueLevel.ERROR
    ]
    result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(manifest)
    assert set(messages) <= {error.message for error in result.errors}
    return messages


def test_definition() -> None:
    """The YAML has the same fields after a round trip through JSON, and a manifest without the field still loads."""
    manifest = _build(_ORDER_KIND).semantic_manifest
    assert _find_problems(manifest) == []
    (dimension,) = PydanticSemanticManifest.parse_raw(manifest.json()).dimensions
    assert (dimension.name, dimension.entity, dimension.type) == ("order_kind", "order", DimensionType.CATEGORICAL)
    assert dimension.dimensions == ["is_gift", "status"]
    assert dimension.expr == "CASE WHEN is_gift THEN 'gift' ELSE status END"

    assert PydanticSemanticManifest.parse_raw(manifest.json(exclude={"dimensions"})).dimensions == []


@pytest.mark.parametrize(
    "old, new, message",
    (
        (
            "name: order_kind",
            "name: status",
            "`order__status` has more than one definition, as it's also in semantic model",
        ),
        ("name: order_kind", "name: is_gift", "as it's also in semantic model `tags`"),
        ("name: order_kind", "name: priority", "as it's also in semantic model `order_details`"),
        ("name: order_kind", "name: archive", "as it's also in semantic model `archived_orders`"),
        ("entity: order", "entity: shop", "There is no entity `shop`. Use one of these: `customer`, `order`, `tag`."),
        ("entity: order", "entity: buyer", "`buyer` is a role. Use the entity `customer`"),
        ("type: categorical", "type: time", "It can't have `type: time` yet. Use `type: categorical`."),
        (
            "[is_gift, status]",
            "[]",
            "List the dimensions that its `expr` uses in `dimensions`, and the metrics in `metrics`.",
        ),
        ("[is_gift, status]", "[is_gift, status, status]", "`status` is more than once in `dimensions`."),
        ("[is_gift, status]", "[is_gift, state]", "`state` isn't a dimension of `order`."),
        # It belongs to a tag.
        ("[is_gift, status]", "[is_gift, tag_name]", "`tag_name` isn't a dimension of `order`."),
        ("[is_gift, status]", "[is_gift, order__status]", "Write a name without an entity"),
        ("[is_gift, status]", "[is_gift, order_count]", "`order_count` is a metric and not a dimension of `order`."),
        ("[is_gift, status]", "[is_gift, country]", "defined in the semantic models `orders` and `order_details`"),
        ("[is_gift, status]", "[is_gift, ordered_at]", "`ordered_at` is a time, which can't be an input yet."),
        ("[is_gift, status]", "[is_gift, order_kind]", "`order_kind` is also a top-level dimension"),
        ("[is_gift, status]", "[is_gift, archive]", "Add it to its `entities`, with the column in `expr`."),
        (
            "[is_gift, status]",
            "[is_gift, user]",
            "`user` can't be an input, as not all warehouses read it as a column.",
        ),
        ("name: order_kind", "name: customer", "`order__customer` can already be the key of `customer`"),
        ("name: order_kind", "name: buyer", "`order__buyer` can already be the key of `buyer`"),
        ("name: order_kind", "name: order", "`order__order` can already be the key of `order`"),
        ("ELSE status", "ELSE priority", "`priority`"),
        ("is_gift THEN", "EXISTS(order__tags WHERE tag_name = 'gift') THEN", "It can't have a subquery."),
        ("ELSE status", "ELSE MAX(status)", "It can't have an aggregation"),
        ("ELSE status", "ELSE MAX(status) OVER ()", "It can't have a window function"),
        ("ELSE status", "ELSE orders.status", "such as the name of a table"),
        ("ELSE status END", "ELSE status", "It isn't valid SQL for one value."),
    ),
)
def test_problem(old: str, new: str, message: str) -> None:
    """Each message names the dimension and what to change."""
    assert old in _ORDER_KIND
    messages = _find_problems(_build(_ORDER_KIND.replace(old, new)).semantic_manifest)
    name = new.removeprefix("name: ") if new.startswith("name: ") else "order_kind"
    assert any(
        text.startswith(f"The dimension `{name}` isn't valid. ") and message in text for text in messages
    ), messages


def test_two_definitions() -> None:
    """The same name is fine for two entities, but not twice for the same one."""
    for_tag = _ORDER_KIND.replace("entity: order", "entity: tag").replace("[is_gift, status]", "[tag_name]")
    for_tag = for_tag.replace("CASE WHEN is_gift THEN 'gift' ELSE status END", "UPPER(tag_name)")
    assert _find_problems(_build(_ORDER_KIND, for_tag).semantic_manifest) == []
    messages = _find_problems(_build(_ORDER_KIND, _ORDER_KIND).semantic_manifest)
    assert any(
        "`order__order_kind` has more than one top-level definition" in message for message in messages
    ), messages


def test_unused_input() -> None:
    """It's only a warning, as for an input of a derived metric."""
    manifest = _build(_ORDER_KIND.replace("[is_gift, status]", "[is_gift, status, priority]")).semantic_manifest
    assert _find_problems(manifest) == []
    result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(manifest)
    messages = {warning.message for warning in result.warnings}
    assert "The `expr` of dimension `order_kind` doesn't use `priority`. Remove it from `dimensions`." in messages


@pytest.mark.parametrize(
    "old, new",
    (
        ("  entity: order\n", ""),
        ("  expr: \"CASE WHEN is_gift THEN 'gift' ELSE status END\"\n", ""),
        ("  type: categorical\n", "  type: categorical\n  measure: gift_tags\n"),
        # There are no aliases.
        ("[is_gift, status]", "[{name: is_gift, alias: gift}, status]"),
    ),
)
def test_schema(old: str, new: str) -> None:
    """Other fields and missing fields are found when the YAML is loaded."""
    assert old in _ORDER_KIND
    with pytest.raises(SemanticManifestValidationException):
        _build(_ORDER_KIND.replace(old, new))


_INPUT_NAMES = ("is_gift", "status", "n")


@pytest.mark.parametrize(
    "expr",
    (
        "CASE WHEN is_gift THEN 'gift' ELSE status END",
        "LEFT(status,1)",
        "left(status, 1)",
        "status || 'x'",
        "CAST(status AS VARCHAR)",
        "CAST(n AS double precision)",
        "CAST(n AS DECIMAL(10, 2)) + n",
        "n::decimal(10,2) + n",
        "status::text",
        "status::varchar(10) || status",
        "status IS DISTINCT FROM 'x'",
        "status IS NOT DISTINCT FROM 'x'",
        "not is_gift",
        "n <> 0",
        "n != 0",
        "n % 2 = 1",
        "n*2",
        "COALESCE(status, 'none')",
        "CONCAT(status, '-', status)",
        "status LIKE 'a%' ESCAPE '!'",
        "status NOT LIKE 'a'",
        "status ~ 'a'",
        "status SIMILAR TO 'a'",
        "status IN ('a','b')",
        "status NOT IN ('a')",
        "n BETWEEN 1 AND 2",
        "IF(is_gift, 1, 2)",
        "CAST(n AS Nullable(String))",
        "regexp_like(status, '^\\d+$')",
        "status = 'it''s'",
        "case when status is null then 'a' end",
        "CAST(n AS TIMESTAMP WITH TIME ZONE)",
        "status = 'user'",
        "TRY_CAST(status AS INT) > 1",
        "n > -1.5",
        "NULLIF(status, '')",
        "UPPER(CAST(n AS text)) || status",
        # The words in these belong to a function or an operator.
        "substring(status from 1 for 2)",
        "trim(leading 'o' from status)",
        "OVERLAY(status PLACING 'a' FROM 1)",
        "status AT TIME ZONE 'x'",
        "DATE '2020-01-01'",
        "INTERVAL '1 day'",
        "CURRENT_DATE",
        "status[1:2]",
        "status ->> 'a'",
        "DATE_TRUNC('day', CAST(status AS date))",
        "DATEDIFF('day', n, status)",
        # Here, `day` is the unit of one function and the name of another one.
        "DATEDIFF('day', n, status) + DAY(status)",
        # In Snowflake, this returns many rows, but it only works in a `FROM` there.
        "array_to_string(flatten([[status], ['x']]), ',')",
        "DATE_TRUNC(day, status) + DAY(status)",
        # Units that at least one warehouse doesn't read as a column.
        "EXTRACT(YEAR FROM status)",
        "EXTRACT(isoweek FROM status)",
        "status + INTERVAL 30 DAY",
        "status + INTERVAL '30' days",
        "status < DATE_SUB(CURRENT_DATE(), INTERVAL 30 DAY)",
        "DATE_TRUNC(day, status)",
        "DATE_TRUNC(status, MONTH)",
        "DATE_DIFF(status, n, DAY)",
        "DATEDIFF(day, n, status)",
        "DATEDIFF(dd, n, status)",
        "DATEADD(month, 1, status)",
        "LAST_DAY(status, MONTH)",
        # A text is fine, also if SQLGlot doesn't know the unit.
        "DATE_TRUNC('fiscal_year', status)",
        # SQLGlot reads `WEEK` as a week from Sunday for BigQuery.
        "DATE_TRUNC(status, WEEK)",
        "DATE_TRUNC(status, WEEK(MONDAY))",
        "DATE_DIFF(status, n, week(monday))",
        "EXTRACT(DATE FROM status)",
        # The name of a type in the warehouse.
        "CAST(status AS order_status)",
    ),
)
def test_valid_expr(expr: str) -> None:
    """Functions, types and operators of the warehouses don't have to be known."""
    assert find_expr_problem(expr, _INPUT_NAMES) is None


@pytest.mark.parametrize(
    "expr",
    (
        "LEFT(user, 1)",
        "LEFT(priority, 1)",
        "orders.status",
        "status.a",
        '"status"',
        "`status`",
        "(SELECT 1)",
        "(SELECT status FROM orders)",
        "EXISTS(SELECT 1 FROM t)",
        "EXISTS (SELECT 1)",
        "MAX(status)",
        "COUNT(*)",
        "count(distinct status)",
        "ROW_NUMBER() OVER (ORDER BY status)",
        "SUM(n) OVER ()",
        "uniq(status)",
        "listagg(status, ',')",
        "status -- c",
        "status /* c */",
        "a; b",
        "status; DROP TABLE x",
        "status;",
        "$1",
        "?",
        "#1",
        "status # c",
        "status // c",
        "{{ Dimension('order__status') }}",
        "*",
        "COLUMNS(*)",
        "status status",
        "status AS x",
        "CASE WHEN",
        "current_timestamp()||user",
        "is_gift, status",
        "status = @x",
        "status = :x",
        "status) OR (is_gift",
        "CAST(n AS text) || priority",
        "CAST(priority AS text)",
        "n::text || priority",
        "n::priority || priority",
        "(FROM status)",
        "(VALUES (1))",
        "(TABLE status)",
        # Each of these has a unit, and a name that isn't an input.
        "DATE_TRUNC(priority, MONTH)",
        "DATE_TRUNC(quarter, MONTH)",
        "DATE_TRUNC(status, MONTH) || month",
        "DATE_TRUNC(month, orders.month)",
        "DATE_TRUNC(status, MONTH) || @month",
        "EXTRACT(YEAR FROM priority)",
        "EXTRACT(priority FROM status)",
        "priority + INTERVAL 30 DAY",
        "CONCAT(status, month)",
        "CONCAT(status, monday)",
        "DATE_TRUNC(priority, WEEK(MONDAY))",
        "f(status, MONTH)",
        "status = 'it\\'s'",
        "",
        "  ",
        "STATUS",
        "'abc",
        "x -> y",
        "rowid",
        "TRIM(priority FROM status)",
        "CASE status WHEN priority THEN 1 END",
        "CAST(CAST(n AS text) || priority AS text)",
        "n::text priority",
        "status COLLATE priority",
        "CAST(n AS text, priority)",
        "$$a$$",
        "status IS priority",
        "f(x => status)",
        "[x for x in status]",
        "DECIMAL(n) AS priority",
        "CAST(n AS text)(priority)",
        "CONCAT(status, escape)",
        "status LIKE escape",
        "COALESCE(status, end)",
        # These return many rows.
        "unnest([status, status])",
        "unnest(string_split(status, 'p'))",
        "UPPER(unnest([status]))",
        "explode(status)",
        "arrayJoin([status])",
        "COALESCE(list_value(status, status).unnest(), status)",
        "[status, status].UNNEST ()",
        "unlist([status, status])",
        "list_value(status, status).unlist()",
        "regexp_split_to_table(status, 'p')",
        "generate_subscripts([status, status], 1)",
        # These find columns by a text, which can be any column.
        "COLUMNS('status')",
        "CONCAT(status, columns('__revenue'))",
        "IDENTIFIER('priority')",
        # SQLGlot doesn't know this function, but it knows that only an aggregation is used like this.
        "f(DISTINCT status)",
        "f(status ORDER BY n)",
        "f(status LIMIT 1)",
        "f(status) IGNORE NULLS",
        "f(status) RESPECT NULLS",
        "f(status) FILTER (WHERE is_gift)",
        "f(status) WITHIN GROUP (ORDER BY n)",
        # These end the `CASE` that has the expression in a query.
        "status END",
        "status END || CASE WHEN is_gift THEN 1",
        "status END, CASE WHEN is_gift THEN 1",
        "status END FROM orders WHERE CASE WHEN is_gift THEN is_gift",
        "status END; SELECT CASE WHEN is_gift THEN 1",
        "status END LIMIT CASE WHEN is_gift THEN 1",
    ),
)
def test_invalid_expr(expr: str) -> None:
    """Names that aren't listed and anything that needs more than the row are errors. In doubt, it's an error too."""
    assert find_expr_problem(expr, _INPUT_NAMES) is not None


@pytest.mark.parametrize(
    "expr",
    (
        "DATE_TRUNC(status, DAY)",
        "DATE_TRUNC(day, status)",
        "DATE_TRUNC(status, DAY) || day",
        # Only some warehouses have the unit first.
        "DATEADD(month, 1, status) || DATE_TRUNC(status, day)",
    ),
)
def test_input_with_the_name_of_a_unit(expr: str) -> None:
    """The unit is fine if it's an input too."""
    assert find_expr_problem(expr, ("status", "day")) is None


def test_problem_next_to_a_unit() -> None:
    """The message is about the name, and not about the unit."""
    problem = find_expr_problem("DATE_TRUNC(priority, MONTH)", _INPUT_NAMES)
    assert problem is not None and problem.startswith("`priority` isn't one of its `dimensions`")


@pytest.mark.parametrize(
    "name, is_column",
    (
        *((name, True) for name in ("status", "current_status", "date", "comment", "format", "level", "escape_room")),
        # Some warehouses reserve these, and give an error there.
        *((name, True) for name in ("type", "tag", "percent", "rows", "check", "table")),
        # These are values.
        *((name, False) for name in ("true", "false", "null", "nan", "inf", "infinity")),
        # These are functions.
        *(
            (name, False)
            for name in (
                "user",
                "session_user",
                "system_user",
                "current_date",
                "current_role",
                "current_schema",
                "sysdate",
            )
        ),
        # These are functions of Redshift.
        *((name, False) for name in ("current_namespace", "current_aws_account")),
        # These need quotes in all warehouses.
        *(
            (name, False)
            for name in ("group", "order", "end", "desc", "to", "default", "case", "distinct", "as", "fetch")
        ),
    ),
)
def test_name_of_column(name: str, is_column: bool) -> None:
    """An input is used in the `expr` without quotes, which has to be the value of the input in all warehouses."""
    assert is_name_of_column(name) is is_column


def test_unused_names() -> None:
    """A name inside of a text isn't a use of it."""
    assert tuple(find_unused_names("status || 'n'", ("status", "n"))) == ("n",)
