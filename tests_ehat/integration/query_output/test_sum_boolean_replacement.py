"""Tests that what the error for `sum_boolean` says to write works, by copying it into the YAML.

The replacement with `sum` has the same rows as `sum_boolean` had. The one with `count` leaves out the groups with 0.
"""

from __future__ import annotations

import json
import logging
import re
import textwrap
from collections.abc import Iterable, Iterator, Mapping, Sequence

import pytest
from ehat_semantics.sql.sql_table import SqlTable
from ehat_semantics.test_helpers.config_helpers import EhatTestConfiguration

from ehat.data_table.ehat_table import EhatDataTable
from ehat_semantic_interfaces.validations.validator_helpers import SemanticManifestValidationException
from tests_ehat.fixtures.manifest_fixtures import EhatEngineTestFixture
from tests_ehat.fixtures.sql_clients.ddl_sql_client import SqlClientWithDDLMethods
from tests_ehat.integration.query_output.test_rows_of_metrics import _check_rows, _load_manifest, _time

logger = logging.getLogger(__name__)

_JAN, _FEB, _MAR = (_time(month, 1) for month in (1, 2, 3))

_COLUMN_NAMES = ("order_id", "status", "is_open", "price", "ordered_at")
_ROWS = (
    (1, "open", True, 20, _time(1, 5)),
    (2, "shipped", False, 10, _time(1, 5)),
    (3, "shipped", False, 40, _time(1, 20)),
    (4, "open", True, 5, _time(2, 10)),
    (5, "open", True, 160, _time(2, 12)),
    (6, "shipped", False, 320, _time(3, 1)),
)

_YAML = """
project_configuration:
  time_spines:
    - node_relation: {alias: mf_time_spine, schema_name: $schema}
      primary_column: {name: ds, time_granularity: day}
---
semantic_model:
  name: orders
  node_relation: {schema_name: $schema, alias: eh_test_sum_boolean_orders}
  defaults: {agg_time_dimension: ordered_at}
  entities: [{name: order, type: primary, expr: order_id}]
  dimensions:
    - {name: ordered_at, type: time, type_params: {time_granularity: day}}
    - {name: status, type: categorical}
    - {name: price, type: categorical}
    - {name: is_open_now, type: categorical, expr: is_open}
"""

# The `expr` in YAML, and the number of matching orders in January, February and March.
_EXPR_CASES: Sequence[tuple[str, tuple[int, int, int]]] = (
    ("expr: status = 'open'", (1, 2, 0)),
    # Without quotes, these wouldn't be valid in YAML, or end at the `#`.
    ("""expr: "'open' = status" """, (1, 2, 0)),
    ("""expr: "status = 'open' AND status <> ' # '" """, (1, 2, 0)),
    # Without quotes, this is only valid with a line for each setting.
    ("""expr: "status IN ('open', 'packed') AND COALESCE(price, 0) <> 5" """, (1, 1, 0)),
    # Comments, also in the last line
    ("expr: |\n  status = 'open'  -- not sent yet\n  OR price > 300  -- or expensive", (1, 2, 1)),
    # The column with the name of the measure or metric
    ("", (1, 2, 0)),
    ("expr: ''", (1, 2, 0)),
)
_LAST_DAY = "non_additive_dimension: {name: ordered_at, window_choice: max}"


@pytest.fixture(scope="module")
def schema(
    ddl_sql_client: SqlClientWithDDLMethods, create_source_tables: None, ehat_test_configuration: EhatTestConfiguration
) -> Iterator[str]:
    """The schema with the table above."""
    schema_name = ehat_test_configuration.ehat_source_schema
    table = SqlTable(schema_name, "eh_test_sum_boolean_orders")
    ddl_sql_client.execute(f"DROP TABLE IF EXISTS {table.sql}")
    ddl_sql_client.create_table_from_data_table(table, EhatDataTable.create_from_rows(_COLUMN_NAMES, _ROWS))
    yield schema_name
    ddl_sql_client.execute(f"DROP TABLE {table.sql}")


def _join(settings: Iterable[str], in_one_line: bool) -> str:
    """Join settings, each of which is YAML, in one of the two styles: `{name: a, agg: sum}`, or a line for each setting."""
    if in_one_line:
        return "{" + ", ".join(setting for setting in settings if setting) + "}"
    return "\n" + textwrap.indent("\n".join(settings), "  ")


def _create_measure(in_one_line: bool = False, **settings: str) -> str:
    """Return the YAML for a measure and its metric `is_open`. Each setting is YAML as well, e.g. `agg: sum`."""
    measure = _join(("name: is_open", "create_metric: true", *settings.values()), in_one_line)
    return f"{_YAML}  measures:\n    - {textwrap.indent(measure, ' ' * 4)}\n"


def _create_metric(in_one_line: bool = False, **settings: str) -> str:
    """Return the YAML for a metric `is_open` with its own aggregation."""
    aggregation = (text for name, text in settings.items() if name not in ("expr", "filter"))
    aggregation_text = f"metric_aggregation_params: {_join(('semantic_model: orders', *aggregation), in_one_line)}"
    type_params = f"type_params: {_join((settings['expr'], aggregation_text), in_one_line)}"
    metric = _join(("name: is_open", "type: simple", settings.get("filter", ""), type_params), in_one_line)
    return f"{_YAML}---\nmetric: {metric}\n"


def _copy_replacements(yaml: str) -> Sequence[Mapping[str, str]]:
    """Return the settings for `sum` and the ones for `count` from the error, e.g. `{"agg": "agg: sum", ...}`.

    For a metric, the error only has the condition for the `filter`. This replaces the columns in it with dimensions.
    """
    with pytest.raises(SemanticManifestValidationException) as exception_info:
        _load_manifest(yaml, "shop")
    message = str(exception_info.value)
    replacements: list[dict[str, str]] = []
    for text, name in re.findall(r"`((agg|expr|where): [^`]*)`", message):
        if name == "agg":
            replacements.append({})
        # With several lines, the indentation would be wrong after copying it.
        assert "\n" not in text
        replacements[-1][name] = text
    assert replacements[0] == {"agg": "agg: sum_boolean"}
    condition = re.search("says the same as `([^`]*)`", message)
    if condition:
        dimension_names = {"status": "status", "price": "price", "is_open": "is_open_now"}
        filter_sql = re.sub(
            r"\b(status|price|is_open)\b",
            lambda match: f"{{{{ Dimension('order__{dimension_names[match[0]]}') }}}}",
            condition[1],
        )
        replacements[-1]["filter"] = f"filter: {json.dumps(filter_sql)}"
    return replacements[1:]


def _check_metric(
    sql_client: SqlClientWithDDLMethods, yaml: str, schema: str, expected_rows: Sequence[Sequence[object]]
) -> None:
    engine = EhatEngineTestFixture.from_parameters(sql_client, _load_manifest(yaml, schema)).ehat_engine
    group_by_names = ("metric_time__month",) if len(expected_rows) > 1 else ()
    _check_rows(engine, sql_client, ("is_open",), group_by_names, (), expected_rows)


def _get_rows(numbers: Sequence[int]) -> Sequence[tuple[object, int]]:
    return tuple(zip((_JAN, _FEB, _MAR), numbers))


def _get_rows_without_0(numbers: Sequence[int]) -> Sequence[tuple[object, int]]:
    return tuple(row for row in _get_rows(numbers) if row[1] != 0)


@pytest.mark.parametrize("in_one_line", (False, True))
@pytest.mark.parametrize(
    "expr, where, numbers",
    (
        *((expr, "", numbers) for expr, numbers in _EXPR_CASES),
        ("expr: status = 'open'", 'where: "price > 10  -- not cheap\\n"', (1, 1, 0)),
    ),
)
def test_measure(  # noqa: D103
    ddl_sql_client: SqlClientWithDDLMethods,
    schema: str,
    expr: str,
    where: str,
    numbers: Sequence[int],
    in_one_line: bool,
) -> None:
    sum_settings, count_settings = _copy_replacements(_create_measure(agg="agg: sum_boolean", expr=expr, where=where))
    sum_yaml = _create_measure(in_one_line, **{"where": where, **sum_settings})
    _check_metric(ddl_sql_client, sum_yaml, schema, _get_rows(numbers))
    count_yaml = _create_measure(in_one_line, **count_settings)
    _check_metric(ddl_sql_client, count_yaml, schema, _get_rows_without_0(numbers))


@pytest.mark.parametrize("in_one_line", (False, True))
@pytest.mark.parametrize("expr, numbers", _EXPR_CASES)
def test_metric(  # noqa: D103
    ddl_sql_client: SqlClientWithDDLMethods, schema: str, expr: str, numbers: Sequence[int], in_one_line: bool
) -> None:
    sum_settings, count_settings = _copy_replacements(_create_metric(agg="agg: sum_boolean", expr=expr))
    _check_metric(ddl_sql_client, _create_metric(in_one_line, **sum_settings), schema, _get_rows(numbers))
    _check_metric(ddl_sql_client, _create_metric(in_one_line, **count_settings), schema, _get_rows_without_0(numbers))


def test_last_day(ddl_sql_client: SqlClientWithDDLMethods, schema: str) -> None:
    """The last day has no open order, so the number is 0. A `count` would give the one of February, which is old."""
    for create_yaml in (_create_measure, _create_metric):
        settings: dict[str, str] = {"expr": "expr: status = 'open'", "last_day": _LAST_DAY}
        (sum_settings,) = _copy_replacements(create_yaml(False, agg="agg: sum_boolean", **settings))
        _check_metric(ddl_sql_client, create_yaml(False, **{**settings, **sum_settings}), schema, ((0,),))
