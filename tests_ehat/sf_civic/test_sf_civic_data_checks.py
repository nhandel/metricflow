"""Run the data checks for the SF Civic definitions, on the made-up rows and on the same tables with bad rows."""
from __future__ import annotations

import logging
from collections import Counter
from datetime import datetime
from typing import Any, Iterator, Mapping, Optional, Sequence, Tuple

import pytest
import sqlglot
from ehat_semantics.test_helpers.config_helpers import EhatTestConfiguration
from sqlglot import expressions

from ehat.compiler import EhatCompiler
from ehat.engine.ehat_engine import EhatEngine
from ehat.validation.data_checks import DataCheck, DataCheckKind, DataCheckLevel, data_checks
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from tests_ehat.fixtures.sql_clients.ddl_sql_client import SqlClientWithDDLMethods
from tests_ehat.sf_civic.expected_results import SF_CIVIC_DIRECTORY
from tests_ehat.table_snapshot.table_snapshots import (
    SqlTableSnapshot,
    SqlTableSnapshotLoader,
    SqlTableSnapshotRepository,
)

logger = logging.getLogger(__name__)

_Rows = Tuple[Tuple[Any, ...], ...]  # type: ignore[misc]

# What the made-up rows leave out on purpose. Found by comparing the columns in `tables/` by hand.
_EXPECTED_ROWS: Mapping[Tuple[DataCheckKind, str], _Rows] = {
    # The table with the weather only has four days.
    (
        DataCheckKind.UNMATCHED_FOREIGN_KEY,
        "Each `weather_date` in fct_building_permits is the `weather_date` of a row in dim_weather_daily.",
    ): (
        (datetime(2025, 12, 20), 1),
        (datetime(2026, 1, 10), 1),
        (datetime(2026, 1, 15), 1),
        (datetime(2026, 2, 10), 1),
    ),
    (
        DataCheckKind.UNMATCHED_FOREIGN_KEY,
        "Each `weather_date` in fct_building_inspections is the `weather_date` of a row in dim_weather_daily.",
    ): (
        (datetime(2026, 1, 12), 1),
        (datetime(2026, 1, 14), 1),
        (datetime(2026, 1, 15), 1),
        (datetime(2026, 1, 20), 1),
        (datetime(2026, 1, 22), 1),
        (datetime(2026, 3, 2), 1),
    ),
    (
        DataCheckKind.UNMATCHED_FOREIGN_KEY,
        "Each `permit_record_id` in fct_building_inspections is the `permit_record_id` of a row in fct_building_permits.",
    ): (("permit_9", 1),),
    (
        DataCheckKind.UNMATCHED_FOREIGN_KEY,
        "Each `post_id` in fct_parking_transactions is the `post_id` of a row in dim_parking_meters.",
    ): (("meter_9", 1),),
    (
        DataCheckKind.UNMATCHED_FOREIGN_KEY,
        "Each `biz_key` in fct_conformance_edge_cases is the `biz_key` of a row in dim_conformance_scd2 that is valid at "
        "`event_date`.",
    ): (("biz_b", 1),),
    # The calendar starts in October 2025.
    (
        DataCheckKind.UNMATCHED_FOREIGN_KEY,
        "Each `activity_month` in fct_sfo_passengers is the `date_day` of a row in dim_time_spine.",
    ): ((datetime(2024, 11, 1), 1), (datetime(2025, 1, 1), 1)),
    # A permit that isn't issued yet.
    (DataCheckKind.NULL_DATE, "`issued_date` in fct_building_permits is never NULL."): ((None, 1),),
}

# Rows to add to a copy of the tables.
_BAD_ROWS: Mapping[str, Sequence[Sequence[Optional[str]]]] = {
    "dim_police_precincts": (
        ("P10", "Mission Station", "D"),
        (None, "Two rows without an ID", "X"),
        (None, "Two rows without an ID", "X"),
    ),
    "dim_conformance_scd2": (
        # Starts before the first row ends.
        ("biz_a", "2026-01-15", "2026-02-01", "low", "retail", "tenant_south"),
        # Two rows without an end.
        ("biz_c", "2026-01-01", None, "low", "retail", "tenant_south"),
        ("biz_c", "2026-03-01", None, "low", "retail", "tenant_south"),
        # The second and the third row are inside the first one.
        ("biz_e", "2026-01-01", "2026-12-31", "low", "retail", "tenant_south"),
        ("biz_e", "2026-02-01", "2026-02-10", "low", "retail", "tenant_south"),
        ("biz_e", "2026-03-01", "2026-03-10", "low", "retail", "tenant_south"),
        # Good, as the second row is never valid, and neither is one without a start.
        ("biz_d", "2025-12-01", "2026-06-01", "low", "retail", "tenant_south"),
        ("biz_d", "2026-01-01", "2026-01-01", "low", "retail", "tenant_south"),
        ("biz_d", None, None, "low", "retail", "tenant_south"),
        # Rows without a key are never joined.
        (None, "2026-01-01", None, "low", "retail", "tenant_south"),
        (None, "2026-01-01", None, "low", "retail", "tenant_south"),
    ),
    # The business exists, but not yet on that day.
    "fct_conformance_edge_cases": (
        ("event_4", "biz_a", "2025-11-01", "tenant_south", "too early", "1.0", "1"),
        ("event_5", None, "2026-01-31", "tenant_south", "no business", "1.0", "1"),
    ),
    "fct_evictions": (
        ("evict_3", "2031-01-01", "2026-01-30", "geo_nowhere", "tenant_south", "0"),
        ("evict_4", "2031-01-01", "2026-01-30", "geo_nowhere", "tenant_south", "0"),
        ("evict_5", None, "2026-01-30", None, "tenant_south", "0"),
    ),
}
_REPEATED_DAY = "2026-01-15"

_EXPECTED_BAD_ROWS: Mapping[Tuple[DataCheckKind, str], _Rows] = {
    (DataCheckKind.DUPLICATE_KEY, "No two rows of dim_police_precincts have the same `precinct_id`."): (("P10", 2),),
    (DataCheckKind.NULL_KEY, "`precinct_id` in dim_police_precincts is never NULL."): ((None, 2),),
    (DataCheckKind.DUPLICATE_KEY, "No two rows of dim_time_spine have the same `date_day`."): (
        (datetime(2026, 1, 15), 2),
    ),
    (
        DataCheckKind.OVERLAPPING_VALIDITY,
        "No two rows of dim_conformance_scd2 with the same `biz_key` are valid at the same time. A row is valid from "
        "`valid_from_date` until before `valid_to_date`.",
    ): (
        ("biz_a", datetime(2025, 12, 1), datetime(2026, 2, 1), datetime(2026, 1, 15)),
        ("biz_c", datetime(2026, 1, 1), None, datetime(2026, 3, 1)),
        ("biz_e", datetime(2026, 1, 1), datetime(2026, 12, 31), datetime(2026, 2, 1)),
    ),
    (DataCheckKind.NULL_KEY, "`biz_key` in dim_conformance_scd2 is never NULL."): ((None, 2),),
    (
        DataCheckKind.UNMATCHED_FOREIGN_KEY,
        "Each `biz_key` in fct_conformance_edge_cases is the `biz_key` of a row in dim_conformance_scd2 that is valid at "
        "`event_date`.",
    ): (("biz_a", 1), ("biz_b", 1)),
    (
        DataCheckKind.UNMATCHED_FOREIGN_KEY,
        "Each `geo_id` in fct_evictions is the `geo_id` of a row in dim_geo_hierarchy.",
    ): (("geo_nowhere", 2),),
    (
        DataCheckKind.UNMATCHED_FOREIGN_KEY,
        "Each `file_date` in fct_evictions is the `date_day` of a row in dim_time_spine.",
    ): ((datetime(2031, 1, 1), 2),),
    (DataCheckKind.NULL_DATE, "`file_date` in fct_evictions is never NULL."): ((None, 1),),
    (DataCheckKind.DATE_NOT_IN_CALENDAR, "Each `file_date` in fct_evictions is in the calendar dim_time_spine."): (
        (datetime(2031, 1, 1), 2),
    ),
    # Validity dates are dates as well. The ones in the made-up rows are all in the calendar.
    (
        DataCheckKind.DATE_NOT_IN_CALENDAR,
        "Each `valid_to_date` in dim_conformance_scd2 is in the calendar dim_time_spine.",
    ): ((datetime(2026, 12, 31), 1), (datetime(2026, 6, 1), 1)),
}


def _table_snapshots() -> Sequence[SqlTableSnapshot]:
    return SqlTableSnapshotRepository(SF_CIVIC_DIRECTORY / "tables").table_snapshots


@pytest.fixture(scope="module")
def checks(sf_civic_manifest: PydanticSemanticManifest, ddl_sql_client: SqlClientWithDDLMethods) -> Sequence[DataCheck]:
    """The checks that can run. `tables/` only has the tables and columns that the cases need."""
    table_to_columns = {
        table.table_name: {column.name for column in table.column_definitions} for table in _table_snapshots()
    }
    result = []
    for check in data_checks(EhatCompiler(sf_civic_manifest, ddl_sql_client.sql_engine_type)):
        statement = sqlglot.parse_one(check.sql, read=ddl_sql_client.sql_engine_type.value.lower())
        # `SETTINGS join_use_nulls = 1` in ClickHouse looks like a column.
        statement.set("settings", None)
        tables = {table.name for table in statement.find_all(expressions.Table) if table.db}
        aliases = {alias.alias for alias in statement.find_all(expressions.Alias)}
        columns = {column.name for column in statement.find_all(expressions.Column)} - aliases
        if tables <= table_to_columns.keys() and columns <= set().union(*(table_to_columns[name] for name in tables)):
            result.append(check)
    return result


@pytest.fixture(scope="module")
def schema_with_bad_rows(
    ehat_test_configuration: EhatTestConfiguration, ddl_sql_client: SqlClientWithDDLMethods
) -> Iterator[str]:
    """A schema with the same tables, and rows that break the rules."""
    schema_name = f"{ehat_test_configuration.ehat_system_schema}_bad_rows"
    ddl_sql_client.create_schema(schema_name)
    loader = SqlTableSnapshotLoader(ddl_sql_client)
    for table in _table_snapshots():
        rows = [*table.rows, *_BAD_ROWS.get(table.table_name, ())]
        if table.table_name == "dim_time_spine":
            rows.extend(row for row in table.rows if row[0] == _REPEATED_DAY)
        loader.load(SqlTableSnapshot.create(table.table_name, table.column_definitions, rows, schema_name=schema_name))
    yield schema_name
    ddl_sql_client.drop_schema(schema_name, cascade=True)


def _find_rows(
    client: SqlClientWithDDLMethods, checks: Sequence[DataCheck], schema_name: str, schema_to_read: str
) -> Mapping[Tuple[DataCheckKind, str], _Rows]:
    """Run the checks, and return the rows of those that find any, sorted as text."""
    kind_and_rule_to_rows = {}
    for check in checks:
        rows = client.query(check.sql.replace(schema_name, schema_to_read)).rows
        if rows:
            rule = check.description.replace(f"{schema_name}.", "")
            kind_and_rule_to_rows[(check.kind, rule)] = tuple(sorted((tuple(row) for row in rows), key=str))
    return kind_and_rule_to_rows


def test_made_up_rows(
    ehat_test_configuration: EhatTestConfiguration,
    ddl_sql_client: SqlClientWithDDLMethods,
    sf_civic_engine: EhatEngine,
    checks: Sequence[DataCheck],
) -> None:
    """No key is broken. `sf_civic_engine` is here because it loads the tables."""
    schema_name = ehat_test_configuration.ehat_system_schema
    # Otherwise, this could pass because few checks can run.
    assert Counter(check.kind for check in checks) == {
        DataCheckKind.DUPLICATE_KEY: 25,
        DataCheckKind.NULL_KEY: 25,
        DataCheckKind.OVERLAPPING_VALIDITY: 1,
        DataCheckKind.UNMATCHED_FOREIGN_KEY: 71,
        DataCheckKind.NULL_DATE: 18,
        DataCheckKind.DATE_NOT_IN_CALENDAR: 22,
    }
    assert _find_rows(ddl_sql_client, checks, schema_name, schema_name) == _EXPECTED_ROWS
    assert all(
        check.level is DataCheckLevel.REPORT
        for check in checks
        if (check.kind, check.description.replace(f"{schema_name}.", "")) in _EXPECTED_ROWS
    )


def test_bad_rows(
    ehat_test_configuration: EhatTestConfiguration,
    ddl_sql_client: SqlClientWithDDLMethods,
    schema_with_bad_rows: str,
    checks: Sequence[DataCheck],
) -> None:
    """Each kind of check finds its bad rows, and no other check finds anything new."""
    schema_name = ehat_test_configuration.ehat_system_schema
    changed_tables = (*_BAD_ROWS, "dim_time_spine")
    checks_of_changed_tables = [
        check for check in checks if any(f"{schema_name}.{name}" in check.sql for name in changed_tables)
    ]
    expected_rows = {
        **{key: rows for key, rows in _EXPECTED_ROWS.items() if any(name in key[1] for name in changed_tables)},
        **_EXPECTED_BAD_ROWS,
    }
    assert {kind for kind, _ in _EXPECTED_BAD_ROWS} == set(DataCheckKind)
    assert _find_rows(ddl_sql_client, checks_of_changed_tables, schema_name, schema_with_bad_rows) == expected_rows
