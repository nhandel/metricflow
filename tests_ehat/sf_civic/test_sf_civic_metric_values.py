"""Check medians, and the values of metrics in filters, with metrics that are added to the SF Civic definitions."""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import pytest

from ehat.compiler import EhatCompiler
from ehat.engine.ehat_engine import EhatEngine, EhatQueryRequest
from ehat.protocols.sql_client import SqlEngine
from ehat_semantic_interfaces.implementations.metric import PydanticMetric
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from tests_ehat.fixtures.manifest_fixtures import EhatEngineTestFixture
from tests_ehat.fixtures.sql_clients.ddl_sql_client import SqlClientWithDDLMethods

logger = logging.getLogger(__name__)


def _copy_with_metrics(manifest: PydanticSemanticManifest, *metrics: Mapping[str, object]) -> PydanticSemanticManifest:
    copied_manifest = manifest.copy(deep=True)
    copied_manifest.metrics = [*copied_manifest.metrics, *(PydanticMetric.parse_obj(metric) for metric in metrics)]
    return copied_manifest


_MEDIAN_RESPONSE_MINUTES = {
    "name": "median_response_minutes",
    "type": "simple",
    "type_params": {
        "expr": "CAST(response_time_seconds / 60 AS DECIMAL(10, 0))",
        "metric_aggregation_params": {
            "semantic_model": "fire_ems_calls",
            "agg": "percentile",
            "agg_params": {"percentile": 0.5},
            "agg_time_dimension": "call_date",
        },
    },
}
# Only `case_2` is open, and it has no resolution time yet.
_OPEN_CASE_HOURS = {
    "name": "open_case_hours",
    "type": "simple",
    "type_params": {
        "expr": "resolution_hours",
        "metric_aggregation_params": {
            "semantic_model": "cases_311",
            "agg": "sum",
            "agg_time_dimension": "opened_date",
        },
    },
    "filter": "{{ Dimension('case_311__status_description') }} = 'Open'",
}
_LAST_COST = {
    "name": "last_cost",
    "type": "simple",
    "type_params": {
        "expr": "effective_cost_usd",
        "metric_aggregation_params": {
            "semantic_model": "building_permits",
            "agg": "max_by",
            "agg_params": {"order_by": "filed_date"},
            "agg_time_dimension": "filed_date",
        },
    },
}


def _cumulative_metric(input_name: str) -> Mapping[str, object]:
    type_params = {"cumulative_type_params": {"metric": {"name": input_name}}}
    return {"name": f"{input_name}_to_date", "type": "cumulative", "type_params": type_params}


@pytest.mark.duckdb_only
def test_median_of_decimals(
    ddl_sql_client: SqlClientWithDDLMethods, sf_civic_engine: EhatEngine, sf_civic_manifest: PydanticSemanticManifest
) -> None:
    """The calls in Central took 3 and 4 minutes. Without a cast, DuckDB returns 3 for a DECIMAL without decimals."""
    manifest = _copy_with_metrics(sf_civic_manifest, _MEDIAN_RESPONSE_MINUTES)
    sql = EhatCompiler(manifest, SqlEngine.DUCKDB).compile(("median_response_minutes",), ("tenant",)).sql
    assert {tenant: value for tenant, value in ddl_sql_client.query(sql).rows} == {
        "tenant_south": 2,
        "tenant_central": 3.5,
    }


@pytest.mark.duckdb_only
def test_percentiles_in_redshift(sf_civic_manifest: PydanticSemanticManifest) -> None:
    """All percentiles in a SELECT have to be for the same values, so those of seconds and minutes are in two steps."""
    manifest = _copy_with_metrics(sf_civic_manifest, _MEDIAN_RESPONSE_MINUTES)
    metric_names = ("median_fire_response_seconds", "median_response_minutes")
    sql = EhatCompiler(manifest, SqlEngine.REDSHIFT).compile(metric_names, ("tenant",)).sql
    numbers_of_percentiles = (select.count("PERCENTILE_CONT(") for select in sql.split("SELECT"))
    assert sorted(number for number in numbers_of_percentiles if number) == [1, 1]


@pytest.mark.parametrize(
    "comparison, tenants, number_of_cases",
    (
        # Two of the tenants have no open cases.
        ("= 0", ("tenant_nw", "tenant_south"), 2),
        # Central has one, but its hours aren't known.
        ("IS NULL", ("tenant_central",), 2),
    ),
)
def test_unknown_sum_in_filter(
    ddl_sql_client: SqlClientWithDDLMethods,
    sf_civic_engine: EhatEngine,
    sf_civic_manifest: PydanticSemanticManifest,
    comparison: str,
    tenants: Sequence[str],
    number_of_cases: int,
) -> None:
    """A sum of only missing values is missing as well, and it's only 0 if there is nothing to add up."""
    engine = EhatEngineTestFixture.from_parameters(
        ddl_sql_client, _copy_with_metrics(sf_civic_manifest, _OPEN_CASE_HOURS)
    ).ehat_engine
    where = (f"{{{{ Metric('open_case_hours', ['tenant']) }}}} {comparison}",)
    listed = engine.query(EhatQueryRequest.create(group_by_names=("tenant",), where_constraints=where)).result_df
    assert listed is not None and sorted(str(tenant) for tenant, in listed.rows) == list(tenants)
    counted = engine.query(
        EhatQueryRequest.create(metric_names=("cases_311_opened",), where_constraints=where)
    ).result_df
    assert counted is not None and [row[0] for row in counted.rows] == [number_of_cases]


def test_last_row_to_date(
    ddl_sql_client: SqlClientWithDDLMethods, sf_civic_engine: EhatEngine, sf_civic_manifest: PydanticSemanticManifest
) -> None:
    """`last_cost` has its own `max_by`. Each day has the last permit until then, and the passed inspections until then."""
    manifest = _copy_with_metrics(
        sf_civic_manifest, _LAST_COST, *map(_cumulative_metric, ("last_cost", "passed_inspections"))
    )
    engine = EhatEngineTestFixture.from_parameters(ddl_sql_client, manifest).ehat_engine
    days = ("2026-01-09", "2026-01-10", "2026-01-20", "2026-01-31", "2026-02-01")
    day = "{{ TimeDimension('metric_time', 'day') }}"
    request = EhatQueryRequest.create(
        metric_names=("last_cost_to_date", "passed_inspections_to_date"),
        group_by_names=("metric_time__day",),
        where_constraints=(f"{day} IN ({', '.join(map(repr, days))})",),
        order_by_names=("metric_time__day",),
    )
    table = engine.query(request).result_df
    assert table is not None
    values = [(str(time)[:10], float(str(cost)), passed) for time, cost, passed in table.rows]
    assert values == list(zip(days, (1000, 200, 30, 30, 4), (None, None, 1, 2, 2)))
