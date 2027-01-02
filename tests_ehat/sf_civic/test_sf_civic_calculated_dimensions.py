"""Check the errors and lists for the dimensions in `examples/sf_civic/calculated_dimensions.yml`."""
from __future__ import annotations

import json
import logging
from typing import Mapping, Optional, Sequence

import pytest
from ehat_semantics.naming.linkable_spec_name import StructuredLinkableSpecName

from ehat.compiler import EhatCompiler
from ehat.compiler_models import ChangedDates, EhatQueryError
from ehat.engine.ehat_engine import EhatEngine
from ehat.protocols.sql_client import SqlClient, SqlEngine
from ehat_semantic_interfaces.implementations.elements.dimension import PydanticDimension
from ehat_semantic_interfaces.implementations.elements.measure import PydanticMeasure
from ehat_semantic_interfaces.implementations.metric import PydanticMetric
from ehat_semantic_interfaces.implementations.saved_query import PydanticSavedQuery, PydanticSavedQueryQueryParams
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.duckdb_only

_NAME = "permit__has_failed_inspection"


def _copy_with_dimension(
    manifest: PydanticSemanticManifest,
    model_name: str,
    dimension: Mapping[str, object],
    measure: Optional[Mapping[str, object]] = None,
) -> PydanticSemanticManifest:
    copied_manifest = manifest.copy(deep=True)
    (semantic_model,) = (model for model in copied_manifest.semantic_models if model.name == model_name)
    semantic_model.dimensions = [*semantic_model.dimensions, PydanticDimension.parse_obj(dimension)]
    if measure is not None:
        semantic_model.measures = [*semantic_model.measures, PydanticMeasure.parse_obj(measure)]
    return copied_manifest


@pytest.mark.parametrize(
    "group_by, item",
    (
        (("permit", _NAME), None),
        # There is no way from a permit to a BART trip.
        (("bart_od_hour", _NAME), _NAME),
        # No table has a row for each district, so it isn't known which ones to list.
        ((_NAME, "assembly_district__number_of_precincts"), "assembly_district__number_of_precincts"),
    ),
)
def test_query_without_metrics(
    sf_civic_manifest: PydanticSemanticManifest, group_by: Sequence[str], item: Optional[str]
) -> None:
    """If a query needs a metric, the error and the saved query name the dimension."""
    manifest = _copy_with_dimension(
        sf_civic_manifest,
        "election_precincts",
        {
            "name": "number_of_precincts",
            "type": "categorical",
            "measure": "precinct_count",
            "entity": "assembly_district",
        },
        {"name": "precinct_count", "agg": "count"},
    )
    manifest.saved_queries.append(
        PydanticSavedQuery(
            name="without_metrics",
            query_params=PydanticSavedQueryQueryParams(
                metrics=[],
                group_by=[f"Dimension('{name}')" if "__" in name else f"Entity('{name}')" for name in group_by],
            ),
        )
    )
    compiler = EhatCompiler(manifest, SqlEngine.DUCKDB)
    (saved_query,) = (saved_query for saved_query in compiler.saved_queries() if saved_query.name == "without_metrics")
    if item is None:
        assert compiler.compile((), group_by).output_columns == tuple(group_by)
        assert saved_query.unsupported_reason is None
        return
    with pytest.raises(EhatQueryError) as exception_info:
        compiler.compile((), group_by)
    error = exception_info.value
    assert (error.code, error.offending_item) == ("MISSING_METRIC", item)
    assert error.message == f"The dimension needs a metric in the query: {item}"
    assert saved_query.unsupported_reason == error.message


def test_names(sf_civic_engine: EhatEngine, sf_civic_manifest: PydanticSemanticManifest) -> None:
    """The dimension belongs to the permit, and not to the inspections that it's calculated from."""
    dimension_names = {dimension.dunder_name for dimension in sf_civic_engine.list_dimensions()}
    queryable_names = EhatCompiler(sf_civic_manifest, SqlEngine.DUCKDB).queryable_names()
    for name, is_expected in ((_NAME, True), ("dbi_inspection__has_failed_inspection", False)):
        assert (name in dimension_names) is is_expected
        assert (name in queryable_names.dimension_names) is is_expected
        assert sf_civic_engine.group_by_exists(StructuredLinkableSpecName.from_name(name, ())) is is_expected


@pytest.mark.parametrize("has_dimension", (False, True))
def test_changed_inspections(sf_civic_manifest: PydanticSemanticManifest, has_dimension: bool) -> None:
    """A failed inspection also moves the permit's inspections in other months to another group."""
    manifest = sf_civic_manifest.copy(deep=True)
    group_by = ["TimeDimension('metric_time', 'month')", *([f"Dimension('{_NAME}')"] if has_dimension else [])]
    manifest.saved_queries.append(
        PydanticSavedQuery(
            name="by_month",
            query_params=PydanticSavedQueryQueryParams(metrics=["dbi_inspection_lines_total"], group_by=group_by),
        )
    )
    schema_name = manifest.semantic_models[0].node_relation.schema_name
    changed_dates = ChangedDates(f"{schema_name}.fct_building_inspections", "appointment_date", ("2026-01-30",))
    result = EhatCompiler(manifest, SqlEngine.DUCKDB).map_affected_buckets("by_month", (changed_dates,))
    assert result.full_rebuild_required is has_dimension


_TIME = {"type": "time", "type_params": {"time_granularity": "day"}}


@pytest.mark.parametrize(
    "model_name, measure, settings, message",
    (
        ("dbi_inspection_lines", {"agg": "max_by"}, {}, "`max_by` needs an `order_by`"),
        (
            "dbi_inspection_lines",
            {"agg": "max", "agg_params": {"order_by": "result"}},
            {},
            "`max` can't have an `order_by`",
        ),
        ("dbi_inspection_lines", {"agg": "any"}, {}, "`any` needs an `expr`"),
        ("dbi_inspection_lines", {"agg": "count"}, {"entity": None}, "With a `measure`, it also needs an `entity`"),
        ("dbi_inspection_lines", {"agg": "count"}, {"measure": None}, "With an `entity`, it also needs a `measure`"),
        ("dbi_inspection_lines", {"agg": "count"}, {"expr": "result"}, "It can't have an `expr` next to `measure`"),
        ("dbi_inspection_lines", {"agg": "count"}, {"measure": "some_count"}, "has no measure `some_count`"),
        ("dbi_inspection_lines", {"agg": "count"}, {"measure": "parking_meter_count"}, "It's in `parking_meters`"),
        ("dbi_inspection_lines", {"agg": "count"}, {"name": "some_measure"}, "has a measure with the same name"),
        ("fire_ems_calls", {"agg": "percentile"}, {"entity": "geo"}, "which requires agg_params.percentile"),
        (
            "fire_ems_calls",
            {"agg": "percentile", "agg_params": {"percentile": 1}},
            {"entity": "geo"},
            "'1.0', but must be between 0 and 1",
        ),
        (
            "fire_ems_calls",
            {"agg": "median", "agg_params": {"percentile": 0.9}},
            {"entity": "geo"},
            "uses a MEDIAN aggregation, while percentile is set to '0.9'",
        ),
        (
            "fire_ems_calls",
            {"agg": "percentile", "agg_params": {"percentile": 0.9, "use_approximate_percentile": True}},
            {"entity": "geo"},
            "has `use_approximate_percentile`, which only works for metrics",
        ),
        ("dbi_inspection_lines", {"agg": "count"}, _TIME, "`agg: count`, which isn't a time"),
        ("dbi_inspection_lines", {"agg": "max"}, {"is_partition": True}, "it can't be a partition"),
        ("dbi_inspection_lines", {"agg": "max"}, {"entity": "station"}, "`entity: station` has to be a foreign"),
        # Each business has a row for every time that something about it changed.
        ("businesses_scd2", {"agg": "count"}, {"entity": "geo"}, "has rows that are only valid for a period"),
        # The week isn't an entity with a column, so several rows can't be told apart.
        (
            "city_pulse_weekly_mf",
            {"agg": "max_by", "agg_params": {"order_by": "week_start"}},
            {"entity": "neighborhood"},
            "`max_by` needs a primary or unique entity",
        ),
        # The permits have a dimension with this name.
        (
            "dbi_inspection_lines",
            {"agg": "max"},
            {"name": "permit_status"},
            "The name `permit__permit_status` has more than one definition",
        ),
    ),
)
def test_invalid_definition(
    sf_civic_manifest: PydanticSemanticManifest,
    model_name: str,
    measure: Mapping[str, object],
    settings: Mapping[str, object],
    message: str,
) -> None:
    """The message says what to change."""
    dimension = {"name": "some_value", "type": "categorical", "measure": "some_measure", "entity": "permit", **settings}
    manifest = _copy_with_dimension(sf_civic_manifest, model_name, dimension, {"name": "some_measure", **measure})
    issues = EhatCompiler(manifest, SqlEngine.DUCKDB).validate().issues
    assert any(message in issue.message for issue in issues if issue.level == "ERROR"), issues


def _own_max_by(model_name: str, **settings: object) -> Mapping[str, object]:
    """A metric with its own aggregation."""
    aggregation_params = {
        "semantic_model": model_name,
        "agg": "max_by",
        "agg_params": {"order_by": "week_start"},
        **settings,
    }
    return {"type": "simple", "type_params": {"expr": "1", "metric_aggregation_params": aggregation_params}}


@pytest.mark.parametrize(
    "metric, message",
    (
        (
            {"type": "simple", "type_params": {"measure": {"name": "any_failed_inspection"}}},
            "can't use measure `any_failed_inspection`. `any` is true or false, and the value of a metric has to be a number",
        ),
        (
            {"type": "simple", "type_params": {"measure": {"name": "last_issued_permit_cost", "fill_nulls_with": 0}}},
            "isn't valid. `fill_nulls_with` isn't available for `max_by`",
        ),
        (
            {
                "type": "simple",
                "type_params": {"measure": {"name": "fire_response_seconds_stddev", "fill_nulls_with": 0}},
            },
            "isn't valid. `fill_nulls_with` isn't available for `stddev`, as there's no standard deviation for fewer than two",
        ),
        (
            {
                "type": "cumulative",
                "type_params": {
                    "cumulative_type_params": {"metric": {"name": "last_issued_permit_cost"}, "period_agg": "average"}
                },
            },
            "isn't valid. `period_agg: average` isn't available for `max_by`",
        ),
        (
            {
                "type": "cumulative",
                "type_params": {
                    "fill_nulls_with": 0,
                    "cumulative_type_params": {"metric": {"name": "last_issued_permit_cost"}},
                },
            },
            "isn't valid. `fill_nulls_with` isn't available for `max_by`",
        ),
        # A simple metric ignores the metric of cumulative settings, which is a sum here.
        (
            {
                "type": "simple",
                "type_params": {
                    "measure": {"name": "last_issued_permit_cost", "fill_nulls_with": 0},
                    "cumulative_type_params": {"metric": {"name": "passed_inspections"}},
                },
            },
            "isn't valid. `fill_nulls_with` isn't available for `max_by`",
        ),
        (
            {
                "type": "simple",
                "type_params": {
                    "measure": {"name": "passed_inspections"},
                    "metric_aggregation_params": {"semantic_model": "building_permits", "agg": "count"},
                },
            },
            "can't use measure `passed_inspections`. Its `where` is for the rows of semantic model `dbi_inspection_lines`",
        ),
        (
            _own_max_by("building_permits", agg_params={}),
            "isn't valid. `max_by` needs an `order_by`",
        ),
        (
            _own_max_by("building_permits", agg_params={"order_by": " "}),
            "isn't valid. `max_by` needs an `order_by`",
        ),
        (_own_max_by("building_permits", where="is_issued = 1"), "isn't valid. `where` is only for measures"),
        (
            _own_max_by("building_permits", non_additive_dimension={"name": "filed_date"}),
            "isn't valid. `max_by` can't have a `non_additive_dimension`",
        ),
        (
            _own_max_by("businesses_scd2"),
            "isn't valid. `max_by` can't choose a row, as semantic model `businesses_scd2` has rows that",
        ),
        (_own_max_by("city_pulse_weekly_mf"), "isn't valid. `max_by` needs a primary or unique entity"),
    ),
)
def test_invalid_metric(
    sf_civic_manifest: PydanticSemanticManifest, metric: Mapping[str, object], message: str
) -> None:
    """A metric can't ignore a part of its settings, or return a row that isn't always the same one."""
    manifest = sf_civic_manifest.copy(deep=True)
    manifest.metrics.append(PydanticMetric.parse_obj({"name": "some_metric", **metric}))
    issues = EhatCompiler(manifest, SqlEngine.DUCKDB).validate().issues
    expected_text = f"Metric `some_metric` {message}"
    assert any(expected_text in issue.message for issue in issues if issue.level == "ERROR"), issues


def test_sum_boolean(sf_civic_manifest: PydanticSemanticManifest) -> None:
    """The error has the replacement for a measure and for a metric with its own aggregation."""
    manifest = json.loads(sf_civic_manifest.json())
    (calls,) = (model for model in manifest["semantic_models"] if model["name"] == "fire_ems_calls")
    calls["measures"].append({"name": "medic_calls", "agg": "sum_boolean", "expr": "unit_type = 'MEDIC'"})
    aggregation = {"semantic_model": "fire_ems_calls", "agg": "sum_boolean"}
    type_params = {"expr": "unit_type = 'ENGINE'", "metric_aggregation_params": aggregation}
    manifest["metrics"].append({"name": "engine_calls", "type": "simple", "type_params": type_params})
    (issue,) = EhatCompiler.from_manifest_json(json.dumps(manifest), SqlEngine.DUCKDB).validate().issues
    assert issue.level == "ERROR" and issue.detail is not None
    for text in (
        "`expr: CASE WHEN unit_type = 'MEDIC' THEN 1 ELSE 0 END`",
        "`agg: count` without an `expr` and with `where: unit_type = 'MEDIC'`",
        "`expr: CASE WHEN unit_type = 'ENGINE' THEN 1 ELSE 0 END`",
        """`agg: count` with `expr: "1"`, and a `filter` on dimensions that says the same as `unit_type = 'ENGINE'`""",
    ):
        assert text in issue.detail


def test_count_of_rows_in_metric(
    ddl_sql_client: SqlClient, sf_civic_engine: EhatEngine, sf_civic_manifest: PydanticSemanticManifest
) -> None:
    """A metric and a dimension with the same `count` and no `expr` return the same number."""
    manifest = _copy_with_dimension(
        sf_civic_manifest,
        "fire_ems_calls",
        {"name": "number_of_calls", "type": "categorical", "measure": "call_count", "entity": "tenant"},
        {"name": "call_count", "agg": "count", "create_metric": True},
    )
    # The expression of the measure is used for this one too, and not the column.
    aggregation = {"semantic_model": "fire_ems_calls", "agg": "sum"}
    type_params = {
        "measure": {"name": "call_count"},
        "expr": "response_time_seconds",
        "metric_aggregation_params": aggregation,
    }
    metric = {"name": "calls_as_sum", "type": "simple", "type_params": type_params}
    manifest.metrics.append(PydanticMetric.parse_obj(metric))
    type_params = {
        "measure": {"name": "fire_response_timed_count"},
        "metric_aggregation_params": {"semantic_model": "fire_ems_calls", "agg": "count"},
    }
    metric = {"name": "timed_calls", "type": "simple", "type_params": type_params}
    manifest.metrics.append(PydanticMetric.parse_obj(metric))
    compiler = EhatCompiler(manifest, SqlEngine.DUCKDB)
    sql = compiler.compile(("call_count", "calls_as_sum", "timed_calls"), ("tenant", "tenant__number_of_calls")).sql
    # The South has a call without a time.
    assert sorted(ddl_sql_client.query(sql).rows) == [("tenant_central", 2, 2, 2, 2), ("tenant_south", 4, 4, 4, 3)]


def test_measure_without_expr(
    ddl_sql_client: SqlClient, sf_civic_engine: EhatEngine, sf_civic_manifest: PydanticSemanticManifest
) -> None:
    """It's for the column with the name of the measure, and not of the dimension."""
    manifest = _copy_with_dimension(
        sf_civic_manifest,
        "fire_ems_calls",
        {"name": "slowest_response", "type": "categorical", "measure": "response_time_seconds", "entity": "tenant"},
        {"name": "response_time_seconds", "agg": "max"},
    )
    sql = EhatCompiler(manifest, SqlEngine.DUCKDB).compile((), ("tenant", "tenant__slowest_response")).sql
    rows = {tenant: value for tenant, value in ddl_sql_client.query(sql).rows}
    assert rows == {"tenant_south": 1000, "tenant_central": 240, "tenant_nw": None}


_MEDIAN_MINUTES = {
    "name": "median_response_minutes",
    "type": "categorical",
    "measure": "fire_response_minutes_p50",
    "entity": "tenant",
}
_MEDIAN_MINUTES_MEASURE = {
    "name": "fire_response_minutes_p50",
    "agg": "median",
    "expr": "CAST(response_time_seconds / 60 AS DECIMAL(10, 0))",
}


def test_median_of_decimals(
    ddl_sql_client: SqlClient, sf_civic_engine: EhatEngine, sf_civic_manifest: PydanticSemanticManifest
) -> None:
    """The calls in Central took 3 and 4 minutes. Without a cast, DuckDB returns 3 for a DECIMAL without decimals."""
    manifest = _copy_with_dimension(sf_civic_manifest, "fire_ems_calls", _MEDIAN_MINUTES, _MEDIAN_MINUTES_MEASURE)
    sql = EhatCompiler(manifest, SqlEngine.DUCKDB).compile((), ("tenant", "tenant__median_response_minutes")).sql
    rows = {tenant: value for tenant, value in ddl_sql_client.query(sql).rows}
    assert rows == {"tenant_south": 2, "tenant_central": 3.5, "tenant_nw": None}


def test_percentiles_in_redshift(sf_civic_manifest: PydanticSemanticManifest) -> None:
    """All percentiles in a SELECT have to be for the same values, so those of seconds and minutes are in two steps."""
    manifest = _copy_with_dimension(sf_civic_manifest, "fire_ems_calls", _MEDIAN_MINUTES, _MEDIAN_MINUTES_MEASURE)
    names = ("median_response_seconds", "p90_response_seconds", "median_response_minutes")
    sql = EhatCompiler(manifest, SqlEngine.REDSHIFT).compile((), tuple(f"tenant__{name}" for name in names)).sql
    assert sorted(select.count("PERCENTILE_CONT(") for select in sql.split("SELECT"))[-3:] == [0, 1, 2]


@pytest.mark.parametrize("expr", ("EXISTS(permit__dbi_inspection_lines WHERE is_failed = 1)", "EXISTS(permit__"))
def test_exists_in_definition(sf_civic_manifest: PydanticSemanticManifest, expr: str) -> None:
    """`EXISTS` is only for filters, and a dimension with a `measure` is the way to do this in a definition."""
    manifest = _copy_with_dimension(
        sf_civic_manifest, "building_permits", {"name": "some_value", "type": "categorical", "expr": expr}
    )
    with pytest.raises(EhatQueryError) as exception_info:
        EhatCompiler(manifest, SqlEngine.DUCKDB).compile(("permits_filed",))
    assert exception_info.value.code == "INVALID_MANIFEST"


def test_measures_of_dimensions_are_not_listed(
    sf_civic_engine: EhatEngine, sf_civic_manifest: PydanticSemanticManifest
) -> None:
    """Only a metric makes a measure queryable. The model with the parking meters has no date either."""
    metric_names = {metric.name for metric in sf_civic_engine.list_metrics()}
    assert "fire_response_timed" in metric_names
    assert metric_names.isdisjoint({"any_failed_inspection", "parking_meter_count", "fire_response_timed_count"})
    with pytest.raises(EhatQueryError):
        EhatCompiler(sf_civic_manifest, SqlEngine.DUCKDB).compile(("parking_meter_count",))
