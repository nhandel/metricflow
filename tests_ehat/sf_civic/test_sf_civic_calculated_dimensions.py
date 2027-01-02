"""Check the errors and lists for the dimensions in `calculated_dimensions.yml` and `top_level_dimensions.yml`."""
from __future__ import annotations

import datetime
import json
import logging
from pathlib import Path
from typing import Mapping, Optional, Sequence

import pytest
from ehat_semantics.naming.linkable_spec_name import StructuredLinkableSpecName

from ehat.compiler import EhatCompiler
from ehat.compiler_models import ChangedDates, EhatQueryError
from ehat.engine.ehat_engine import EhatEngine, EhatQueryRequest
from ehat.protocols.sql_client import SqlClient, SqlEngine
from ehat_semantic_interfaces.implementations.elements.dimension import PydanticDimension
from ehat_semantic_interfaces.implementations.elements.entity import PydanticEntity
from ehat_semantic_interfaces.implementations.elements.measure import PydanticMeasure
from ehat_semantic_interfaces.implementations.filters.where_filter import (
    PydanticWhereFilter,
    PydanticWhereFilterIntersection,
)
from ehat_semantic_interfaces.implementations.metric import PydanticMetric
from ehat_semantic_interfaces.implementations.saved_query import PydanticSavedQuery, PydanticSavedQueryQueryParams
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.implementations.semantic_model import PydanticSemanticModel
from ehat_semantic_interfaces.implementations.top_level_dimension import PydanticTopLevelDimension
from ehat_semantic_interfaces.parsing.dir_to_model import parse_yaml_files_to_semantic_manifest
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from ehat_semantic_interfaces.type_enums import DimensionType
from ehat_semantic_interfaces.validations.top_level_dimensions import TopLevelDimensionRule
from ehat_semantic_interfaces.validations.validator_helpers import ValidationIssueLevel
from tests_ehat.fixtures.manifest_fixtures import EhatEngineTestFixture
from tests_ehat.fixtures.sql_clients.ddl_sql_client import SqlClientWithDDLMethods

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.duckdb_only

_NAME = "permit__has_failed_inspection"
# It uses the one above, and the status in the permits.
_TOP_LEVEL_NAME = "permit__inspection_state"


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
        # It's the same for a top-level dimension.
        (("permit", _TOP_LEVEL_NAME), None),
        (("bart_od_hour", _TOP_LEVEL_NAME), _TOP_LEVEL_NAME),
        ((_TOP_LEVEL_NAME, "assembly_district__has_many_precincts"), "assembly_district__has_many_precincts"),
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
    manifest.dimensions = [
        *manifest.dimensions,
        PydanticTopLevelDimension(
            name="has_many_precincts",
            entity="assembly_district",
            type=DimensionType.CATEGORICAL,
            dimensions=["number_of_precincts"],
            expr="number_of_precincts > 100",
        ),
    ]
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
    for name, is_expected in (
        (_NAME, True),
        (_TOP_LEVEL_NAME, True),
        ("dbi_inspection__has_failed_inspection", False),
        ("dbi_inspection__inspection_state", False),
        ("dbi_complaint__inspection_state", False),
    ):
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
    "table_name, date_column, metric_name, is_in_group_by, full_rebuild_required",
    (
        # The permits of other months don't change, and neither do their states.
        ("fct_building_permits", "filed_date", "permits_filed", True, False),
        # A failed inspection changes the state of a permit from any month.
        ("fct_building_inspections", "appointment_date", "permits_filed", True, True),
        ("fct_building_inspections", "appointment_date", "failed_permits", False, True),
        # The status of a permit changes the state for inspections of any month.
        ("fct_building_permits", "filed_date", "dbi_inspection_lines_total", True, True),
    ),
)
def test_changed_rows_of_inputs(
    sf_civic_manifest: PydanticSemanticManifest,
    table_name: str,
    date_column: str,
    metric_name: str,
    is_in_group_by: bool,
    full_rebuild_required: bool,
) -> None:
    """A change in any table that an input is from is noticed, also if only the filter of a metric has the dimension."""
    manifest = sf_civic_manifest.copy(deep=True)
    (permits_filed,) = (metric for metric in manifest.metrics if metric.name == "permits_filed")
    filter_sql = f"{{{{ Dimension('{_TOP_LEVEL_NAME}') }}}} = 'failed'"
    manifest.metrics = [
        *manifest.metrics,
        permits_filed.copy(
            deep=True,
            update={
                "name": "failed_permits",
                "label": None,
                "filter": PydanticWhereFilterIntersection(
                    where_filters=[PydanticWhereFilter(where_sql_template=filter_sql)]
                ),
            },
        ),
    ]
    group_by = ["TimeDimension('metric_time', 'month')"]
    if is_in_group_by:
        group_by.append(f"Dimension('{_TOP_LEVEL_NAME}')")
    manifest.saved_queries.append(
        PydanticSavedQuery(
            name="by_month", query_params=PydanticSavedQueryQueryParams(metrics=[metric_name], group_by=group_by)
        )
    )
    compiler = EhatCompiler(manifest, SqlEngine.DUCKDB)
    schema_name = manifest.semantic_models[0].node_relation.schema_name
    changed_dates = ChangedDates(f"{schema_name}.{table_name}", date_column, ("2026-01-30",))
    result = compiler.map_affected_buckets("by_month", (changed_dates,))
    assert result.full_rebuild_required is full_rebuild_required
    if not full_rebuild_required:
        return
    (saved_query,) = (saved_query for saved_query in compiler.saved_queries() if saved_query.name == "by_month")
    assert saved_query.unsupported_reason is None
    compiled = compiler.compile((metric_name,), ("metric_time__month", *((_TOP_LEVEL_NAME,) if is_in_group_by else ())))
    assert f"{schema_name}.{table_name}" in {relation.relation for relation in compiled.referenced_relations}


def _create_offset_metric(name: str, input_name: str) -> PydanticMetric:
    return PydanticMetric.parse_obj(
        {
            "name": name,
            "type": "derived",
            "type_params": {
                "expr": "day_before",
                "metrics": [{"name": input_name, "alias": "day_before", "offset_window": "1 day"}],
            },
        }
    )


def test_filter_with_two_offsets(
    sf_civic_engine: EhatEngine, ddl_sql_client: SqlClientWithDDLMethods, sf_civic_manifest: PydanticSemanticManifest
) -> None:
    """The filter uses the calculated value, also if the dates are moved twice. Nothing has to be joined for that value."""
    manifest = sf_civic_manifest.copy(deep=True)
    top_level_dimension = {
        "name": "is_issued",
        "entity": "permit",
        "type": "categorical",
        "dimensions": ["permit_status"],
        "expr": "permit_status = 'issued'",
    }
    manifest.dimensions = [*manifest.dimensions, PydanticTopLevelDimension.parse_obj(top_level_dimension)]
    (permits_filed,) = (metric for metric in manifest.metrics if metric.name == "permits_filed")
    where_filter = PydanticWhereFilter(where_sql_template="{{ Dimension('permit__is_issued') }}")
    manifest.metrics = [
        *manifest.metrics,
        permits_filed.copy(
            deep=True,
            update={
                "name": "issued_permits",
                "label": None,
                "filter": PydanticWhereFilterIntersection(where_filters=[where_filter]),
            },
        ),
        _create_offset_metric("issued_permits_day_before", "issued_permits"),
        _create_offset_metric("issued_permits_2_days_before", "issued_permits_day_before"),
    ]
    result = (
        EhatEngineTestFixture.from_parameters(ddl_sql_client, manifest)
        .ehat_engine.query(
            EhatQueryRequest.create(
                metric_names=("issued_permits_2_days_before",), group_by_names=("metric_time__month",)
            )
        )
        .result_df
    )
    assert result is not None
    # The months of two days after they were filed: permit_0 in December, permit_1 and permit_2 in January, and permit_4 in
    # February. permit_3 is from February too, but it isn't issued.
    expected_rows = {
        (datetime.datetime(year, month, 1), count) for year, month, count in ((2025, 12, 1), (2026, 1, 2), (2026, 2, 1))
    }
    assert {tuple(row) for row in result.rows} == expected_rows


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


def test_yaml_of_top_level_dimensions(sf_civic_manifest: PydanticSemanticManifest) -> None:
    """The file in the example is what ehat reads, and the manifest for the tests has the same definitions."""
    path = Path(__file__).resolve().parents[2] / "examples" / "sf_civic" / "top_level_dimensions.yml"
    result = parse_yaml_files_to_semantic_manifest(
        [
            YamlConfigFile(filepath=str(path), contents=path.read_text()),
            YamlConfigFile(filepath="project.yml", contents="project_configuration: {time_spines: []}"),
        ]
    )
    assert not result.issues.has_blocking_issues
    dimensions = {dimension.name: dimension for dimension in sf_civic_manifest.dimensions}
    assert len(dimensions) > 0
    assert {
        dimension.name: dimension.copy(update={"metadata": None}) for dimension in result.semantic_manifest.dimensions
    } == dimensions


@pytest.mark.parametrize(
    "settings, message",
    (
        ({"entity": "pier"}, "There is no entity `pier`. Use one of these: "),
        ({"entity": "complaint"}, "`complaint` is a role. Use the entity `dbi_complaint`"),
        ({"name": "proposed_use"}, "`permit__proposed_use` has more than one definition"),
        ({"name": "inspection_state"}, "`permit__inspection_state` has more than one top-level definition"),
        ({"name": "neighborhood"}, "`permit__neighborhood` can already be the key of `neighborhood`"),
        ({"type": "time"}, "It can't have `type: time` yet"),
        ({"dimensions": []}, "List the dimensions that its `expr` uses"),
        ({"dimensions": ["permit_status", "permit_status"]}, "`permit_status` is more than once"),
        ({"dimensions": ["inspection_state"]}, "`inspection_state` is also a top-level dimension"),
        ({"dimensions": ["inspection_code"]}, "`inspection_code` isn't a dimension of `permit`"),
        ({"dimensions": ["proposed_use"]}, "`proposed_use` isn't clear"),
        ({"dimensions": ["filed_date"]}, "`filed_date` is a time"),
        ({"dimensions": ["user"]}, "`user` can't be an input"),
        ({"dimensions": ["current_state"]}, "Add it to its `entities`"),
        ({"expr": "{{ Dimension('permit_status') }}"}, "It can't have a template"),
        ({"expr": "permit_status = 'it\\'s'"}, "Write `''` for a quote"),
        ({"expr": "permit_status = 'filed"}, "It isn't valid SQL for one value"),
        ({"expr": "CASE WHEN permit_status"}, "It isn't valid SQL for one value"),
        ({"expr": "permit_status -- the status"}, "It can't have a comment"),
        ({"expr": "EXISTS(permit__dbi_inspection_lines WHERE is_failed = 1)"}, "It can't have a subquery"),
        ({"expr": "(SELECT MAX(permit_status) FROM permits)"}, "It can't have a subquery"),
        ({"expr": "MAX(permit_status) OVER ()"}, "It can't have a window function"),
        ({"expr": "MAX(permit_status)"}, "It can't have an aggregation"),
        ({"expr": "unnest([permit_status])"}, "It can't have a function that returns many rows"),
        ({"expr": "[permit_status].unnest()"}, "It can't have a function that returns many rows"),
        ({"expr": "COLUMNS('permit_status')"}, "It can't have `COLUMNS` or `IDENTIFIER`"),
        ({"expr": '"permit_status"'}, "It can't have a name in quotes"),
        ({"expr": "permits.permit_status"}, "It can't have a name with a `.`"),
        ({"expr": "LEFT(permit_type_desc, 1)"}, "`permit_type_desc` isn't one of its `dimensions`"),
        ({"expr": "permit_status = ?"}, "`?` isn't one of its `dimensions`"),
        # These are fine.
        ({"expr": "array_to_string(flatten([[permit_status], ['x']]), ',')"}, None),
        ({"expr": "LEFT(CAST(permit_status AS VARCHAR), 1)::text IS DISTINCT FROM 'f'"}, None),
        ({"expr": "permit_status SIMILAR TO 'f%'"}, None),
        # The unit of a date isn't a column. Some warehouses have it first, and some have it last.
        ({"expr": "DATEDIFF(month, CAST(permit_status AS DATE), CURRENT_DATE)"}, None),
        ({"expr": "DATE_TRUNC(CAST(permit_status AS DATE), MONTH)"}, None),
        ({"expr": "CONCAT(permit_status, month)"}, "`month` isn't one of its `dimensions`"),
    ),
)
def test_invalid_top_level_dimension(
    sf_civic_manifest: PydanticSemanticManifest, settings: Mapping[str, object], message: Optional[str]
) -> None:
    """The message says what to change, and nothing else is wrong."""
    manifest = _copy_with_dimension(
        sf_civic_manifest,
        "dbi_inspection_lines",
        {"name": "proposed_use", "type": "categorical", "measure": "last_proposed_use", "entity": "permit"},
        {"name": "last_proposed_use", "agg": "max", "expr": "proposed_use"},
    )
    # Each row is a permit, but no column says which one.
    (permits,) = (model for model in manifest.semantic_models if model.name == "building_permits")
    archive = {"name": "current_state", "type": "categorical"}
    manifest.semantic_models = [
        *manifest.semantic_models,
        permits.copy(
            deep=True,
            update={
                "name": "archive",
                "primary_entity": "permit",
                "entities": [],
                "measures": [],
                "dimensions": [PydanticDimension.parse_obj(archive)],
            },
        ),
    ]
    (inspections,) = (model for model in manifest.semantic_models if model.name == "dbi_violations")
    (complaint,) = (entity for entity in inspections.entities if entity.name == "dbi_complaint")
    complaint.role = "complaint"
    definition = {
        "name": "some_value",
        "entity": "permit",
        "type": "categorical",
        "dimensions": ["permit_status"],
        "expr": "permit_status",
        **settings,
    }
    manifest.dimensions = [*manifest.dimensions, PydanticTopLevelDimension.parse_obj(definition)]
    issues = TopLevelDimensionRule.validate_manifest(manifest)
    messages = [issue.message for issue in issues if issue.level is ValidationIssueLevel.ERROR]
    if message is None:
        assert messages == []
        return
    start = f"The dimension `{definition['name']}` isn't valid. "
    assert any(text.startswith(start) and message in text for text in messages), messages


@pytest.mark.parametrize(
    "settings, message",
    (
        ({"metrics": ["permit_cost"]}, "There is no metric `permit_cost`."),
        ({"metrics": ["area_sq_miles"]}, "It's a dimension, so list it in `dimensions`."),
        ({"dimensions": ["permits_filed"]}, "`permits_filed` is a metric and not a dimension of `neighborhood`."),
        ({"dimensions": ["permits_filed"], "metrics": ["permits_filed"]}, "is in `dimensions` and in `metrics`"),
        ({"metrics": ["permits_filed", "permits_filed"]}, "`permits_filed` is more than once in `metrics`"),
        ({"metrics": ["mtd_parking_revenue_usd"]}, "as it is a cumulative metric, which needs a date"),
        ({"metrics": ["permit_30d_conversions_same_geo"]}, "as it is a conversion metric, which needs a date"),
        ({"metrics": ["parking_revenue_prev_month"]}, "as it uses `parking_revenue_usd` with an `offset_window`"),
        ({"metrics": ["parking_revenue_month_start"]}, "as it uses `parking_revenue_usd` with an `offset_to_grain`"),
        # The area is a total of all days.
        ({"metrics": ["crashes_per_sq_mile"]}, "`crashes_per_sq_mile` uses `neighborhood_area_sq_miles`."),
        ({"metrics": ["edge_event_count"]}, "There is no path from `edge_event_count` to `neighborhood` in 3 joins."),
        (
            {"metrics": ["bart_hourly_selected_pair_trips"]},
            "`bart_hourly_selected_pair_trips` has no default path to `neighborhood`",
        ),
        (
            {"metrics": ["filtered_permits"]},
            "Its value depends on itself: `neighborhood__some_value` uses `filtered_permits`, which uses "
            "`neighborhood__some_value`.",
        ),
        ({"metrics": ["neighborhood"]}, "The metric `neighborhood` has the name of the entity."),
        # Another rule has the error for a filter that can't be read.
        ({"metrics": ["unreadable_permits"]}, None),
        # This one has a metric in its filter.
        ({"metrics": ["high_volume_geo_crashes"]}, None),
    ),
)
def test_invalid_metric_of_top_level_dimension(
    sf_civic_manifest: PydanticSemanticManifest, settings: Mapping[str, Sequence[str]], message: Optional[str]
) -> None:
    """The metric has to have one value for each neighborhood, without a date."""
    manifest = sf_civic_manifest.copy(deep=True)
    (permits_filed,) = (metric for metric in manifest.metrics if metric.name == "permits_filed")
    metric_filter = PydanticWhereFilterIntersection(
        where_filters=[
            PydanticWhereFilter(where_sql_template="{{ Dimension('geo__neighborhood__some_value') }} IS NULL")
        ]
    )
    unreadable_filter = PydanticWhereFilterIntersection(
        where_filters=[PydanticWhereFilter(where_sql_template="{{ Dimension( }}")]
    )
    manifest.metrics = [
        *manifest.metrics,
        permits_filed.copy(deep=True, update={"name": "filtered_permits", "label": None, "filter": metric_filter}),
        permits_filed.copy(deep=True, update={"name": "neighborhood", "label": None}),
        permits_filed.copy(
            deep=True, update={"name": "unreadable_permits", "label": None, "filter": unreadable_filter}
        ),
    ]
    definition = {
        "name": "some_value",
        "entity": "neighborhood",
        "type": "categorical",
        "expr": next(iter(settings.values()))[0],
        **settings,
    }
    manifest.dimensions = [*manifest.dimensions, PydanticTopLevelDimension.parse_obj(definition)]
    messages = [
        issue.message
        for issue in TopLevelDimensionRule.validate_manifest(manifest)
        if issue.level is ValidationIssueLevel.ERROR
    ]
    if message is None:
        assert messages == []
        return
    assert any(message in text for text in messages), messages


def test_missing_default_path_of_metric(sf_civic_manifest: PydanticSemanticManifest) -> None:
    """If a permit has no default way to its neighborhood, the error is about the permits and not about their issuances."""
    manifest = sf_civic_manifest.copy(deep=True)
    models = {model.name: model for model in manifest.semantic_models}
    (geo,) = (entity for entity in models["building_permits"].entities if entity.name == "geo")
    geo.default_path_to = [name for name in geo.default_path_to if name != "neighborhood"]
    models["building_permits"].no_default_path_to = ["neighborhood"]
    (permits_filed,) = (metric for metric in manifest.metrics if metric.name == "permits_filed")
    issuances = permits_filed.copy(deep=True, update={"name": "issuances", "label": None})
    assert issuances.type_params.metric_aggregation_params is not None
    issuances.type_params.metric_aggregation_params.semantic_model = "permit_issuance_events"
    manifest.metrics = [*manifest.metrics, issuances]
    definition = {
        "name": "some_value",
        "entity": "neighborhood",
        "type": "categorical",
        "metrics": ["issuances"],
        "expr": "issuances",
    }
    manifest.dimensions = [PydanticTopLevelDimension.parse_obj(definition)]
    messages = [issue.message for issue in TopLevelDimensionRule.validate_manifest(manifest)]
    assert messages == [
        "The dimension `some_value` isn't valid. `issuances` has no default path to `neighborhood`. These entities lead to it. In "
        "semantic model `permit_issuance_events`: `parcel`, `permit` (default). After `permit`: `geo`, `parcel`, with "
        "`no_default_path_to` in `building_permits`. It needs one default path with at most 3 joins. Set it with "
        "`default_path_to` in a semantic model, or with `default_paths` in the metric."
    ]


@pytest.mark.parametrize(
    "table_name, date_column, metric_name, full_rebuild_required",
    (
        # A crash doesn't change the cost of the permits in its neighborhood.
        ("fct_traffic_crashes", "collision_date", "traffic_crashes", False),
        ("fct_building_permits", "filed_date", "traffic_crashes", True),
        ("fct_building_permits", "filed_date", "permits_filed", True),
    ),
)
def test_changed_rows_of_metric(
    sf_civic_manifest: PydanticSemanticManifest,
    table_name: str,
    date_column: str,
    metric_name: str,
    full_rebuild_required: bool,
) -> None:
    """A new permit can move the crashes and permits of any month to another group."""
    manifest = sf_civic_manifest.copy(deep=True)
    group_by = ["TimeDimension('metric_time', 'month')", "Dimension('geo__neighborhood__building_activity')"]
    manifest.saved_queries.append(
        PydanticSavedQuery(
            name="by_month", query_params=PydanticSavedQueryQueryParams(metrics=[metric_name], group_by=group_by)
        )
    )
    schema_name = manifest.semantic_models[0].node_relation.schema_name
    changed_dates = ChangedDates(f"{schema_name}.{table_name}", date_column, ("2026-01-30",))
    result = EhatCompiler(manifest, SqlEngine.DUCKDB).map_affected_buckets("by_month", (changed_dates,))
    assert result.full_rebuild_required is full_rebuild_required


def test_table_of_an_input_adds_no_rows(
    ddl_sql_client: SqlClient, sf_civic_engine: EhatEngine, sf_civic_manifest: PydanticSemanticManifest
) -> None:
    """Without a metric, only the areas with a parking meter are listed. The Marina has none, and is in the other table."""
    manifest = sf_civic_manifest.copy(deep=True)
    (meters,) = (model for model in manifest.semantic_models if model.name == "parking_meters")
    (neighborhoods,) = (model for model in manifest.semantic_models if model.name == "neighborhoods")
    manifest.semantic_models = [
        *manifest.semantic_models,
        *(
            PydanticSemanticModel.parse_obj(
                {
                    "name": f"areas_of_{model.name}",
                    "node_relation": model.node_relation.dict(),
                    "primary_entity": primary_entity,
                    "entities": [{"name": "metered_area", "type": entity_type, "expr": "neighborhood_id"}],
                    "dimensions": [{"name": dimension_name, "type": "categorical"}],
                }
            )
            for model, primary_entity, entity_type, dimension_name in (
                (meters, None, "primary", "meter_vendor"),
                (neighborhoods, "area_row", "unique", "neighborhood_name"),
            )
        ),
    ]
    definition = {
        "name": "label",
        "entity": "metered_area",
        "type": "categorical",
        "dimensions": ["neighborhood_name", "meter_vendor"],
        "expr": "CONCAT(neighborhood_name, ': ', meter_vendor)",
    }
    manifest.dimensions = [*manifest.dimensions, PydanticTopLevelDimension.parse_obj(definition)]
    sql = EhatCompiler(manifest, SqlEngine.DUCKDB).compile((), ("metered_area", "metered_area__label")).sql
    assert sorted(ddl_sql_client.query(sql).rows) == [("castro", "Castro: IPS"), ("mission", "Mission: MacKay")]


def test_entity_with_the_name_of_a_function(
    ddl_sql_client: SqlClient, sf_civic_engine: EhatEngine, sf_civic_manifest: PydanticSemanticManifest
) -> None:
    """The label has the date of today, and not the tenant from the entity `current_date`."""
    manifest = sf_civic_manifest.copy(deep=True)
    (permits,) = (model for model in manifest.semantic_models if model.name == "building_permits")
    entity = {"name": "current_date", "type": "foreign", "expr": "tenant_id"}
    permits.entities = [*permits.entities, PydanticEntity.parse_obj(entity)]
    definition = {
        "name": "label",
        "entity": "permit",
        "type": "categorical",
        "dimensions": ["permit_status"],
        "expr": "CONCAT(permit_status, ' ', CAST(CURRENT_DATE AS VARCHAR))",
    }
    manifest.dimensions = [*manifest.dimensions, PydanticTopLevelDimension.parse_obj(definition)]
    sql = EhatCompiler(manifest, SqlEngine.DUCKDB).compile(("permits_filed",), ("current_date", "permit__label")).sql
    ((today,),) = ddl_sql_client.query("SELECT CAST(CURRENT_DATE AS VARCHAR)").rows
    assert sorted(ddl_sql_client.query(sql).rows) == [
        ("tenant_central", f"filed {today}", 1),
        ("tenant_central", f"issued {today}", 1),
        ("tenant_south", f"issued {today}", 3),
    ]


def test_measures_of_dimensions_are_not_listed(
    sf_civic_engine: EhatEngine, sf_civic_manifest: PydanticSemanticManifest
) -> None:
    """Only a metric makes a measure queryable. The model with the parking meters has no date either."""
    metric_names = {metric.name for metric in sf_civic_engine.list_metrics()}
    assert "fire_response_timed" in metric_names
    assert metric_names.isdisjoint({"any_failed_inspection", "parking_meter_count", "fire_response_timed_count"})
    with pytest.raises(EhatQueryError):
        EhatCompiler(sf_civic_manifest, SqlEngine.DUCKDB).compile(("parking_meter_count",))
