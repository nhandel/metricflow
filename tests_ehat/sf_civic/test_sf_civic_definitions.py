"""Check that ehat uses every word of a definition, or that it's an error that says what to write instead."""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, Mapping, Sequence, Tuple

import pytest
import yaml

from ehat.compiler import EhatCompiler
from ehat.compiler_models import EhatQueryError
from ehat.engine.ehat_engine import EhatEngine
from ehat.protocols.sql_client import SqlClient, SqlEngine
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.transformations.semantic_manifest_transformer import PydanticSemanticManifestTransformer
from tests_ehat.sf_civic.expected_results import SF_CIVIC_DIRECTORY

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.duckdb_only


def _compiler_with_metric(manifest: PydanticSemanticManifest, metric: Mapping[str, object]) -> EhatCompiler:
    """Return the compiler for the definitions in JSON, with one more metric."""
    fields = json.loads(manifest.json())
    fields["metrics"].append({"name": "some_metric", **metric})
    return EhatCompiler.from_manifest_json(json.dumps(fields), SqlEngine.DUCKDB)


def _get_error(manifest: PydanticSemanticManifest, metric: Mapping[str, object]) -> str:
    """Return the only error, which also has to stop a query."""
    compiler = _compiler_with_metric(manifest, metric)
    (issue,) = (issue for issue in compiler.validate().issues if issue.level == "ERROR")
    with pytest.raises(EhatQueryError) as exception_info:
        compiler.compile(("eviction_notices",))
    assert exception_info.value.code == "INVALID_MANIFEST"
    return issue.detail or issue.message


def _query(
    sql_client: SqlClient, manifest: PydanticSemanticManifest, metric: Mapping[str, object]
) -> Sequence[Tuple[object, ...]]:
    sql = _compiler_with_metric(manifest, metric).compile(("some_metric",)).sql
    return [tuple(row) for row in sql_client.query(sql).rows]


def test_misspelled_filter(
    ddl_sql_client: SqlClient, sf_civic_engine: EhatEngine, sf_civic_manifest: PydanticSemanticManifest
) -> None:
    """One of the two evictions was in the South. Without the filter, it's all of them."""
    south = "{{ Dimension('eviction__tenant_id') }} = 'tenant_south'"

    def create_metric(field_name: str) -> Mapping[str, object]:
        numerator = {"name": "eviction_notices", "alias": "south", field_name: south}
        return {"type": "ratio", "type_params": {"numerator": numerator, "denominator": {"name": "eviction_notices"}}}

    error = _get_error(sf_civic_manifest, create_metric("fliter"))
    assert error == "metric `some_metric`, numerator `eviction_notices`: unknown field `fliter`. Did you mean `filter`?"
    suggested_name = error.split("Did you mean `")[1].split("`")[0]
    assert _query(ddl_sql_client, sf_civic_manifest, create_metric(suggested_name)) == [(0.5,)]


def test_measure_and_expr(
    ddl_sql_client: SqlClient, sf_civic_engine: EhatEngine, sf_civic_manifest: PydanticSemanticManifest
) -> None:
    """The calls took 60 + 120 + 180 + 240 + 1000 seconds. There are six, as one has no time."""
    type_params: Dict[str, Any] = {  # type: ignore[misc]
        "measure": {"name": "fire_response_seconds_sum"},
        "expr": "1",
    }
    error = _get_error(sf_civic_manifest, {"type": "simple", "type_params": type_params})
    assert error.startswith("Metric `some_metric` has two definitions, which differ in `expr`.")
    # The error has the YAML for each of them.
    results = [
        _query(ddl_sql_client, sf_civic_manifest, {"type": "simple", **yaml.safe_load(suggestion)})
        for suggestion in error.split("\n\n")[1::2]
    ]
    assert results == [[(1600,)], [(6,)]]


def test_measure_with_where_and_own_count(
    ddl_sql_client: SqlClient, sf_civic_engine: EhatEngine, sf_civic_manifest: PydanticSemanticManifest
) -> None:
    """Two of the six inspections passed, and the `where` is only in the measure."""
    own_count = {"semantic_model": "dbi_inspection_lines", "agg": "count"}
    type_params = {"measure": {"name": "passed_inspections"}, "metric_aggregation_params": own_count, "expr": "1"}
    error = _get_error(sf_civic_manifest, {"type": "simple", "type_params": type_params})
    assert error.startswith("Metric `some_metric` has two definitions, which differ in `where`.")
    results = [
        _query(ddl_sql_client, sf_civic_manifest, {"type": "simple", **yaml.safe_load(suggestion)})
        for suggestion in error.split("\n\n")[1::2]
    ]
    assert results == [[(2,)], [(6,)]]


def test_unknown_field_of_dimensions(sf_civic_manifest: PydanticSemanticManifest) -> None:
    """Dimensions can't have a `filter`, also if they're calculated from a measure or from metrics."""
    fields = json.loads(sf_civic_manifest.json())
    (top_level_dimension,) = (item for item in fields["dimensions"] if item["name"] == "building_activity")
    (dimension,) = (
        item
        for semantic_model in fields["semantic_models"]
        for item in semantic_model["dimensions"]
        if item["name"] == "number_of_parking_meters"
    )
    for item in (top_level_dimension, dimension):
        item["filter"] = "{{ Dimension('permit__permit_status') }} = 'issued'"
    (issue,) = EhatCompiler.from_manifest_json(json.dumps(fields), SqlEngine.DUCKDB).validate().issues
    assert issue.detail is not None
    messages = issue.detail.splitlines()
    assert len(messages) == 2
    assert "dimension `number_of_parking_meters`: unknown field `filter`. " in messages[0]
    assert "dimension `building_activity`: unknown field `filter`. " in messages[1]


def test_measure_and_same_count(
    ddl_sql_client: SqlClient, sf_civic_engine: EhatEngine, sf_civic_manifest: PydanticSemanticManifest
) -> None:
    """A metric that repeats its measure is fine. Three of the four cases are resolved."""
    type_params = {
        "measure": {"name": "cases_311_resolved_with_hours_count"},
        "metric_aggregation_params": {"semantic_model": "cases_311", "agg": "count"},
        "expr": "resolution_hours",
    }
    assert _query(ddl_sql_client, sf_civic_manifest, {"type": "simple", "type_params": type_params}) == [(3,)]


_EVICTIONS = {"metric_aggregation_params": {"semantic_model": "evictions", "agg": "count"}, "expr": "eviction_id"}
_RATIO = {"numerator": {"name": "eviction_notices"}, "denominator": {"name": "traffic_crashes"}}


@pytest.mark.parametrize(
    "metric, message",
    (
        (
            {"type": "ratio", "type_params": {**_RATIO, "window": "7 days"}},
            "Metric `some_metric` is a ratio metric, which doesn't use `window`. Remove it.",
        ),
        (
            {"type": "cumulative", "type_params": {"measure": {"name": "eviction_notice_count"}, "expr": "1"}},
            "Metric `some_metric` is a cumulative metric, which doesn't use `expr`. Remove it.",
        ),
        (
            {"type": "simple", "type_params": {**_EVICTIONS, "offset_window": "1 month"}},
            "metric `some_metric`, `type_params`: unknown field `offset_window`. Did you mean `window`?",
        ),
        (
            {"type": "simple", "type_params": {"expr": "eviction_id"}},
            "Metric `some_metric` is a simple metric, and it doesn't say what to calculate.",
        ),
        (
            {
                "type": "simple",
                "type_params": {
                    **_EVICTIONS,
                    "metric_aggregation_params": {"semantic_model": "eviction", "agg": "count"},
                },
            },
            "Metric `some_metric` uses the semantic model `eviction`, which doesn't exist. Did you mean `evictions`?",
        ),
        (
            {"type": "simple", "type_params": _EVICTIONS, "time_granularity": "fortnight"},
            "Metric `some_metric` has `time_granularity: fortnight`, which isn't a standard time granularity. Use one of: ",
        ),
        (
            {
                "type": "simple",
                "type_params": {"measure": {"name": "eviction_notice_count"}},
                "time_granularity": "hour",
            },
            "Metric `some_metric` has `time_granularity: hour`, but it only has one date for each day. Use `day` or a longer",
        ),
        (
            {"type": "derived", "type_params": {"expr": "some_metric + 1", "metrics": [{"name": "some_metric"}]}},
            "Metric `some_metric` is calculated from itself: `some_metric` uses `some_metric`. Remove one of these links.",
        ),
        (
            {
                "type": "simple",
                "type_params": {
                    "metric_aggregation_params": {"semantic_model": "fire_ems_calls", "agg": "percentile"},
                    "expr": "response_time_seconds",
                },
            },
            "Metric 'some_metric' uses a PERCENTILE aggregation, which requires agg_params.percentile to be provided.",
        ),
        (
            {"type": "simple", "type_params": {**_EVICTIONS, "expr": None}},
            "Metric 'some_metric' uses a COUNT aggregation, which requires an expr to be provided.",
        ),
        (
            {
                "type": "cumulative",
                "type_params": {
                    "measure": {"name": "eviction_notice_count"},
                    "cumulative_type_params": {"metric": {"name": "traffic_crashes"}, "window": "7 days"},
                },
            },
            "Metric `some_metric` has two different inputs: `measure`, which is `eviction_notice_count`, and ",
        ),
    ),
)
def test_unused_or_unknown(  # noqa: D103
    sf_civic_manifest: PydanticSemanticManifest, metric: Mapping[str, object], message: str
) -> None:
    assert _get_error(sf_civic_manifest, metric).startswith(message)


def test_repeated_key(sf_civic_manifest: PydanticSemanticManifest) -> None:
    """JSON allows it, and Python would use the last one."""
    raw_json = sf_civic_manifest.json().replace('"expr": "eviction_id"', '"expr": "1", "expr": "eviction_id"', 1)
    (issue,) = EhatCompiler.from_manifest_json(raw_json, SqlEngine.DUCKDB).validate().issues
    assert (issue.level, issue.message) == ("ERROR", "The manifest can't be parsed")
    assert issue.detail is not None and "`expr` is there twice in `eviction" in issue.detail


def test_load_what_dbt_and_ehat_write(sf_civic_manifest: PydanticSemanticManifest) -> None:
    """Every field in the file from dbt is known. The transformations add fields, and those are known too."""
    dbt_json = (SF_CIVIC_DIRECTORY / "semantic_manifest.json").read_text()
    manifests = (
        PydanticSemanticManifest.parse_raw(dbt_json),
        PydanticSemanticManifestTransformer.transform(sf_civic_manifest),
    )
    for manifest in manifests:
        loaded_manifest = PydanticSemanticManifest.parse_raw(manifest.json())
        assert loaded_manifest == manifest
        issues = EhatCompiler.from_manifest_json(manifest.json(), SqlEngine.DUCKDB).validate().issues
        assert [issue for issue in issues if issue.level == "ERROR"] == []
    assert PydanticSemanticManifestTransformer.transform(loaded_manifest) == manifests[-1]
