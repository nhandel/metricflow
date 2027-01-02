from __future__ import annotations

import logging
from typing import Mapping

import pytest
from ehat_semantics.errors.error_classes import UnsupportedEngineFeatureError
from ehat_semantics.model.semantic_manifest_lookup import SemanticManifestLookup
from sqlalchemy import create_engine

from ehat.compiler import EhatCompiler
from ehat.engine.ehat_engine import EhatEngine, EhatQueryRequest
from ehat.protocols.sql_client import SqlEngine
from ehat.sql.render.big_query import BigQuerySqlPlanRenderer
from ehat.sql.render.clickhouse import ClickHouseSqlPlanRenderer
from ehat.sql.render.databricks import DatabricksSqlPlanRenderer
from ehat.sql.render.duckdb_renderer import DuckDbSqlPlanRenderer
from ehat.sql.render.postgres import PostgresSQLSqlPlanRenderer
from ehat.sql.render.redshift import RedshiftSqlPlanRenderer
from ehat.sql.render.snowflake import SnowflakeSqlPlanRenderer
from ehat.sql.render.sql_plan_renderer import SqlPlanRenderer
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from tests_ehat.fixtures.sql_clients.sqlalchemy_client import SqlAlchemyBasedSqlClient
from tests_ehat.sf_civic.conftest import refused_metrics
from tests_ehat.sf_civic.expected_results import SF_CIVIC_DIRECTORY, ExpectedResult, load_expected_results

logger = logging.getLogger(__name__)

_RENDERERS: Mapping[SqlEngine, SqlPlanRenderer] = {
    SqlEngine.BIGQUERY: BigQuerySqlPlanRenderer(),
    SqlEngine.CLICKHOUSE: ClickHouseSqlPlanRenderer(),
    SqlEngine.DATABRICKS: DatabricksSqlPlanRenderer(),
    SqlEngine.DUCKDB: DuckDbSqlPlanRenderer(),
    SqlEngine.POSTGRES: PostgresSQLSqlPlanRenderer(),
    SqlEngine.REDSHIFT: RedshiftSqlPlanRenderer(),
    SqlEngine.SNOWFLAKE: SnowflakeSqlPlanRenderer(),
}


@pytest.mark.duckdb_only
def test_definitions_are_valid() -> None:
    """For example, each name with several join paths has a decision in `examples/sf_civic/default_paths.yml`."""
    manifest_json = (SF_CIVIC_DIRECTORY / "semantic_manifest.json").read_text()
    result = EhatCompiler.from_manifest_json(manifest_json, SqlEngine.DUCKDB).validate()
    assert [issue.message for issue in result.issues if issue.level == "ERROR"] == []


@pytest.fixture(scope="module", params=tuple(SqlEngine), ids=lambda sql_engine: sql_engine.value)
def sql_engine(request: pytest.FixtureRequest) -> SqlEngine:  # noqa: D103
    return request.param


@pytest.fixture(scope="module")
def engine(sf_civic_manifest: PydanticSemanticManifest, sql_engine: SqlEngine) -> EhatEngine:
    """An engine that can only compile queries, for any SQL engine."""
    # Nothing is run, so the connection doesn't have to match the SQL dialect.
    connection = create_engine("duckdb://")
    return EhatEngine(
        semantic_manifest_lookup=SemanticManifestLookup(sf_civic_manifest),
        sql_client=SqlAlchemyBasedSqlClient(
            engine=connection,
            sql_engine_type=sql_engine,
            sql_plan_renderer=_RENDERERS[sql_engine],
            dry_run_engine=connection,
        ),
    )


@pytest.mark.parametrize("case", load_expected_results(), ids=lambda case: case.name)
@pytest.mark.duckdb_only
def test_case_compiles(
    sf_civic_manifest: PydanticSemanticManifest, engine: EhatEngine, sql_engine: SqlEngine, case: ExpectedResult
) -> None:
    """The cases also compile for the engines that most pull requests aren't tested on.

    The tests of each engine check the rows. This is here so that CI counts the lines that are only for one engine.
    """
    if refused_metrics(sql_engine) & frozenset(case.metrics or ()):
        with pytest.raises(UnsupportedEngineFeatureError):
            engine.explain(case.create_request())
        return
    engine.explain(case.create_request())


@pytest.mark.duckdb_only
def test_everything_compiles(
    sf_civic_manifest: PydanticSemanticManifest, engine: EhatEngine, sql_engine: SqlEngine
) -> None:
    """Every metric and saved query compiles for every engine, except percentiles the engine doesn't have."""
    refused = set()
    for metric in sf_civic_manifest.metrics:
        try:
            engine.explain(EhatQueryRequest.create(metric_names=(metric.name,), group_by_names=("metric_time",)))
        except UnsupportedEngineFeatureError:
            refused.add(metric.name)
    refused_saved_queries = set()
    for saved_query in sf_civic_manifest.saved_queries:
        try:
            engine.explain(EhatQueryRequest.create(saved_query_name=saved_query.name))
        except UnsupportedEngineFeatureError:
            refused_saved_queries.add(saved_query.name)

    expected_refused = refused_metrics(sql_engine)
    assert refused == expected_refused
    assert refused_saved_queries == {
        saved_query.name
        for saved_query in sf_civic_manifest.saved_queries
        if expected_refused & set(saved_query.query_params.metrics)
    }
