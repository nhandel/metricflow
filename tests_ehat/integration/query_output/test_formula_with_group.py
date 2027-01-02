"""Derived metrics with a group-by item in the formula, e.g. to only count from a date."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import pytest

from ehat.engine.ehat_engine import EhatEngine, EhatQueryRequest
from ehat.protocols.sql_client import SqlClient
from ehat.sql.optimizer.optimization_levels import SqlOptimizationLevel
from ehat_semantic_interfaces.implementations.metric import (
    PydanticMetric,
    PydanticMetricInput,
    PydanticMetricTypeParams,
)
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.type_enums import MetricType
from tests_ehat.fixtures.manifest_fixtures import EhatEngineTestFixture

logger = logging.getLogger(__name__)

_FIRST_DAY = "2019-12-20"


def _rows(
    engine: EhatEngine, metric_names: Sequence[str], level: SqlOptimizationLevel
) -> tuple[dict[str, Sequence[object]], str]:
    """Return the values for each day, and the SQL."""
    request = EhatQueryRequest.create(
        metric_names=metric_names, group_by_names=("metric_time__day",), sql_optimization_level=level
    )
    table = engine.query(request).result_df
    if table is None or not table.rows:
        pytest.fail("No rows")
    return {str(row[0])[:10]: row[1:] for row in table.rows}, engine.explain(request).sql_statement.sql


@pytest.mark.parametrize("level", (SqlOptimizationLevel.O0, SqlOptimizationLevel.O5), ids=lambda level: level.value)
@pytest.mark.parametrize("input_names", (("bookings",), ("bookings", "views")), ids=("one_table", "two_tables"))
def test_formula_with_day(
    sql_client: SqlClient,
    create_source_tables: None,
    simple_semantic_manifest: PydanticSemanticManifest,
    input_names: Sequence[str],
    level: SqlOptimizationLevel,
) -> None:
    """The day is a calculated column. BigQuery only accepts it in a formula if that is outside of the GROUP BY."""
    metric = PydanticMetric(
        name="count_from_first_day",
        type=MetricType.DERIVED,
        type_params=PydanticMetricTypeParams(
            expr=f"CASE WHEN metric_time__day >= '{_FIRST_DAY}' THEN {' + '.join(input_names)} ELSE 0 END",
            metrics=[PydanticMetricInput(name=name) for name in input_names],
        ),
    )
    manifest = simple_semantic_manifest.copy(update={"metrics": [*simple_semantic_manifest.metrics, metric]})
    engine = EhatEngineTestFixture.from_parameters(sql_client, manifest).ehat_engine

    inputs, _ = _rows(engine, input_names, SqlOptimizationLevel.O0)
    expected = {
        day: (0 if day < _FIRST_DAY else None if None in values else sum(int(str(value)) for value in values),)
        for day, values in inputs.items()
    }
    actual, sql = _rows(engine, ("count_from_first_day",), level)
    if {day: tuple(values) for day, values in actual.items()} != expected:
        pytest.fail(f"Expected {expected}, got {actual} from:\n{sql}")
    if len({values for values in expected.values()}) < 3:
        pytest.fail(f"Expected days before and after {_FIRST_DAY}, got {expected}")
