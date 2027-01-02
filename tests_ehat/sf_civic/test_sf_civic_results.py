from __future__ import annotations

import logging

import pytest
from ehat_semantics.errors.error_classes import InvalidQueryException, UnsupportedEngineFeatureError

from ehat.data_table.ehat_table import EhatDataTable
from ehat.engine.ehat_engine import EhatEngine, EhatQueryRequest
from ehat.protocols.sql_client import SqlClient
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from tests_ehat.sf_civic.conftest import refused_metrics
from tests_ehat.sf_civic.expected_results import ExpectedResult, load_expected_results
from tests_ehat.sql.compare_data_table import check_data_tables_are_equal

logger = logging.getLogger(__name__)


@pytest.mark.parametrize("is_optimized", (False, True))
@pytest.mark.parametrize("case", load_expected_results(), ids=lambda case: case.name)
def test_result(
    sql_client: SqlClient,
    sf_civic_manifest: PydanticSemanticManifest,
    sf_civic_engine: EhatEngine,
    case: ExpectedResult,
    is_optimized: bool,
) -> None:
    """Ehat returns the right rows, whether or not the SQL is optimized, or refuses what the SQL engine can't do."""
    request = case.create_request(is_optimized)
    if refused_metrics(sql_client.sql_engine_type) & frozenset(case.metrics or ()):
        with pytest.raises(UnsupportedEngineFeatureError):
            sf_civic_engine.query(request)
        return
    actual = sf_civic_engine.query(request).result_df
    assert actual is not None
    assert tuple(actual.column_names) == case.columns
    check_data_tables_are_equal(
        expected_table=EhatDataTable.create_from_rows(column_names=case.columns, rows=case.rows),
        actual_table=actual,
        ignore_order=not case.has_order(sf_civic_manifest),
    )


@pytest.mark.parametrize("is_in_filter", (False, True))
def test_other_join_paths(sf_civic_engine: EhatEngine, is_in_filter: bool) -> None:
    """The result says which path each metric used for a short name. Trips into the city have the station they end at."""
    metric_names = ("bart_selected_pair_sf_to_outside_trips", "bart_selected_pair_outside_to_sf_trips")
    result = sf_civic_engine.explain(
        EhatQueryRequest.create(
            metric_names=metric_names,
            group_by_names=() if is_in_filter else ("neighborhood",),
            where_constraints=("{{ Entity('neighborhood') }} = 'castro'",) if is_in_filter else None,
        )
    )
    assert {item.metric_names: item.full_name for item in result.other_paths} == {
        metric_names[:1]: "origin_station__geo__neighborhood",
        metric_names[1:]: "destination_station__geo__neighborhood",
    }
    for item in result.other_paths:
        assert "geo__neighborhood" in item.other_full_names


def test_name_without_default_join_path(sf_civic_engine: EhatEngine) -> None:
    """All trips have two stations, so the error for `neighborhood` has the names to choose from, and those work."""
    metric_names = ("bart_selected_pair_trips",)
    with pytest.raises(InvalidQueryException) as exception_info:
        sf_civic_engine.explain(EhatQueryRequest.create(metric_names=metric_names, group_by_names=("neighborhood",)))
    for name in ("origin_station__geo__neighborhood", "destination_station__geo__neighborhood"):
        assert name in str(exception_info.value)
        sf_civic_engine.explain(EhatQueryRequest.create(metric_names=metric_names, group_by_names=(name,)))
