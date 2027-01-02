from __future__ import annotations

import copy
import logging
from typing import Mapping, Optional, Sequence

import pytest
from ehat_semantics.model.semantic_manifest_lookup import SemanticManifestLookup
from ehat_semantics.specs.dunder_column_association_resolver import DunderColumnAssociationResolver
from ehat_semantics.test_helpers.config_helpers import EhatTestConfiguration
from ehat_semantics.test_helpers.time_helpers import ConfigurableTimeSource

from ehat.data_table.ehat_table import EhatDataTable
from ehat.dataflow.optimizer.dataflow_optimizer_factory import DataflowPlanOptimization
from ehat.engine.ehat_engine import EhatEngine, EhatQueryRequest
from ehat.protocols.sql_client import SqlClient
from ehat_semantic_interfaces.implementations.metric import (
    PydanticCumulativeTypeParams,
    PydanticMetric,
    PydanticMetricInput,
    PydanticMetricTimeWindow,
    PydanticMetricTypeParams,
)
from ehat_semantic_interfaces.naming.keywords import METRIC_TIME_ELEMENT_NAME
from ehat_semantic_interfaces.test_utils import as_datetime
from ehat_semantic_interfaces.type_enums import MetricType
from ehat_semantic_interfaces.type_enums.time_granularity import TimeGranularity
from tests_ehat.dataflow.optimizer.cumulative_pre_aggregation.test_cumulative_pre_aggregation_optimizer import (
    collect_subgraph,
)
from tests_ehat.fixtures.manifest_fixtures import EhatEngineTestFixture, SemanticManifestSetup
from tests_ehat.sql.compare_data_table import assert_data_tables_equal

logger = logging.getLogger(__name__)


def _assert_equivalent_with_guards(
    caplog: pytest.LogCaptureFixture,
    engine: EhatEngine,
    case_name: str,
    metrics: Sequence[str],
    group_by: Sequence[str],
    where_filters: Sequence[str] = (),
    time_start: Optional[str] = None,
    time_end: Optional[str] = None,
    expect_pre_agg: bool = True,
    expect_pre_where_count: Optional[int] = None,
    expect_post_where_count: Optional[int] = None,
    allow_empty: bool = False,
) -> EhatDataTable:
    """Run query with and without `CUMULATIVE_PRE_AGGREGATION`, verifying exact output, column order, and zero errors."""
    base_opts = frozenset((DataflowPlanOptimization.SOURCE_SCAN,))
    opt_opts = base_opts | frozenset((DataflowPlanOptimization.CUMULATIVE_PRE_AGGREGATION,))
    where_constraints = tuple(where_filters) if where_filters else None

    base_request = EhatQueryRequest.create(
        metric_names=tuple(metrics),
        group_by_names=tuple(group_by),
        order_by_names=tuple(group_by),
        where_constraints=where_constraints,
        time_constraint_start=as_datetime(time_start) if time_start else None,
        time_constraint_end=as_datetime(time_end) if time_end else None,
        dataflow_plan_optimizations=base_opts,
    )
    opt_request = EhatQueryRequest.create(
        metric_names=tuple(metrics),
        group_by_names=tuple(group_by),
        order_by_names=tuple(group_by),
        where_constraints=where_constraints,
        time_constraint_start=as_datetime(time_start) if time_start else None,
        time_constraint_end=as_datetime(time_end) if time_end else None,
        dataflow_plan_optimizations=opt_opts,
    )

    caplog.clear()
    with caplog.at_level(logging.ERROR):
        explain_opt = engine.explain(opt_request)
        base_result = engine.query(base_request)
        opt_result = engine.query(opt_request)

    # Guard against `DataflowPlanBuilder._optimize_plan` or SQL conversion silently swallowing exceptions.
    logged_errors = [rec.getMessage() for rec in caplog.records if rec.levelno >= logging.ERROR]
    assert not logged_errors, f"Unexpected ERROR logs for {case_name}: {logged_errors}"

    opt_nodes = collect_subgraph(explain_opt.dataflow_plan.sink_node)
    assert len(opt_nodes.join_over_time_nodes) >= 1
    pre_agg_count = sum(
        len(collect_subgraph(jotr.parent_node).aggregate_nodes) for jotr in opt_nodes.join_over_time_nodes
    )
    if expect_pre_agg:
        assert pre_agg_count >= 1, f"Expected pre-aggregation below JoinOverTimeRangeNode for {case_name}"
    else:
        assert pre_agg_count == 0, f"Expected fallback (no pre-aggregation) for {case_name}"

    if expect_pre_where_count is not None or expect_post_where_count is not None:
        pre_where = sum(len(collect_subgraph(jotr.parent_node).where_nodes) for jotr in opt_nodes.join_over_time_nodes)
        post_where = len(opt_nodes.where_nodes) - pre_where
        if expect_pre_where_count is not None:
            assert pre_where == expect_pre_where_count, f"Unexpected pre-range WHERE count for {case_name}"
        if expect_post_where_count is not None:
            assert post_where == expect_post_where_count, f"Unexpected post-range WHERE count for {case_name}"

    assert base_result.result_df is not None
    assert opt_result.result_df is not None
    # Verify exact positional column order is preserved.
    base_cols = tuple(c.column_name.lower() for c in base_result.result_df.column_descriptions)
    opt_cols = tuple(c.column_name.lower() for c in opt_result.result_df.column_descriptions)
    assert opt_cols == base_cols, f"Column order changed for {case_name}: {base_cols} -> {opt_cols}"

    assert_data_tables_equal(
        actual=opt_result.result_df,
        expected=base_result.result_df,
        compare_names_using_lowercase=True,
        allow_empty=allow_empty,
    )
    return opt_result.result_df


@pytest.mark.parametrize(
    (
        "case_name",
        "metrics",
        "group_by",
        "where_filters",
        "time_start",
        "time_end",
        "expect_pre_agg",
        "expect_pre_where",
        "expect_post_where",
        "allow_empty",
    ),
    [
        (
            "windowed_cumulative_sum",
            ("trailing_2_months_revenue",),
            (METRIC_TIME_ELEMENT_NAME,),
            (),
            "2020-03-05",
            "2021-01-04",
            True,
            0,
            0,
            False,
        ),
        (
            "windowed_cumulative_with_joined_dim",
            ("trailing_2_months_revenue",),
            (METRIC_TIME_ELEMENT_NAME, "user__home_state_latest"),
            (),
            "2020-03-05",
            "2021-01-04",
            True,
            0,
            0,
            False,
        ),
        (
            "windowed_cumulative_with_joined_dim_filter",
            ("trailing_2_months_revenue",),
            (METRIC_TIME_ELEMENT_NAME,),
            ("{{ Dimension('user__home_state_latest') }} = 'CA'",),
            None,
            None,
            True,
            1,
            0,
            False,
        ),
        (
            "windowed_cumulative_mixed_dim_and_metric_time_filters_plus_time_constraint",
            ("trailing_2_months_revenue",),
            (METRIC_TIME_ELEMENT_NAME,),
            (
                "{{ Dimension('user__home_state_latest') }} = 'CA'",
                "{{ TimeDimension('metric_time', 'day') }} >= '2020-04-01'",
            ),
            "2020-03-01",
            "2020-08-01",
            True,
            1,
            1,
            False,
        ),
        (
            "metric_filter",
            ("trailing_2_months_revenue",),
            (METRIC_TIME_ELEMENT_NAME,),
            ("{{ Metric('revenue', group_by=['user']) }} > 5000",),
            None,
            None,
            True,
            1,
            0,
            False,
        ),
        (
            "metric_filter_and_joined_dim",
            ("revenue_mtd",),
            ("metric_time__month", "user__home_state_latest"),
            ("{{ Metric('revenue', group_by=['user']) }} > 5000 OR {{ Entity('user') }} = 'u0004114'",),
            None,
            None,
            True,
            1,
            0,
            False,
        ),
        (
            "metric_filter_and_metric_time_filter",
            ("trailing_2_months_revenue",),
            (METRIC_TIME_ELEMENT_NAME,),
            (
                "{{ Metric('revenue', group_by=['user']) }} > 5000",
                "{{ TimeDimension('metric_time', 'day') }} >= '2020-04-01'",
            ),
            None,
            None,
            True,
            1,
            1,
            False,
        ),
        (
            "metric_filter_with_metric_time",
            ("trailing_2_months_revenue",),
            (METRIC_TIME_ELEMENT_NAME,),
            (
                "{{ Metric('revenue', group_by=['user']) }} > 5000 "
                "OR {{ TimeDimension('metric_time', 'day') }} >= '2020-04-01'",
            ),
            None,
            None,
            True,
            0,
            1,
            False,
        ),
        (
            "all_time_cumulative_sum",
            ("revenue_all_time",),
            (METRIC_TIME_ELEMENT_NAME,),
            (),
            "2020-03-05",
            "2021-01-04",
            True,
            0,
            0,
            False,
        ),
        (
            "grain_to_date_cumulative_sum",
            ("revenue_mtd",),
            (METRIC_TIME_ELEMENT_NAME,),
            (),
            "2020-03-05",
            "2021-01-04",
            True,
            0,
            0,
            False,
        ),
        (
            "non_default_grain_with_window_reaggregation",
            ("trailing_2_months_revenue",),
            ("metric_time__year",),
            (),
            None,
            None,
            True,
            0,
            0,
            False,
        ),
        (
            "metric_filter_cumulative_sum",
            ("trailing_2_months_revenue_with_filter",),
            (METRIC_TIME_ELEMENT_NAME,),
            (),
            "2020-03-05",
            "2021-01-04",
            True,
            1,
            0,
            False,
        ),
        (
            "non_agg_custom_granularity_cumulative",
            ("trailing_2_months_revenue",),
            (METRIC_TIME_ELEMENT_NAME, "user__created_at__alien_day"),
            (),
            "2020-03-05",
            "2020-06-05",
            True,
            0,
            0,
            False,
        ),
        (
            "entity_linked_agg_time_dim_jinja_filter",
            ("trailing_2_months_revenue",),
            ("revenue_instance__ds__day",),
            (
                "{{ TimeDimension('revenue_instance__ds', 'day') }} >= '2020-03-05' "
                "AND {{ TimeDimension('revenue_instance__ds', 'day') }} <= '2021-01-04'",
            ),
            None,
            None,
            True,
            0,
            1,
            False,
        ),
        (
            "entity_linked_agg_time_dim_raw_sql_filter",
            ("trailing_2_months_revenue",),
            ("revenue_instance__ds__day",),
            (
                "CAST(revenue_instance__ds__day AS TIMESTAMP) >= CAST('2020-03-05' AS TIMESTAMP) "
                "AND CAST(revenue_instance__ds__day AS TIMESTAMP) < CAST('2021-01-05' AS TIMESTAMP)",
            ),
            None,
            None,
            True,
            0,
            1,
            False,
        ),
        (
            "entity_linked_agg_time_dim_with_time_constraint",
            ("trailing_2_months_revenue",),
            ("revenue_instance__ds__day",),
            (),
            "2020-03-05",
            "2020-06-05",
            True,
            0,
            0,
            False,
        ),
        (
            "entity_linked_plus_coarse_metric_time_with_time_constraint",
            ("trailing_2_months_revenue",),
            ("revenue_instance__ds__day", "metric_time__month"),
            (),
            "2020-03-01",
            "2020-03-31",
            True,
            0,
            0,
            False,
        ),
        (
            "mixed_jinja_and_raw_metric_time_single_filter",
            ("trailing_2_months_revenue",),
            (METRIC_TIME_ELEMENT_NAME,),
            ("{{ Dimension('user__home_state_latest') }} = 'CA' AND metric_time__day >= '2020-03-01'",),
            None,
            None,
            True,
            0,
            1,
            False,
        ),
        (
            "count_distinct_filters_before_range_join",
            ("every_two_days_bookers",),
            (METRIC_TIME_ELEMENT_NAME,),
            ("{{ Dimension('listing__country_latest') }} = 'us'",),
            None,
            None,
            False,
            1,
            0,
            False,
        ),
        (
            "raw_measure_filter_fallback",
            ("bookings_all_time",),
            (METRIC_TIME_ELEMENT_NAME,),
            ("bookings > 1",),
            None,
            None,
            False,
            0,
            1,
            True,
        ),
        pytest.param(
            "date_diff_raw_time_arg_fallback",
            ("trailing_2_months_revenue",),
            (METRIC_TIME_ELEMENT_NAME,),
            ("DATE_DIFF('day', {{ TimeDimension('user__created_at', 'day') }}, metric_time__day) <= 30",),
            None,
            None,
            False,
            0,
            1,
            True,
            marks=pytest.mark.duckdb_only,
        ),
        (
            "split_jinja_and_raw_dim_filter_fallback",
            ("trailing_2_months_revenue",),
            (METRIC_TIME_ELEMENT_NAME,),
            (
                "{{ Dimension('user__home_state_latest') }} IS NOT NULL",
                "user__home_state_latest = 'CA'",
            ),
            None,
            None,
            False,
            0,
            1,
            False,
        ),
        (
            "count_distinct_cumulative_fallback",
            ("every_two_days_bookers",),
            (METRIC_TIME_ELEMENT_NAME,),
            (),
            "2020-01-01",
            "2020-01-15",
            False,
            0,
            0,
            False,
        ),
        (
            "primary_key_grain_fallback",
            ("subdaily_cumulative_window_metric",),
            ("metric_time__hour", "user"),
            (),
            "2020-01-01",
            "2020-01-05",
            False,
            0,
            0,
            False,
        ),
    ],
)
def test_cumulative_pre_aggregation_output_equivalence(
    caplog: pytest.LogCaptureFixture,
    ehat_engine_test_fixture_mapping: Mapping[SemanticManifestSetup, EhatEngineTestFixture],
    create_source_tables: bool,
    case_name: str,
    metrics: Sequence[str],
    group_by: Sequence[str],
    where_filters: Sequence[str],
    time_start: Optional[str],
    time_end: Optional[str],
    expect_pre_agg: bool,
    expect_pre_where: int,
    expect_post_where: int,
    allow_empty: bool,
) -> None:
    """Verifies identical query outputs, column ordering, and filter placement on `SIMPLE_MANIFEST`."""
    fixture = ehat_engine_test_fixture_mapping[SemanticManifestSetup.SIMPLE_MANIFEST]
    _assert_equivalent_with_guards(
        caplog=caplog,
        engine=fixture.ehat_engine,
        case_name=case_name,
        metrics=metrics,
        group_by=group_by,
        where_filters=where_filters,
        time_start=time_start,
        time_end=time_end,
        expect_pre_agg=expect_pre_agg,
        expect_pre_where_count=expect_pre_where,
        expect_post_where_count=expect_post_where,
        allow_empty=allow_empty,
    )


def test_cumulative_fill_nulls_and_min_max_equivalence(
    caplog: pytest.LogCaptureFixture,
    ehat_engine_test_fixture_mapping: Mapping[SemanticManifestSetup, EhatEngineTestFixture],
    sql_client: SqlClient,
    create_source_tables: bool,
) -> None:
    """Verifies `join_to_timespine: true` + `fill_nulls_with: 0` on SUM and MIN/MAX cumulative metrics."""
    fixture = ehat_engine_test_fixture_mapping[SemanticManifestSetup.SIMPLE_MANIFEST]
    manifest_copy = copy.deepcopy(fixture.semantic_manifest)
    bookings_base = next(m for m in manifest_copy.metrics if m.name == "bookings")
    bookings_fill_zero_simple = copy.deepcopy(bookings_base)
    bookings_fill_zero_simple.name = "bookings_fill_zero_timespine_test"
    bookings_fill_zero_simple.type_params.join_to_timespine = True
    bookings_fill_zero_simple.type_params.fill_nulls_with = 0
    manifest_copy.metrics.extend(
        (
            bookings_fill_zero_simple,
            PydanticMetric(
                name="trailing_7d_bookings_fill_zero",
                description="Cumulative SUM with join_to_timespine and fill_nulls_with=0",
                type=MetricType.CUMULATIVE,
                type_params=PydanticMetricTypeParams(
                    join_to_timespine=True,
                    fill_nulls_with=0,
                    cumulative_type_params=PydanticCumulativeTypeParams(
                        window=PydanticMetricTimeWindow(count=7, granularity=TimeGranularity.DAY.value),
                        metric=PydanticMetricInput(name="bookings_fill_zero_timespine_test"),
                    ),
                ),
            ),
            PydanticMetric(
                name="trailing_7d_max_booking_value",
                description="Cumulative MAX measure",
                type=MetricType.CUMULATIVE,
                type_params=PydanticMetricTypeParams(
                    cumulative_type_params=PydanticCumulativeTypeParams(
                        window=PydanticMetricTimeWindow(count=7, granularity=TimeGranularity.DAY.value),
                        metric=PydanticMetricInput(name="max_booking_value"),
                    ),
                ),
            ),
            PydanticMetric(
                name="trailing_7d_min_booking_value",
                description="Cumulative MIN measure",
                type=MetricType.CUMULATIVE,
                type_params=PydanticMetricTypeParams(
                    cumulative_type_params=PydanticCumulativeTypeParams(
                        window=PydanticMetricTimeWindow(count=7, granularity=TimeGranularity.DAY.value),
                        metric=PydanticMetricInput(name="min_booking_value"),
                    ),
                ),
            ),
        )
    )
    engine = EhatEngine(
        semantic_manifest_lookup=SemanticManifestLookup(manifest_copy),
        sql_client=sql_client,
        column_association_resolver=DunderColumnAssociationResolver(),
        time_source=ConfigurableTimeSource(as_datetime("2020-01-01")),
    )

    # `join_to_timespine` + `fill_nulls_with=0` across an empty leading range (`2019-12-25`..`2020-01-05`)
    # verifies zero-filled rows exist AND match identically.
    df_filled = _assert_equivalent_with_guards(
        caplog=caplog,
        engine=engine,
        case_name="sum_join_to_timespine_fill_nulls_0",
        metrics=("trailing_7d_bookings_fill_zero",),
        group_by=(METRIC_TIME_ELEMENT_NAME,),
        time_start="2019-12-25",
        time_end="2020-01-05",
        expect_pre_agg=True,
    )
    # Confirm zero-filled days were actually exercised.
    assert any(row[1] == 0 for row in df_filled.rows)

    # MIN and MAX cumulative equivalence on multi-row-per-day bookings data.
    _assert_equivalent_with_guards(
        caplog=caplog,
        engine=engine,
        case_name="cumulative_min_max_booking_value",
        metrics=("trailing_7d_min_booking_value", "trailing_7d_max_booking_value"),
        group_by=(METRIC_TIME_ELEMENT_NAME,),
        time_start="2020-01-01",
        time_end="2020-01-15",
        expect_pre_agg=True,
    )

    # SourceScan-merged 2-measure (`SUM` + `SUM` of a condition) cumulative equivalence.
    manifest_merged = copy.deepcopy(fixture.semantic_manifest)
    manifest_merged.metrics.append(
        PydanticMetric(
            name="trailing_7_days_instant_bookings",
            description="Cumulative sum of a condition as a sibling metric",
            type=MetricType.CUMULATIVE,
            type_params=PydanticMetricTypeParams(
                cumulative_type_params=PydanticCumulativeTypeParams(
                    window=PydanticMetricTimeWindow(count=7, granularity=TimeGranularity.DAY.value),
                    metric=PydanticMetricInput(name="instant_bookings"),
                ),
            ),
        )
    )
    merged_engine = EhatEngine(
        semantic_manifest_lookup=SemanticManifestLookup(manifest_merged),
        sql_client=sql_client,
        column_association_resolver=DunderColumnAssociationResolver(),
        time_source=ConfigurableTimeSource(as_datetime("2020-01-01")),
    )
    _assert_equivalent_with_guards(
        caplog=caplog,
        engine=merged_engine,
        case_name="source_scan_merged_sum_and_sum_of_condition_cumulative",
        metrics=("trailing_7_days_bookings", "trailing_7_days_instant_bookings"),
        group_by=(METRIC_TIME_ELEMENT_NAME,),
        time_start="2020-01-01",
        time_end="2020-01-15",
        expect_pre_agg=True,
    )


def test_cumulative_scd_type_ii_equivalence_and_column_order(
    caplog: pytest.LogCaptureFixture,
    ehat_engine_test_fixture_mapping: Mapping[SemanticManifestSetup, EhatEngineTestFixture],
    sql_client: SqlClient,
    create_source_tables: bool,
) -> None:
    """Verifies real `SCD_MANIFEST` cumulative queries preserve day-grain validity windows and column order."""
    scd_fixture = ehat_engine_test_fixture_mapping[SemanticManifestSetup.SCD_MANIFEST]
    manifest_copy = copy.deepcopy(scd_fixture.semantic_manifest)
    manifest_copy.metrics.append(
        PydanticMetric(
            name="bookings_all_time_scd",
            description="Cumulative bookings on SCD manifest",
            type=MetricType.CUMULATIVE,
            type_params=PydanticMetricTypeParams(
                cumulative_type_params=PydanticCumulativeTypeParams(
                    metric=PydanticMetricInput(name="bookings"),
                ),
            ),
        )
    )
    engine = EhatEngine(
        semantic_manifest_lookup=SemanticManifestLookup(manifest_copy),
        sql_client=sql_client,
        column_association_resolver=DunderColumnAssociationResolver(),
        time_source=ConfigurableTimeSource(as_datetime("2020-01-01")),
    )

    # Case 1: `booking__ds__day` + coarse `metric_time__month` + SCD dim `listing__country` —
    # `metric_time__day` is absent from queried agg-time specs, so optimizer must preserve fact-side day grain.
    _assert_equivalent_with_guards(
        caplog=caplog,
        engine=engine,
        case_name="scd_fact_day_and_coarse_metric_time_month",
        metrics=("bookings_all_time_scd",),
        group_by=("booking__ds__day", "metric_time__month", "listing__country"),
        expect_pre_agg=True,
    )

    # Case 2: Mixed SCD dim + regular dim — must preserve exact positional column order and exact rows.
    _assert_equivalent_with_guards(
        caplog=caplog,
        engine=engine,
        case_name="scd_plus_non_scd_dim_column_order",
        metrics=("bookings_all_time_scd",),
        group_by=(METRIC_TIME_ELEMENT_NAME, "listing__country", "listing__is_lux", "user__home_state_latest"),
        time_start="2020-01-01",
        time_end="2020-01-15",
        expect_pre_agg=True,
    )


@pytest.mark.duckdb_only
def test_cumulative_all_null_day_and_unmatched_left_join_equivalence(
    caplog: pytest.LogCaptureFixture,
    ehat_test_configuration: EhatTestConfiguration,
    ehat_engine_test_fixture_mapping: Mapping[SemanticManifestSetup, EhatEngineTestFixture],
    sql_client: SqlClient,
    create_source_tables: bool,
) -> None:
    """Verifies exact equivalence with an all-NULL measure day, duplicate facts per day, and unmatched LEFT JOIN dim.

    Uses an isolated table rather than mutating shared `fct_revenue` so parallel or persistent-schema runs stay clean.
    """
    fixture = ehat_engine_test_fixture_mapping[SemanticManifestSetup.SIMPLE_MANIFEST]
    isolated_alias = "eh_test_cum_pre_agg_null_edge_revenue"
    isolated_table = f"{ehat_test_configuration.ehat_source_schema}.{isolated_alias}"

    manifest_copy = copy.deepcopy(fixture.semantic_manifest)
    revenue_sm = next(sm for sm in manifest_copy.semantic_models if sm.name == "revenue")
    revenue_sm.node_relation.alias = isolated_alias
    revenue_sm.node_relation.relation_name = isolated_table

    sql_client.execute(f"DROP TABLE IF EXISTS {isolated_table}")
    sql_client.execute(f"CREATE TABLE {isolated_table} (created_at TIMESTAMP, revenue INTEGER, user_id VARCHAR)")
    sql_client.execute(
        f"INSERT INTO {isolated_table} (created_at, revenue, user_id) VALUES "
        "(TIMESTAMP '2020-02-10 00:00:00', NULL, 'u999999'), "
        "(TIMESTAMP '2020-02-10 00:00:00', NULL, 'u999999'), "
        "(TIMESTAMP '2020-02-11 00:00:00', 100, 'u999999'), "
        "(TIMESTAMP '2020-02-11 00:00:00', 250, 'u999999')"
    )
    try:
        isolated_engine = EhatEngine(
            semantic_manifest_lookup=SemanticManifestLookup(manifest_copy),
            sql_client=sql_client,
            column_association_resolver=DunderColumnAssociationResolver(),
            time_source=ConfigurableTimeSource(as_datetime("2020-01-01")),
        )
        df_null_dim = _assert_equivalent_with_guards(
            caplog=caplog,
            engine=isolated_engine,
            case_name="all_null_day_and_unmatched_left_join_is_null",
            metrics=("trailing_2_months_revenue",),
            group_by=(METRIC_TIME_ELEMENT_NAME,),
            where_filters=("{{ Dimension('user__home_state_latest') }} IS NULL",),
            time_start="2020-02-09",
            time_end="2020-02-13",
            expect_pre_agg=True,
            expect_pre_where_count=1,
            expect_post_where_count=0,
        )
        # Confirm both the all-NULL day (`None`) and summed duplicate-row day (`350`) were actually exercised.
        values = [row[1] for row in df_null_dim.rows]
        assert any(v is None for v in values), f"Expected all-NULL day in {df_null_dim.rows}"
        assert any(v == 350 for v in values), f"Expected summed duplicate-row day (350) in {df_null_dim.rows}"
    finally:
        sql_client.execute(f"DROP TABLE IF EXISTS {isolated_table}")
