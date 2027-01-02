from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Tuple

import pytest

from ehat.dataflow.optimizer.dataflow_optimizer_factory import DataflowPlanOptimization
from ehat.engine.ehat_engine import EhatQueryRequest
from ehat.protocols.sql_client import SqlClient
from ehat.sql.optimizer.optimization_levels import SqlOptimizationLevel
from ehat_semantic_interfaces.naming.keywords import METRIC_TIME_ELEMENT_NAME
from tests_ehat.fixtures.manifest_fixtures import EhatEngineTestFixture, SemanticManifestSetup
from tests_ehat.sql.compare_data_table import assert_data_tables_equal

logger = logging.getLogger(__name__)


@pytest.mark.parametrize(
    ("case_name", "metric_names", "group_by_names", "where_constraints", "expect_no_full_outer_join"),
    [
        (
            "ratio_reused_measure_filtered_unfiltered",
            ("instant_booking_value_ratio",),
            (METRIC_TIME_ELEMENT_NAME,),
            (),
            True,
        ),
        (
            "ratio_avg_filtered_over_max_unfiltered",
            ("instant_booking_fraction_of_max_value",),
            (METRIC_TIME_ELEMENT_NAME,),
            (),
            True,
        ),
        (
            "two_differently_filtered_metrics",
            ("instant_booking_value", "booking_value_for_non_null_listing_id"),
            (METRIC_TIME_ELEMENT_NAME,),
            (),
            True,
        ),
        (
            "multi_agg_sum_avg_min_max_count_condition",
            (
                "instant_booking_value",
                "average_instant_booking_value",
                "booking_value_for_non_null_listing_id",
                "booking_value",
                "min_booking_value",
                "max_booking_value",
                "bookings",
                "instant_bookings",
            ),
            (METRIC_TIME_ELEMENT_NAME,),
            (),
            True,
        ),
        (
            "different_agg_time_dimension_partial_merge",
            (
                "instant_booking_value",
                "booking_value_for_non_null_listing_id",
                "booking_payments",
            ),
            (METRIC_TIME_ELEMENT_NAME,),
            (),
            False,
        ),
        (
            "fill_nulls_with_zero_and_filtered",
            (
                "instant_booking_value",
                "bookings_fill_nulls_with_0_without_time_spine",
            ),
            (METRIC_TIME_ELEMENT_NAME,),
            (),
            True,
        ),
        (
            "scalar_totals_unfiltered_and_filtered",
            ("instant_booking_value", "booking_value"),
            (),
            (),
            True,
        ),
        (
            "scalar_totals_both_filtered",
            ("instant_booking_value", "booking_value_for_non_null_listing_id"),
            (),
            (),
            True,
        ),
        (
            "shared_joined_dimension_group_by",
            ("instant_booking_value", "booking_value"),
            ("listing__country_latest",),
            (),
            True,
        ),
        (
            "count_distinct_without_filter",
            ("instant_booking_value", "booking_value", "bookers"),
            (METRIC_TIME_ELEMENT_NAME,),
            (),
            True,
        ),
        (
            "filtered_metrics_with_query_level_where",
            ("instant_booking_value", "booking_value_for_non_null_listing_id"),
            (METRIC_TIME_ELEMENT_NAME,),
            ("{{ Dimension('booking__is_instant') }} = true OR {{ Dimension('booking__is_instant') }} = false",),
            True,
        ),
        (
            "listings_and_lux_listings",
            ("listings", "lux_listings"),
            ("listing__country_latest",),
            (),
            True,
        ),
    ],
)
def test_conditional_aggregation_equivalence(
    ehat_engine_test_fixture_mapping: Mapping[SemanticManifestSetup, EhatEngineTestFixture],
    sql_client: SqlClient,
    create_source_tables: bool,
    caplog: pytest.LogCaptureFixture,
    case_name: str,
    metric_names: Tuple[str, ...],
    group_by_names: Tuple[str, ...],
    where_constraints: Tuple[str, ...],
    expect_no_full_outer_join: bool,
) -> None:
    """Verify exact ordered row-for-row SQL equivalence and `FULL OUTER JOIN` elimination."""
    fixture = ehat_engine_test_fixture_mapping[SemanticManifestSetup.SIMPLE_MANIFEST]
    base_opts = frozenset((DataflowPlanOptimization.SOURCE_SCAN,))
    opt_opts = base_opts | frozenset((DataflowPlanOptimization.CONDITIONAL_AGGREGATION,))
    order_by = group_by_names

    req_base = EhatQueryRequest.create(
        metric_names=metric_names,
        group_by_names=group_by_names,
        order_by_names=order_by,
        where_constraints=where_constraints,
        dataflow_plan_optimizations=base_opts,
    )
    req_opt = EhatQueryRequest.create(
        metric_names=metric_names,
        group_by_names=group_by_names,
        order_by_names=order_by,
        where_constraints=where_constraints,
        dataflow_plan_optimizations=opt_opts,
    )

    caplog.clear()
    with caplog.at_level(logging.ERROR):
        ex_base = fixture.ehat_engine.explain(req_base)
        ex_opt = fixture.ehat_engine.explain(req_opt)
        res_base = fixture.ehat_engine.query(req_base)
        res_opt = fixture.ehat_engine.query(req_opt)

    logged_errors = [rec.getMessage() for rec in caplog.records if rec.levelno >= logging.ERROR]
    assert not logged_errors, f"Unexpected ERROR logs for {case_name}: {logged_errors}"

    if expect_no_full_outer_join:
        assert (
            "FULL OUTER JOIN" not in ex_opt.sql_statement.sql.upper()
        ), f"Expected FULL OUTER JOIN elimination for {case_name}:\n{ex_opt.sql_statement.sql}"
        assert (
            "CROSS JOIN" not in ex_opt.sql_statement.sql.upper()
        ), f"Expected CROSS JOIN elimination for {case_name}:\n{ex_opt.sql_statement.sql}"

    assert len(ex_opt.sql_statement.sql) <= len(ex_base.sql_statement.sql) or not expect_no_full_outer_join

    assert res_base.result_df is not None
    assert res_opt.result_df is not None
    base_cols = tuple(c.column_name.lower() for c in res_base.result_df.column_descriptions)
    opt_cols = tuple(c.column_name.lower() for c in res_opt.result_df.column_descriptions)
    assert opt_cols == base_cols, f"Column order changed for {case_name}: {base_cols} -> {opt_cols}"
    assert_data_tables_equal(
        actual=res_opt.result_df,
        expected=res_base.result_df,
        compare_names_using_lowercase=True,
        sort_columns=False,
    )


@pytest.mark.parametrize("sql_optimization_level", (SqlOptimizationLevel.O0, SqlOptimizationLevel.default_level()))
def test_totals_over_no_rows(
    ehat_engine_test_fixture_mapping: Mapping[SemanticManifestSetup, EhatEngineTestFixture],
    create_source_tables: bool,
    sql_optimization_level: SqlOptimizationLevel,
) -> None:
    """A total over no rows is NULL, except for a distinct count or a metric that fills NULLs."""
    expected_totals = {
        "booking_value": None,
        "instant_booking_value": None,
        # ehat counts rows with a SUM.
        "referred_bookings": None,
        "average_booking_value": None,
        "max_booking_value": None,
        "bookings_fill_nulls_with_0_without_time_spine": 0,
        "bookers": 0,
    }
    result = (
        ehat_engine_test_fixture_mapping[SemanticManifestSetup.SIMPLE_MANIFEST]
        .ehat_engine.query(
            EhatQueryRequest.create(
                metric_names=tuple(expected_totals),
                where_constraints=("{{ Dimension('listing__country_latest') }} = 'nowhere'",),
                sql_optimization_level=sql_optimization_level,
            )
        )
        .result_df
    )
    assert result is not None
    assert tuple(dict(zip(result.column_names, row)) for row in result.rows) == (expected_totals,)


@pytest.mark.duckdb_only
def test_conditional_aggregation_null_zero_empty_edge_cases_in_duckdb(
    sql_client: SqlClient,
) -> None:
    """Verify exact NULL vs 0, empty-group, NULL-dim, parsed COUNT all-NULL, and scalar-empty equivalence in DuckDB."""
    table_name = "eh_test_cond_agg_edge_cases"
    sql_client.execute(f"DROP TABLE IF EXISTS {table_name}")
    try:
        sql_client.execute(
            f"""
            CREATE TABLE {table_name} (
                grp VARCHAR,
                flag_a BOOLEAN,
                flag_b BOOLEAN,
                val DOUBLE,
                cnt_col DOUBLE
            )
            """
        )
        # Rows cover:
        # - grp='both': matches both flag_a and flag_b
        # - grp='only_a': matches only flag_a (flag_b must be NULL, not 0; fill_nulls_with=0 -> 0)
        # - grp='only_b_null_cnt': matches only flag_b with cnt_col IS NULL (parsed COUNT -> 0; flag_a -> NULL)
        # - grp='neither': matches neither flag_a nor flag_b (excluded under WHERE flag_a OR flag_b)
        # - grp=NULL: NULL group key matching flag_a only
        sql_client.execute(
            f"""
            INSERT INTO {table_name} VALUES
                ('both', true, false, 10.0, 1.0),
                ('both', false, true, 20.0, NULL),
                ('only_a', true, false, 5.0, NULL),
                ('only_b_null_cnt', false, true, NULL, NULL),
                ('neither', false, false, 99.0, 1.0),
                (NULL, true, false, 7.0, 1.0)
            """
        )

        # Compare FULL OUTER JOIN baseline (including `CreateSelectColumnForCombineOutputNode`'s post-join
        # `COALESCE(MAX(...), 0)` for `fill_nulls_with=0`) vs single-pass conditional aggregation.
        base_grouped = f"""
            SELECT
                COALESCE(a.grp, b.grp) AS grp,
                MAX(a.sum_a) AS sum_a,
                MAX(b.sum_b) AS sum_b,
                MAX(a.cnt_a) AS cnt_a,
                MAX(b.cnt_b) AS cnt_b,
                COALESCE(MAX(b.sum_b_filled), 0) AS sum_b_filled
            FROM (
                SELECT
                    grp,
                    SUM(val) AS sum_a,
                    SUM(CASE WHEN cnt_col IS NOT NULL THEN 1 ELSE 0 END) AS cnt_a
                FROM {table_name}
                WHERE flag_a
                GROUP BY grp
            ) a
            FULL OUTER JOIN (
                SELECT
                    grp,
                    SUM(val) AS sum_b,
                    SUM(CASE WHEN cnt_col IS NOT NULL THEN 1 ELSE 0 END) AS cnt_b,
                    COALESCE(SUM(val), 0) AS sum_b_filled
                FROM {table_name}
                WHERE flag_b
                GROUP BY grp
            ) b
            ON a.grp = b.grp
            GROUP BY COALESCE(a.grp, b.grp)
            ORDER BY grp NULLS LAST
        """
        opt_grouped = f"""
            SELECT
                grp,
                SUM(CASE WHEN flag_a THEN val END) AS sum_a,
                SUM(CASE WHEN flag_b THEN val END) AS sum_b,
                SUM(CASE WHEN flag_a THEN (CASE WHEN cnt_col IS NOT NULL THEN 1 ELSE 0 END) END) AS cnt_a,
                SUM(CASE WHEN flag_b THEN (CASE WHEN cnt_col IS NOT NULL THEN 1 ELSE 0 END) END) AS cnt_b,
                COALESCE(SUM(CASE WHEN flag_b THEN val END), 0) AS sum_b_filled
            FROM {table_name}
            WHERE (flag_a) OR (flag_b)
            GROUP BY grp
            ORDER BY grp NULLS LAST
        """
        df_base_grp = sql_client.query(base_grouped)
        df_opt_grp = sql_client.query(opt_grouped)
        assert len(df_base_grp.rows) == 4
        assert_data_tables_equal(
            actual=df_opt_grp,
            expected=df_base_grp,
            compare_names_using_lowercase=True,
        )

        # Scalar empty-filter totals: both CROSS JOIN and single-pass return 1 row of (NULL, NULL).
        base_scalar_empty = f"""
            SELECT a.sum_a, b.sum_b
            FROM (SELECT SUM(val) AS sum_a FROM {table_name} WHERE val > 9999) a
            CROSS JOIN (SELECT SUM(val) AS sum_b FROM {table_name} WHERE val < -9999) b
        """
        opt_scalar_empty = f"""
            SELECT
                SUM(CASE WHEN val > 9999 THEN val END) AS sum_a,
                SUM(CASE WHEN val < -9999 THEN val END) AS sum_b
            FROM {table_name}
            WHERE (val > 9999) OR (val < -9999)
        """
        df_base_scalar = sql_client.query(base_scalar_empty)
        df_opt_scalar = sql_client.query(opt_scalar_empty)
        assert len(df_base_scalar.rows) == 1
        assert df_base_scalar.rows == ((None, None),)
        assert_data_tables_equal(
            actual=df_opt_scalar,
            expected=df_base_scalar,
            compare_names_using_lowercase=True,
        )
    finally:
        sql_client.execute(f"DROP TABLE IF EXISTS {table_name}")
