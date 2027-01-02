from __future__ import annotations

import datetime as dt
import logging
from typing import Mapping, Optional, Tuple

import pytest

from ehat.engine.ehat_engine import EhatQueryRequest
from ehat.sql.optimizer.optimization_levels import SqlOptimizationLevel
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.parsing.dir_to_model import parse_yaml_files_to_validation_ready_semantic_manifest
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from ehat_semantic_interfaces.type_enums import TimeGranularity
from tests_ehat.fixtures.manifest_fixtures import EhatEngineTestFixture
from tests_ehat.integration.conftest import IntegrationTestHelpers

logger = logging.getLogger(__name__)


@pytest.mark.duckdb_only
@pytest.mark.parametrize("level", (SqlOptimizationLevel.O0, SqlOptimizationLevel.O5))
def test_join_daily_partition_to_monthly_partition(
    simple_semantic_manifest: PydanticSemanticManifest, it_helpers: IntegrationTestHelpers, level: SqlOptimizationLevel
) -> None:
    """Match each daily verification to the user's snapshot for that month, not only those on the first of the month."""
    manifest = simple_semantic_manifest.copy(deep=True)
    users = next(model for model in manifest.semantic_models if model.name == "users_ds_source")
    partition = next(dimension for dimension in users.dimensions if dimension.name == "ds_partitioned")
    if partition.type_params is None:
        pytest.fail("Expected a time dimension")
    partition.type_params.time_granularity = TimeGranularity.MONTH
    # The table has a snapshot for January 1 and 2. Keep the first one as the monthly snapshot.
    partition.expr = "CASE WHEN ds_partitioned = '2020-01-01' THEN ds_partitioned END"
    engine = EhatEngineTestFixture.from_parameters(it_helpers.sql_client, manifest).ehat_engine

    result = engine.query(
        EhatQueryRequest.create(
            metric_names=("identity_verifications",),
            group_by_names=("verification__ds_partitioned__day", "user__home_state"),
            order_by_names=("verification__ds_partitioned__day", "user__home_state"),
            sql_optimization_level=level,
        )
    ).result_df
    expected = ((dt.datetime(2020, 1, 1), "CA", 2), (dt.datetime(2020, 1, 2), "CA", 2))
    if result is None or result.rows != expected:
        pytest.fail(f"Expected {expected}, got {result}")


# Both customers are in the US. The region of c2 belongs to another tenant than the events, so it isn't joined.
_EVENTS_YAML = """\
semantic_model:
  name: events
  node_relation: {schema_name: $source_schema, alias: partition_events}
  defaults: {agg_time_dimension: ds}
  entities: [{name: event, type: primary, expr: event_id}, {name: customer, type: foreign, expr: customer_id}]
  dimensions:
    - {name: ds, type: time, type_params: {time_granularity: day}}
    - {name: tenant, type: categorical, is_partition: true}
    - {name: batch, type: categorical, is_partition: true}
  measures: [{name: event_total, agg: sum, expr: amount, create_metric: true}]
---
semantic_model:
  name: customers
  node_relation: {schema_name: $source_schema, alias: partition_customers}
  entities:
    - {name: customer, type: primary, expr: customer_id}
    - {name: region, type: foreign, expr: region_id}
    - {name: segment, type: foreign, expr: segment_id}
  dimensions: [{name: country, type: categorical}, {name: batch, type: categorical, is_partition: true}]
---
semantic_model:
  name: regions
  node_relation: {schema_name: $source_schema, alias: partition_regions}
  entities: [{name: region, type: primary, expr: region_id}]
  dimensions:
    - {name: manager, type: categorical}
    - {name: office, type: categorical}
    - {name: tenant, type: categorical, is_partition: true}
---
semantic_model:
  name: segments
  node_relation: {schema_name: $source_schema, alias: partition_segments}
  entities: [{name: segment, type: primary, expr: segment_id}]
  dimensions: [{name: label, type: categorical}]
---
semantic_model:
  name: notes
  node_relation: {schema_name: $source_schema, alias: partition_notes}
  entities: [{name: note, type: primary, expr: note_id}, {name: segment, type: foreign, expr: segment_id}]
  measures: [{name: notes, agg: count, expr: note_id}]
  dimensions: [{name: note_count, type: categorical, measure: notes, entity: segment}]
---
project_configuration:
  time_spines:
    - node_relation: {schema_name: $source_schema, alias: mf_time_spine}
      primary_column: {name: ds, time_granularity: day}
"""
_TABLES = {
    "events": """(event_id, ds, customer_id, tenant, batch, amount) AS (VALUES
        ('e1', TIMESTAMP '2020-01-01', 'c1', 't1', 'b1', 1), ('e2', TIMESTAMP '2020-01-01', 'c2', 't1', 'b1', 2),
        ('e3', TIMESTAMP '2020-01-02', 'c2', 't1', 'b1', 4))""",
    "customers": """(customer_id, country, batch, region_id, segment_id) AS (VALUES
        ('c1', 'US', 'b1', 'west', 's1'), ('c2', 'US', 'b1', 'east', 's1'))""",
    "regions": """(region_id, manager, office, tenant) AS (VALUES
        ('west', 'Ann', 'Reno', 't1'), ('east', 'Bob', 'Boston', 't2'))""",
    "segments": "(segment_id, label) AS (VALUES ('s1', 'Small'))",
    "notes": "(note_id, segment_id) AS (VALUES ('n1', 's1'), ('n2', 's1'))",
}


def _check_event_total(
    it_helpers: IntegrationTestHelpers,
    level: SqlOptimizationLevel,
    manifest_yaml: str,
    tables: Mapping[str, str],
    group_by_names: Tuple[str, ...],
    where_constraints: Tuple[str, ...],
    expected_rows: Tuple[Tuple[Optional[str | int], ...], ...],
) -> None:
    for table_name, rows in tables.items():
        it_helpers.sql_client.execute(
            f"CREATE OR REPLACE TABLE {it_helpers.source_schema}.partition_{table_name} AS "
            f"WITH source_rows {rows} SELECT * FROM source_rows"
        )
    manifest = parse_yaml_files_to_validation_ready_semantic_manifest(
        [
            YamlConfigFile(
                filepath="partitions.yaml", contents=manifest_yaml.replace("$source_schema", it_helpers.source_schema)
            )
        ]
    ).semantic_manifest
    engine = EhatEngineTestFixture.from_parameters(it_helpers.sql_client, manifest).ehat_engine

    result = engine.query(
        EhatQueryRequest.create(
            metric_names=("event_total",),
            group_by_names=group_by_names,
            where_constraints=where_constraints,
            sql_optimization_level=level,
        )
    ).result_df
    if result is None or sorted(result.rows, key=str) != sorted(expected_rows, key=str):
        pytest.fail(f"Expected {expected_rows}, got {result and result.rows}")


@pytest.mark.duckdb_only
@pytest.mark.parametrize("level", (SqlOptimizationLevel.O0, SqlOptimizationLevel.O5))
@pytest.mark.parametrize(
    "group_by_names, where_constraints, expected_rows",
    (
        (("customer__country", "customer__region__manager"), (), (("US", "Ann", 1), ("US", None, 6))),
        # Both joins have the batch of the customer.
        (
            ("customer__batch", "customer__region__manager", "customer__region__tenant"),
            (),
            (("b1", "Ann", "t1", 1), ("b1", None, None, 6)),
        ),
        # Each join has the batch and another table. The one with the region comes first, as it has the most columns, but it
        # has no row if the region is in another partition.
        (
            (
                "customer__batch",
                "customer__region__manager",
                "customer__region__office",
                "customer__region__tenant",
                "customer__segment__label",
            ),
            (),
            (("b1", "Ann", "Reno", "t1", "Small", 1), ("b1", None, None, None, "Small", 6)),
        ),
        # The customer has the key for the number of notes, so this also needs the join without the region.
        (("customer__region__manager", "customer__segment__note_count"), (), (("Ann", 2, 1), (None, 2, 6))),
        (("customer__country",), ("{{ Dimension('customer__region__manager') }} IS NULL",), (("US", 6),)),
    ),
)
def test_partition_of_second_joined_table(
    it_helpers: IntegrationTestHelpers,
    create_source_tables: bool,
    level: SqlOptimizationLevel,
    group_by_names: Tuple[str, ...],
    where_constraints: Tuple[str, ...],
    expected_rows: Tuple[Tuple[Optional[str | int], ...], ...],
) -> None:
    """Keep the country of a customer whose region is in another partition."""
    _check_event_total(it_helpers, level, _EVENTS_YAML, _TABLES, group_by_names, where_constraints, expected_rows)


@pytest.mark.duckdb_only
@pytest.mark.parametrize("level", (SqlOptimizationLevel.O0, SqlOptimizationLevel.O5))
def test_partition_that_only_the_first_joined_table_has(
    it_helpers: IntegrationTestHelpers, create_source_tables: bool, level: SqlOptimizationLevel
) -> None:
    """If c1 has a row for each batch, the country and the manager are from the same one."""
    _check_event_total(
        it_helpers,
        level,
        _EVENTS_YAML.replace("    - {name: batch, type: categorical, is_partition: true}\n", "", 1),
        {
            **_TABLES,
            "customers": """(customer_id, country, batch, region_id, segment_id) AS (VALUES
                ('c1', 'US', 'b1', 'west', 's1'), ('c1', 'CA', 'b2', 'north', 's1'), ('c2', 'US', 'b2', 'west', 's1'))""",
            "regions": """(region_id, manager, office, tenant) AS (VALUES
                ('west', 'Ann', 'Reno', 't1'), ('north', 'Eve', 'Nome', 't1'))""",
        },
        group_by_names=("customer__country", "customer__region__manager"),
        where_constraints=("{{ Dimension('customer__batch') }} = 'b2'",),
        expected_rows=(("CA", "Eve", 1), ("US", "Ann", 6)),
    )


@pytest.mark.duckdb_only
@pytest.mark.parametrize("level", (SqlOptimizationLevel.O0, SqlOptimizationLevel.O5))
def test_partition_of_first_joined_table_without_valid_row(
    it_helpers: IntegrationTestHelpers, create_source_tables: bool, level: SqlOptimizationLevel
) -> None:
    """Get the batch from the join with the region if the customer's segment isn't valid at that time.

    The snapshot is a partition that events don't have, so the customer isn't joined separately.
    """
    _check_event_total(
        it_helpers,
        level,
        _EVENTS_YAML.replace(
            "{name: country, type: categorical}",
            "{name: country, type: categorical}, {name: snapshot, type: categorical, is_partition: true, expr: country}",
        )
        .replace("{name: segment, type: primary,", "{name: segment, type: natural,")
        .replace(
            "  dimensions: [{name: label, type: categorical}]",
            """\
  primary_entity: segment_row
  dimensions:
    - {name: label, type: categorical}
    - name: valid_from
      type: time
      type_params: {time_granularity: day, validity_params: {is_start: true}}
    - name: valid_to
      type: time
      type_params: {time_granularity: day, validity_params: {is_end: true}}""",
        ),
        {
            **_TABLES,
            "segments": """(segment_id, label, valid_from, valid_to) AS (VALUES
                ('s1', 'Small', TIMESTAMP '2020-01-02', CAST(NULL AS TIMESTAMP)))""",
        },
        group_by_names=("customer__batch", "customer__region__manager", "customer__segment__label"),
        where_constraints=("{{ Dimension('customer__region__manager') }} = 'Ann'",),
        expected_rows=(("b1", "Ann", None, 1),),
    )
