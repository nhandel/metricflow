"""Tests names that need three joins, e.g. from an event to its order, customer and the region of that customer."""
from __future__ import annotations

import logging
import textwrap
from typing import Optional, Tuple

import pytest
from ehat_semantics.errors.error_classes import InvalidQueryException
from ehat_semantics.test_helpers.config_helpers import EhatTestConfiguration

from ehat.engine.ehat_engine import EhatEngine, EhatQueryRequest, OutputColumnOrderMode
from ehat.protocols.sql_client import SqlClient
from ehat.sql.optimizer.optimization_levels import SqlOptimizationLevel
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.parsing.dir_to_model import parse_yaml_files_to_validation_ready_semantic_manifest
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from ehat_semantic_interfaces.validations.semantic_manifest_validator import SemanticManifestValidator
from tests_ehat.fixtures.manifest_fixtures import EhatEngineTestFixture

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.duckdb_only

# Event 1 is from customer c1 in region r1, and events 2 and 4 are from c2. There is no row for the region of c2.
_TABLES = {
    "events": """
        (event_id, ds, order_id, customer_id, tenant) AS (VALUES
            (1, TIMESTAMP '2020-01-02', 'o1', 'c1', 't1'), (2, TIMESTAMP '2020-01-02', 'o2', 'c2', 't1'),
            (4, TIMESTAMP '2020-01-03', 'o3', 'c2', 't1'))
    """,
    "orders": "(order_id, customer_id, tenant) AS (VALUES ('o1', 'c1', 't1'), ('o2', 'c2', 't1'), ('o3', 'c2', 't1'))",
    "customers": """
        (customer_id, country, tier, account_id, region_id) AS (VALUES
            ('c1', 'US', 'gold', 'a1', 'r1'), ('c2', 'US', 'free', 'a2', 'r2'))
    """,
    "accounts": "(account_id, country, owner_id) AS (VALUES ('a1', 'DE', 'c2'), ('a2', 'FR', 'c1'))",
    "regions": "(region_id, manager, tenant) AS (VALUES ('r1', 'Ann', 't1'))",
    "region_levels": """
        (region_id, level, valid_from, valid_to) AS (VALUES
            ('r1', 'old', TIMESTAMP '2019-01-01', TIMESTAMP '2020-01-01'),
            ('r1', 'new', TIMESTAMP '2020-01-01', CAST(NULL AS TIMESTAMP)))
    """,
}

_VALIDITY_DIMENSIONS = """
    - name: valid_from
      type: time
      expr: "TIMESTAMP '2019-01-01'"
      type_params: {time_granularity: day, validity_params: {is_start: true}}
    - name: valid_to
      type: time
      expr: "CAST(NULL AS TIMESTAMP)"
      type_params: {time_granularity: day, validity_params: {is_end: true}}
"""


def _model(name: str, entities: str, dimensions: str = "", table_name: str = "", primary_entity: str = "") -> str:
    """Return the YAML of a semantic model. With a `primary_entity`, its rows are only valid for a period."""
    dimension_items = "".join(f"\n    - {dimension}" for dimension in dimensions.split("; ") if dimension)
    return f"""\
---
semantic_model:
  name: {name}
  node_relation: {{schema_name: $source_schema, alias: three_joins_{table_name or name}}}
  {f"primary_entity: {primary_entity}" if primary_entity else ""}
  entities: [{entities}]
  dimensions:{dimension_items}{_VALIDITY_DIMENSIONS if primary_entity else "" if dimensions else " []"}
"""


_EVENTS = """\
semantic_model:
  name: events
  node_relation: {schema_name: $source_schema, alias: three_joins_events}
  defaults: {agg_time_dimension: ds}
  entities: [{name: event, type: primary, expr: event_id}, {name: order, type: foreign, expr: order_id}]
  dimensions: [{name: ds, type: time, type_params: {time_granularity: day}}]
  measures: [{name: event_total, agg: sum, expr: event_id, create_metric: true}]
---
project_configuration:
  time_spines:
    - node_relation: {schema_name: $source_schema, alias: mf_time_spine}
      primary_column: {name: ds, time_granularity: day}
"""
_CUSTOMER_KEY = "{name: customer, type: foreign, expr: customer_id}"
_TENANT = "{name: tenant, type: categorical, is_partition: true}"
_ORDERS = _model("orders", f"{{name: order, type: primary, expr: order_id}}, {_CUSTOMER_KEY}")
# An account has a country too, and it's the key for an account as well.
_CUSTOMERS = _model(
    "customers",
    "{name: customer, type: primary, expr: customer_id}, {name: account, type: unique, expr: account_id}, "
    "{name: region, type: foreign, expr: region_id}",
    "{name: country, type: categorical}; {name: tier, type: categorical}",
)
_ACCOUNT_KEY = "{name: account, type: primary, expr: account_id}"
_ACCOUNTS = _model("accounts", _ACCOUNT_KEY, "{name: country, type: categorical}")
_ACCOUNT_DETAILS = _model(
    "account_details", _ACCOUNT_KEY, "{name: segment, type: categorical, expr: account_id}", table_name="accounts"
)
_REGIONS = _model(
    "regions", "{name: region, type: primary, expr: region_id}", f"{{name: manager, type: categorical}}; {_TENANT}"
)
_REGION_LEVELS = (
    _model(
        "region_levels",
        "{name: region, type: natural, expr: region_id}",
        "{name: level, type: categorical}",
        primary_entity="region_level",
    )
    .replace("TIMESTAMP '2019-01-01'", "valid_from")
    .replace("CAST(NULL AS TIMESTAMP)", "valid_to")
)


class _EngineFactory:
    """Creates an engine for semantic models, after validating them."""

    def __init__(self, sql_client: SqlClient, source_schema: str) -> None:
        self._sql_client = sql_client
        self._source_schema = source_schema

    def create(self, *models: str) -> EhatEngine:
        contents = "".join(models).replace("$source_schema", self._source_schema)
        manifest = parse_yaml_files_to_validation_ready_semantic_manifest(
            [YamlConfigFile(filepath="three_joins.yaml", contents=contents)]
        ).semantic_manifest
        SemanticManifestValidator[PydanticSemanticManifest]().checked_validations(manifest)
        return EhatEngineTestFixture.from_parameters(self._sql_client, manifest).ehat_engine


@pytest.fixture(scope="module")
def engine_factory(  # noqa: D103
    sql_client: SqlClient, create_source_tables: bool, ehat_test_configuration: EhatTestConfiguration
) -> _EngineFactory:
    source_schema = ehat_test_configuration.ehat_source_schema
    for table_name, rows in _TABLES.items():
        sql_client.execute(
            f"CREATE OR REPLACE TABLE {source_schema}.three_joins_{table_name} AS "
            f"WITH source_rows {textwrap.dedent(rows).strip()} SELECT * FROM source_rows"
        )
    return _EngineFactory(sql_client, source_schema)


_Row = Tuple[Optional[str | int], ...]


def _check_rows(
    engine: EhatEngine,
    group_by_names: Tuple[str, ...],
    expected_rows: Tuple[_Row, ...],
    where_constraints: Tuple[str, ...] = (),
) -> None:
    for level in (SqlOptimizationLevel.O0, SqlOptimizationLevel.O5):
        result = engine.query(
            EhatQueryRequest.create(
                metric_names=("event_total",),
                group_by_names=group_by_names,
                where_constraints=where_constraints,
                sql_optimization_level=level,
                output_column_order_mode=OutputColumnOrderMode.INPUT_ORDER,
            )
        ).result_df
        if result is None or sorted(result.rows, key=str) != sorted(expected_rows, key=str):
            pytest.fail(f"With {level}, expected {expected_rows}, got {result and result.rows}")


@pytest.mark.parametrize(
    "group_by_names, where_constraints, expected_rows",
    (
        pytest.param(("order__customer__region__manager",), (), (("Ann", 1), (None, 6)), id="third_table"),
        # Not the country of the customer, who has the key of the account as well.
        pytest.param(("order__customer__account__country",), (), (("DE", 1), ("FR", 6)), id="same_name_in_two_tables"),
        pytest.param(
            ("order__customer__tier", "order__customer__account__country", "order__customer__region__manager"),
            (),
            (("gold", "DE", "Ann", 1), ("free", "FR", None, 6)),
            id="second_and_third_tables",
        ),
        pytest.param(
            ("order__customer__account__country", "order__customer__account__segment"),
            (),
            (("DE", "a1", 1), ("FR", "a2", 6)),
            id="two_third_tables_with_the_same_key",
        ),
        pytest.param((), ("{{ Dimension('order__customer__region__manager') }} IS NULL",), ((6,),), id="filter"),
        pytest.param(("region__manager",), (), (("Ann", 1), (None, 6)), id="short_name"),
    ),
)
def test_names_with_three_joins(  # noqa: D103
    engine_factory: _EngineFactory,
    group_by_names: Tuple[str, ...],
    where_constraints: Tuple[str, ...],
    expected_rows: Tuple[_Row, ...],
) -> None:
    engine = engine_factory.create(_EVENTS, _ORDERS, _CUSTOMERS, _ACCOUNTS, _ACCOUNT_DETAILS, _REGIONS)
    _check_rows(engine, group_by_names, expected_rows, where_constraints)


def test_four_joins(engine_factory: _EngineFactory) -> None:
    """The key of the fourth table is in the third one, but nothing else of it can be used."""
    regions = _model(
        "regions",
        "{name: region, type: primary, expr: region_id}, {name: manager, type: foreign, expr: manager}",
    )
    managers = _model(
        "managers", "{name: manager, type: primary, expr: manager}", "{name: tenant, type: categorical}", "regions"
    )
    engine = engine_factory.create(_EVENTS, _ORDERS, _CUSTOMERS, regions, managers)
    _check_rows(engine, ("order__customer__region__manager",), (("Ann", 1), (None, 6)))
    with pytest.raises(InvalidQueryException, match="does not match any of the available"):
        _check_rows(engine, ("order__customer__region__manager__tenant",), ())


def test_dimensions_with_a_measure(engine_factory: _EngineFactory) -> None:
    """These are in the table before, e.g. the region in `order__customer__region__has_gold` is a key of the customer."""
    last_order = "{name: last_order, type: categorical, measure: max_order, entity: customer}"
    orders = _ORDERS.replace("dimensions: []", f"dimensions: [{last_order}]").rstrip() + (
        "\n  measures: [{name: max_order, agg: max, expr: order_id}]\n"
    )
    has_gold = "{name: has_gold, type: categorical, measure: gold_customers, entity: region}"
    customers = _CUSTOMERS.replace("dimensions:", f"dimensions:\n    - {has_gold}").rstrip() + (
        "\n  measures: [{name: gold_customers, agg: any, expr: \"tier = 'gold'\"}]\n"
    )
    engine = engine_factory.create(_EVENTS, orders, customers, _REGIONS)
    _check_rows(engine, ("order__customer__region__has_gold",), ((True, 1), (False, 6)))
    _check_rows(
        engine,
        (
            "order__customer__last_order",
            "order__customer__country",
            "order__customer__region__has_gold",
            "order__customer__region__manager",
        ),
        (("o1", "US", True, "Ann", 1), ("o3", "US", False, None, 6)),
    )
    _check_rows(engine, (), ((6,),), ("NOT {{ Dimension('order__customer__region__has_gold') }}",))


def test_dimensions_from_a_metric(engine_factory: _EngineFactory) -> None:
    """These only need the key of their entity. So there can be three joins before it, as for the manager of a region."""
    regions = _REGIONS.replace("region_id}", "region_id}, {name: boss, type: foreign, expr: manager}")
    dimensions = "".join(
        f"---\ndimension:\n  name: {entity}_total\n  entity: {entity}\n  type: categorical\n  metrics: [event_total]\n"
        "  expr: event_total\n"
        for entity in ("region", "boss")
    )
    engine = engine_factory.create(_EVENTS, _ORDERS, _CUSTOMERS, regions, dimensions)
    region_total = "order__customer__region__region_total"
    boss_total = "order__customer__region__boss__boss_total"
    _check_rows(
        engine,
        (region_total, "order__customer__region__manager", boss_total),
        ((1, "Ann", 1, 1), (6, None, None, 6)),
    )
    _check_rows(engine, ("boss__boss_total",), ((1, 1), (None, 6)))
    _check_rows(engine, (), ((6,),), (f"{{{{ Dimension('{region_total}') }}}} > 1",))


@pytest.mark.parametrize("tenant_in_orders", (True, False))
def test_partition_of_third_table(engine_factory: _EngineFactory, tenant_in_orders: bool) -> None:
    """Keep the values of a customer if the region isn't in the partition of the event or the order."""
    events = _EVENTS.replace("dimensions: [", f"dimensions: [{_TENANT}, ")
    orders = _ORDERS.replace("dimensions: []", f"dimensions: [{_TENANT}]") if tenant_in_orders else _ORDERS
    _check_rows(
        engine_factory.create(events, orders, _CUSTOMERS, _REGIONS),
        ("order__customer__country", "order__customer__region__manager"),
        (("US", "Ann", 1), ("US", None, 6)),
    )


def test_partition_of_two_middle_tables(engine_factory: _EngineFactory) -> None:
    """The customer has the tenant of the event because the order has it, so a join without the region finds the same row."""
    batch = "{name: batch, type: categorical, is_partition: true, expr: \"'b1'\"}"
    customer_tenant = "{name: tenant, type: categorical, is_partition: true, expr: \"'t1'\"}"
    _check_rows(
        engine_factory.create(
            _EVENTS.replace("dimensions: [", f"dimensions: [{_TENANT}, {batch}, "),
            _ORDERS.replace("dimensions: []", f"dimensions: [{_TENANT}]"),
            _CUSTOMERS.replace("dimensions:", f"dimensions:\n    - {customer_tenant}"),
            _REGIONS.replace(_TENANT, batch),
        ),
        ("order__customer__country", "order__customer__region__manager"),
        (("US", "Ann", 1), ("US", None, 6)),
    )


def test_partition_of_second_table(engine_factory: _EngineFactory) -> None:
    """Several joins have the batch of the customer, but there it's missing if the region has another tenant."""
    event_batch = "{name: batch, type: categorical, is_partition: true, expr: \"'US'\"}"
    events = _EVENTS.replace("dimensions: [", f"dimensions: [{_TENANT}, {event_batch}, ")
    orders = _ORDERS.replace("dimensions: []", f"dimensions: [{_TENANT}]")
    batch = "{name: batch, type: categorical, is_partition: true, expr: country}"
    customers = _CUSTOMERS.replace("dimensions:", f"dimensions:\n    - {batch}")
    office = "{name: office, type: categorical, expr: manager}"
    regions = _REGIONS.replace("dimensions:", f"dimensions:\n    - {office}")
    _check_rows(
        engine_factory.create(events, orders, customers, _ACCOUNTS, regions),
        (
            "order__customer__batch",
            "order__customer__region__manager",
            "order__customer__region__office",
            "order__customer__region__tenant",
            "order__customer__account__country",
        ),
        (("US", "Ann", "Ann", "t1", "DE", 1), ("US", None, None, None, "FR", 6)),
    )


def test_validity_window_before_partition(engine_factory: _EngineFactory) -> None:
    """Two joins have the start date of the customer, and the one with the region has none if the region doesn't match."""
    customers = _model(
        "customers",
        "{name: customer, type: natural, expr: customer_id}, {name: region, type: foreign, expr: region_id}",
        "{name: country, type: categorical}",
        primary_entity="customer_version",
    )
    engine = engine_factory.create(
        _EVENTS.replace("dimensions: [", f"dimensions: [{_TENANT}, "),
        _ORDERS.replace("dimensions: []", f"dimensions: [{_TENANT}]"),
        customers,
        _REGIONS,
    )
    _check_rows(
        engine,
        ("order__customer__region__manager", "order__customer__region__tenant"),
        (("Ann", "t1", 1), (None, None, 6)),
        ("{{ TimeDimension('order__customer__valid_from', 'day') }} = '2019-01-01'",),
    )


def test_third_table_with_validity_window(engine_factory: _EngineFactory) -> None:
    """Another way to the customer, through a second table with a validity window, doesn't get in the way."""
    subscriptions = _model(
        "subscriptions",
        "{name: subscription, type: natural, expr: order_id}, {name: order, type: foreign, expr: order_id}, "
        + _CUSTOMER_KEY,
        table_name="orders",
        primary_entity="subscription_row",
    )
    _check_rows(
        engine_factory.create(_EVENTS, _ORDERS, _CUSTOMERS, _REGION_LEVELS, subscriptions),
        ("order__customer__tier", "order__customer__region__level"),
        (("gold", "new", 1), ("free", None, 6)),
    )


def test_two_tables_with_validity_windows(engine_factory: _EngineFactory) -> None:
    """Only one of them can be in a path, also if they aren't next to each other. So that isn't a path to choose either."""
    order_versions = _model(
        "order_versions",
        f"{{name: order, type: natural, expr: order_id}}, {_CUSTOMER_KEY}",
        table_name="orders",
        primary_entity="order_version",
    )
    customers = _model(
        "customers",
        "{name: customer, type: primary, expr: customer_id}, {name: account, type: foreign, expr: account_id}, "
        "{name: region, type: foreign, expr: region_id}",
    )
    owner = "{name: owner, type: foreign, expr: $column}"
    accounts = _model("accounts", f"{_ACCOUNT_KEY}, {owner.replace('$column', 'owner_id')}")
    region_levels = _REGION_LEVELS.replace("entities: [", f"entities: [{owner.replace('$column', 'level')}, ")
    engine = engine_factory.create(_EVENTS, order_versions, customers, accounts, region_levels)
    _check_rows(engine, ("owner",), (("c2", 1), ("c1", 6)))
    with pytest.raises(InvalidQueryException, match="does not match any of the available"):
        _check_rows(engine, ("order__customer__region__level",), ())


def test_role_leads_back_to_the_same_table(engine_factory: _EngineFactory) -> None:
    """An event has a buyer, and the account of the buyer has an owner, who is another customer."""
    events = _EVENTS.replace(
        "{name: order, type: foreign, expr: order_id}",
        "{name: customer, role: buyer, type: foreign, expr: customer_id}",
    )
    accounts = _model("accounts", f"{_ACCOUNT_KEY}, {{name: customer, type: foreign, expr: owner_id}}")
    _check_rows(
        engine_factory.create(events, _CUSTOMERS, accounts, _REGIONS),
        ("buyer__tier", "buyer__account__customer__tier"),
        (("gold", "free", 1), ("free", "gold", 6)),
    )
