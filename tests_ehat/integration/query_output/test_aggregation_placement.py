"""Tests that a dimension with a `measure` belongs to the entity, and not to a semantic model that has the entity.

e.g. `is_gift` for each `order` is for any row with the key of an order. It doesn't matter which other tables have orders.
"""

from __future__ import annotations

import collections
import datetime
import logging
from collections.abc import Iterator, Sequence, Set

import duckdb
import pytest
from ehat_semantics.errors.error_classes import InvalidQueryException, UnableToSatisfyQueryError
from ehat_semantics.naming.linkable_spec_name import StructuredLinkableSpecName
from ehat_semantics.semantic_graph.builder.aggregated_dimension_subgraph import AggregatedDimensionSubgraphGenerator
from ehat_semantics.semantic_graph.lookups.manifest_object_lookup import ManifestObjectLookup
from ehat_semantics.test_helpers.config_helpers import EhatTestConfiguration

from ehat import EhatCompiler, EhatQueryError
from ehat.dataflow.builder.aggregated_dimension_joiner import AggregatedDimensionJoiner
from ehat.dataflow.dataflow_plan import DataflowPlanNode
from ehat.engine.ehat_engine import EhatEngine, EhatQueryRequest
from ehat.engine.models import Dimension
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.references import EntityReference
from ehat_semantic_interfaces.validations.semantic_manifest_validator import SemanticManifestValidator
from tests_ehat.fixtures.manifest_fixtures import EhatEngineTestFixture
from tests_ehat.fixtures.sql_clients.ddl_sql_client import SqlClientWithDDLMethods
from tests_ehat.integration.query_output.test_aggregations import (  # noqa: F401
    _YAML,
    _check_rows,
    _load_manifest,
    engine,
    fail_if_an_optimizer_fails,
    reference_database,
)

logger = logging.getLogger(__name__)

_SEPARATOR = "\n---\n"
_RETURNS = """
semantic_model:
  name: returns
  node_relation: {schema_name: $schema, alias: eh_test_agg_returns}
  defaults: {agg_time_dimension: returned_at}
  entities:
    - {name: return, type: primary, expr: return_id}
    - {name: item, type: foreign, expr: item_id}
    - {name: order, type: foreign, expr: replacement_order_id}
  dimensions: [{name: returned_at, type: time, type_params: {time_granularity: day}}]
---
metric:
  name: return_count
  type: simple
  type_params: {expr: return_id, metric_aggregation_params: {semantic_model: returns, agg: count}}
"""
_ORDER_NOTES = """
semantic_model:
  name: $name
  node_relation: {schema_name: $schema, alias: eh_test_agg_order_notes}
  entities: [{name: order, type: $type, expr: order_id}]
  dimensions: [{name: note, type: categorical}]
"""
# The names sort before and after `orders`.
_NOTES_FIRST = _ORDER_NOTES.replace("$name", "a_notes").replace("$type", "primary")
_NOTES_LAST = _ORDER_NOTES.replace("$name", "z_notes").replace("$type", "primary")
_UNIQUE_NOTES = (
    _ORDER_NOTES.replace("$name", "a_notes")
    .replace("$type", "unique")
    .replace("  entities:", "  primary_entity: note\n  entities:")
)


def _without(*model_names: str) -> str:
    """Leave out semantic models, and the metrics that need the orders."""
    documents = []
    for document in _YAML.split(_SEPARATOR):
        if any(f"semantic_model:\n  name: {name}\n" in f"{document}\n" for name in model_names):
            continue
        if "orders" in model_names and "metric:\n" in document and "items_sold" not in document:
            continue
        if "customers" in model_names:
            # There's only one way to a referrer, as it's a column of the customers.
            document = document.replace("  no_default_path_to: [referrer]\n", "")
        documents.append(document)
    return _SEPARATOR.join(documents)


class _EngineFactory:
    """Creates an engine for other semantic models on the tables in `test_aggregations`."""

    def __init__(self, sql_client: SqlClientWithDDLMethods, schema: str) -> None:
        self._sql_client = sql_client
        self._schema = schema
        self._engines: dict[str, EhatEngine] = {}

    def create(self, *yaml_documents: str) -> EhatEngine:
        yaml = _SEPARATOR.join(yaml_documents)
        if yaml not in self._engines:
            manifest = _load_manifest(yaml, self._schema, is_transformed=True)
            result = SemanticManifestValidator[PydanticSemanticManifest]().validate_semantic_manifest(manifest)
            if result.errors:
                pytest.fail(f"The manifest isn't valid: {result.errors}")
            self._engines[yaml] = EhatEngineTestFixture.from_parameters(self._sql_client, manifest).ehat_engine
        return self._engines[yaml]


@pytest.fixture(scope="module")
def engine_factory(
    engine: EhatEngine,  # noqa: F811
    ddl_sql_client: SqlClientWithDDLMethods,
    ehat_test_configuration: EhatTestConfiguration,
) -> Iterator[_EngineFactory]:
    """The fixture for the other engine creates the tables."""
    yield _EngineFactory(ddl_sql_client, ehat_test_configuration.ehat_source_schema)


_ITEMS = "items LEFT JOIN order_values USING (order_id)"
# In queries without a metric.
_ALL_ITEMS = "items FULL JOIN orders USING (order_id) LEFT JOIN order_values USING (order_id)"


@pytest.mark.parametrize(
    "yaml_documents",
    (
        (_YAML,),
        (_without("orders"),),
        (_without("orders", "customers"),),
        (_YAML, _NOTES_FIRST),
        (_YAML, _NOTES_LAST),
        (_YAML, _UNIQUE_NOTES),
        (_without("orders"), _NOTES_FIRST),
    ),
    ids=("all", "no_orders", "no_orders_or_customers", "notes_first", "notes_last", "unique_notes", "only_notes"),
)
def test_other_models_of_the_order(
    engine_factory: _EngineFactory,
    reference_database: duckdb.DuckDBPyConnection,  # noqa: F811
    yaml_documents: Sequence[str],
) -> None:
    """The result is the same without a table of orders, or with another one that only has some of them."""
    other_engine = engine_factory.create(*yaml_documents)
    for group_by_name, sql in (
        ("is_gift", f"SELECT COALESCE(is_gift, FALSE), COUNT(*) FROM {_ITEMS} GROUP BY 1"),
        ("number_of_tags", f"SELECT number_of_tags, COUNT(*) FROM {_ITEMS} GROUP BY 1"),
        ("latest_status", f"SELECT latest_status, COUNT(*) FROM {_ITEMS} GROUP BY 1"),
    ):
        rows = reference_database.execute(sql).fetchall()
        _check_rows(other_engine, rows, ("items_sold",), (f"order__{group_by_name}",))
    rows = reference_database.execute(f"SELECT COUNT(*) FROM {_ITEMS} WHERE is_gift").fetchall()
    _check_rows(other_engine, rows, ("items_sold",), (), ("{{ Dimension('order__is_gift') }}",))


def test_no_model_of_the_customer(
    engine_factory: _EngineFactory, reference_database: duckdb.DuckDBPyConnection  # noqa: F811
) -> None:
    """Only the orders have a customer, and the items are linked to those."""
    other_engine = engine_factory.create(_without("customers"))
    sql = """
        SELECT DATE_TRUNC('month', first_order_at), amount_paid, SUM(amount)
        FROM orders LEFT JOIN customer_values USING (customer_id) GROUP BY 1, 2
    """
    group_by_names: Sequence[str] = ("customer__first_order_at__month", "customer__amount_paid")
    _check_rows(other_engine, reference_database.execute(sql).fetchall(), ("revenue",), group_by_names)
    sql = """
        SELECT DATE_TRUNC('month', first_order_at), COUNT(*)
        FROM items LEFT JOIN orders USING (order_id) LEFT JOIN customer_values USING (customer_id) GROUP BY 1
    """
    group_by_names = ("order__customer__first_order_at__month",)
    _check_rows(other_engine, reference_database.execute(sql).fetchall(), ("items_sold",), group_by_names)


# An invoice has a `summary` that is calculated from the tags, and the one of an order is the note.
_TWO_SUMMARIES = """
semantic_model:
  name: invoices
  node_relation: {schema_name: $schema, alias: eh_test_agg_orders}
  entities:
    - {name: invoice, type: primary, expr: order_id}
    - {name: order, type: unique, expr: order_id}
---
semantic_model:
  name: invoice_tags
  node_relation: {schema_name: $schema, alias: eh_test_agg_tags}
  entities:
    - {name: invoice_tag, type: primary, expr: tag_id}
    - {name: invoice, type: foreign, expr: order_id}
  measures: [{name: last_tag_name, agg: max, expr: tag_name}]
  dimensions: [{name: summary, type: categorical, measure: last_tag_name, entity: invoice}]
---
semantic_model:
  name: order_notes
  node_relation: {schema_name: $schema, alias: eh_test_agg_order_notes}
  entities: [{name: order, type: primary, expr: order_id}]
  dimensions: [{name: summary, type: categorical, expr: note}]
---
semantic_model:
  name: returned_items
  node_relation: {schema_name: $schema, alias: eh_test_agg_items}
  entities:
    - {name: returned_item, type: primary, expr: item_id}
    - {name: order, type: foreign, expr: order_id}
    - {name: invoice, type: foreign, expr: order_id}
"""
_INVOICE_SUMMARIES = "(SELECT order_id, MAX(tag_name) AS summary FROM tags GROUP BY 1)"


@pytest.mark.parametrize("is_reversed", (False, True))
def test_same_name_for_another_entity(
    engine_factory: _EngineFactory,
    reference_database: duckdb.DuckDBPyConnection,  # noqa: F811
    is_reversed: bool,
) -> None:
    """The summary of an invoice is never the one of its order, also if both are in the same query."""
    other_engine = engine_factory.create(_YAML, _TWO_SUMMARIES)
    step = -1 if is_reversed else 1

    # The invoice is found through the order, so that's the same row.
    joined_items = f"items LEFT JOIN order_notes USING (order_id) LEFT JOIN orders USING (order_id) LEFT JOIN {_INVOICE_SUMMARIES} i ON i.order_id = orders.order_id"
    columns = ("note", "summary")[::step]
    names = ("order__summary", "order__invoice__summary")[::step]
    rows = reference_database.execute(
        f"SELECT {', '.join(columns)}, COUNT(*) FROM {joined_items} GROUP BY 1, 2"
    ).fetchall()
    _check_rows(other_engine, rows, ("items_sold",), names)
    for column, group_by_name, condition, where in (
        ("summary", names[step], "note = 'late'", "{{ Dimension('order__summary') }} = 'late'"),
        ("note", "order__summary", "summary = 'sale'", "{{ Dimension('order__invoice__summary') }} = 'sale'"),
    ):
        group_by_name = "order__summary" if column == "note" else "order__invoice__summary"
        sql = f"SELECT {column}, COUNT(*) FROM {joined_items} WHERE {condition} GROUP BY 1"
        _check_rows(
            other_engine, reference_database.execute(sql).fetchall(), ("items_sold",), (group_by_name,), (where,)
        )

    # Without a metric, there's a row for each item, and the invoices and orders without one.
    sql = f"""
        SELECT item_id, {', '.join(columns)} FROM items FULL JOIN order_notes USING (order_id)
        FULL JOIN orders ON items.order_id = orders.order_id
        LEFT JOIN {_INVOICE_SUMMARIES} i ON i.order_id = COALESCE(items.order_id, orders.order_id)
    """
    names = ("order__summary", "invoice__summary")[::step]
    rows = list(set(reference_database.execute(sql).fetchall()))
    _check_rows(other_engine, rows, (), ("returned_item", *names))


_ORDER_ENTITY = "    - {name: order, type: primary, expr: order_id}\n"
_ORDER_AND_INVOICE = f"{_ORDER_ENTITY}    - {{name: invoice, type: unique, expr: order_id}}\n"


@pytest.mark.parametrize("dimension_count", (1, 100))
def test_rows_of_two_entities(
    engine_factory: _EngineFactory,
    reference_database: duckdb.DuckDBPyConnection,  # noqa: F811
    dimension_count: int,
) -> None:
    """The invoices to list are the ones with `invoice` as the primary entity, also if the orders have a `unique` one.

    If several tables can be used for a join, the one with the fewest dimensions comes first. So this has both cases.
    """
    dimensions = ", ".join(f"{{name: note_{i}, type: categorical, expr: note}}" for i in range(dimension_count))
    _, invoice_tags_yaml, _, returned_items_yaml = _TWO_SUMMARIES.split(_SEPARATOR)
    other_engine = engine_factory.create(
        _YAML.replace(_ORDER_ENTITY, _ORDER_AND_INVOICE),
        # Only the orders 1 and 4 have an invoice here.
        _ORDER_NOTES.replace("$name", "invoices")
        .replace("order, type: $type", "invoice, type: primary")
        .replace("{name: note, type: categorical}", dimensions),
        invoice_tags_yaml,
        returned_items_yaml,
    )
    sql = f"""
        SELECT item_id, COALESCE(items.order_id, notes.order_id), number_of_tags, summary
        FROM items FULL JOIN orders ON items.order_id = orders.order_id
        FULL JOIN order_notes notes ON items.order_id = notes.order_id
        LEFT JOIN order_values v ON v.order_id = COALESCE(items.order_id, orders.order_id)
        LEFT JOIN {_INVOICE_SUMMARIES} i ON i.order_id = COALESCE(items.order_id, notes.order_id)
    """
    names = ("returned_item", "invoice", "order__number_of_tags", "invoice__summary")
    rows = list(set(reference_database.execute(sql).fetchall()))
    _check_rows(other_engine, rows, (), names)


def test_same_name_in_rows(
    engine_factory: _EngineFactory, reference_database: duckdb.DuckDBPyConnection  # noqa: F811
) -> None:
    """A field without an entity is the one of the order, if the row has an invoice as well."""
    (invoice_tags_yaml,) = (
        document for document in _TWO_SUMMARIES.split(_SEPARATOR) if "name: invoice_tags\n" in document
    )
    status = "    - {name: status, type: categorical}\n"
    other_engine = engine_factory.create(
        _YAML.replace(_ORDER_ENTITY, _ORDER_AND_INVOICE)
        .replace(
            status,
            f"{status}    - {{name: summary, type: categorical, measure: max_status, entity: order}}\n",
        )
        .replace(
            "    - {name: last_status,", "    - {name: max_status, agg: max, expr: status}\n    - {name: last_status,"
        ),
        invoice_tags_yaml,
    )
    for condition, sql_condition in (
        ("summary = 'pending'", "s.summary = 'pending'"),
        ("invoice__summary = 'sale'", "i.summary = 'sale'"),
    ):
        sql = f"""
            SELECT SUM(amount) FROM orders WHERE customer_id IN (
                SELECT customer_id FROM orders LEFT JOIN {_INVOICE_SUMMARIES} i USING (order_id)
                LEFT JOIN (SELECT order_id, MAX(status) AS summary FROM shipments GROUP BY 1) s USING (order_id)
                WHERE {sql_condition}
            )
        """
        where = ("EXISTS(customer__orders WHERE " + condition + ")",)
        _check_rows(other_engine, reference_database.execute(sql).fetchall(), ("revenue",), (), where)


_RETURNS_WITH_VALUES = """
    returns r LEFT JOIN items i ON r.item_id = i.item_id
    LEFT JOIN order_values replacement ON r.replacement_order_id = replacement.order_id
    LEFT JOIN order_values original ON i.order_id = original.order_id
"""


@pytest.mark.parametrize("is_reversed", (False, True))
@pytest.mark.parametrize("has_orders", (False, True))
def test_two_orders_in_a_row(
    engine_factory: _EngineFactory,
    reference_database: duckdb.DuckDBPyConnection,  # noqa: F811
    has_orders: bool,
    is_reversed: bool,
) -> None:
    """A return has an order, and another one through its item. Each name uses its own key."""
    if has_orders:
        # A customer can be the one of each order.
        returns_yaml = _RETURNS.replace("  defaults:", "  no_default_path_to: [customer, payer, referrer]\n  defaults:")
        other_engine = engine_factory.create(_YAML, returns_yaml)
    else:
        other_engine = engine_factory.create(_without("orders"), _RETURNS)
    columns = ["COALESCE(replacement.is_gift, FALSE)", "COALESCE(original.is_gift, FALSE)"]
    names = ["order__is_gift", "item__order__is_gift"]
    if is_reversed:
        columns.reverse()
        names.reverse()
    sql = f"SELECT {', '.join(columns)}, COUNT(*) FROM {_RETURNS_WITH_VALUES} GROUP BY 1, 2"
    _check_rows(other_engine, reference_database.execute(sql).fetchall(), ("return_count",), names)

    sql = f"SELECT original.number_of_tags, COUNT(*) FROM {_RETURNS_WITH_VALUES} WHERE replacement.number_of_tags > 1 GROUP BY 1"
    _check_rows(
        other_engine,
        reference_database.execute(sql).fetchall(),
        ("return_count",),
        ("item__order__number_of_tags",),
        ("{{ Dimension('order__number_of_tags') }} > 1",),
    )


@pytest.mark.parametrize(
    "group_by_names, where, sql",
    (
        # Order 77 is only in the tags.
        (
            ("order", "order__number_of_tags"),
            (),
            "SELECT order_id, number_of_tags FROM orders JOIN order_values USING (order_id)",
        ),
        (
            ("order",),
            ("{{ Dimension('order__is_gift') }}",),
            "SELECT order_id FROM orders JOIN order_values USING (order_id) WHERE is_gift",
        ),
        # The other dimension adds rows, as without a dimension with a `measure`.
        (
            ("item__sold_at__day", "order__is_gift"),
            (),
            f"SELECT DISTINCT sold_at, COALESCE(is_gift, FALSE) FROM {_ALL_ITEMS}",
        ),
        # The value belongs to the order in the result. Order 9 is only in the items, and it has a gift tag.
        (
            ("item", "order", "order__is_gift"),
            (),
            f"SELECT item_id, order_id, COALESCE(is_gift, FALSE) FROM {_ALL_ITEMS}",
        ),
        (("item", "order__number_of_tags"), (), f"SELECT DISTINCT item_id, number_of_tags FROM {_ALL_ITEMS}"),
        (
            ("item",),
            ("{{ Dimension('order__is_gift') }}",),
            f"SELECT DISTINCT item_id FROM {_ALL_ITEMS} WHERE is_gift",
        ),
        (
            ("item", "order"),
            ("NOT {{ Dimension('order__is_gift') }}",),
            f"SELECT item_id, order_id FROM {_ALL_ITEMS} WHERE NOT COALESCE(is_gift, FALSE)",
        ),
        (
            ("customer__first_order_at__month", "order__is_gift"),
            (),
            "SELECT DISTINCT DATE_TRUNC('month', first_order_at), COALESCE(is_gift, FALSE) "
            "FROM orders FULL JOIN customers USING (customer_id) "
            "LEFT JOIN order_values USING (order_id) LEFT JOIN customer_values USING (customer_id)",
        ),
        # The rows for a role are the customers. Customer 9 referred another one, but isn't in the table.
        (
            ("referrer", "referrer__number_of_referrals"),
            (),
            "SELECT customer_id, number_of_referrals FROM customers JOIN customer_values USING (customer_id)",
        ),
        (
            ("payer__amount_paid",),
            (),
            "SELECT DISTINCT amount_paid FROM customers JOIN customer_values USING (customer_id)",
        ),
        (
            ("order", "payer__amount_paid"),
            (),
            "SELECT DISTINCT order_id, amount_paid FROM orders FULL JOIN customers ON payer_id = customers.customer_id "
            "LEFT JOIN customer_values ON customer_values.customer_id = COALESCE(payer_id, customers.customer_id)",
        ),
        (
            ("order__number_of_items", "order__number_of_tags", "customer__region"),
            (),
            "SELECT DISTINCT number_of_items, number_of_tags, region "
            "FROM (SELECT * FROM orders JOIN order_values USING (order_id)) FULL JOIN customers USING (customer_id)",
        ),
    ),
)
@pytest.mark.parametrize("extra_yaml", ((), (_UNIQUE_NOTES,)), ids=("one_model", "unique_in_another"))
def test_without_metrics(
    engine_factory: _EngineFactory,
    reference_database: duckdb.DuckDBPyConnection,  # noqa: F811
    group_by_names: Sequence[str],
    where: Sequence[str],
    sql: str,
    extra_yaml: Sequence[str],
) -> None:
    """The orders are the ones in the table with a row for each order. The table with the tags never adds any."""
    other_engine = engine_factory.create(_YAML, *extra_yaml)
    _check_rows(other_engine, reference_database.execute(sql).fetchall(), (), group_by_names, where)


@pytest.mark.parametrize(
    "yaml_documents, group_by_names, where, message",
    (
        ((_without("orders"),), ("order__is_gift",), (), "`order__is_gift` .* but there is none. Add a metric"),
        (
            (_without("customers"),),
            ("customer__first_order_at",),
            (),
            "`customer__first_order_at` .* there is none. Add a",
        ),
        (
            (_YAML, _NOTES_FIRST),
            ("order__is_gift",),
            (),
            "`order__is_gift` .* but there are several: `a_notes`, `orders`. Add a metric",
        ),
        # Also if it's only in a filter.
        (
            (_YAML, _NOTES_LAST),
            ("order__note",),
            ("{{ Dimension('order__is_gift') }}",),
            "`order__is_gift` .* but there are several: `orders`, `z_notes`. Add a metric",
        ),
        # No table has an order and a product for these.
        (
            (_YAML,),
            ("order__is_gift", "product__times_sold"),
            (),
            r"no way to get `order__is_gift` \(calculated from `tags`\), `product__times_sold` \(calculated from `items`\) "
            "together .* Add a metric",
        ),
    ),
    ids=("no_orders", "no_customers", "two_models", "filter", "no_join"),
)
def test_errors_without_metrics(
    engine_factory: _EngineFactory,
    yaml_documents: Sequence[str],
    group_by_names: Sequence[str],
    where: Sequence[str],
    message: str,
) -> None:
    """The error is for the query, as the same dimension works with a metric."""
    other_engine = engine_factory.create(*yaml_documents)
    with pytest.raises(UnableToSatisfyQueryError, match=message):
        other_engine.explain(EhatQueryRequest.create(group_by_names=group_by_names, where_constraints=where))


@pytest.mark.parametrize(
    "yaml_documents, is_valid",
    (((_YAML,), True), ((_without("orders"),), False), ((_YAML, _NOTES_FIRST), False)),
    ids=("orders", "no_orders", "two_models"),
)
def test_compiler_without_metrics(yaml_documents: Sequence[str], is_valid: bool) -> None:
    """A saved query and a list of dimensions have the same result as compiling the query."""
    queries = {
        "in_group_by": "{metrics: [], group_by: [\"Dimension('order__is_gift')\"]}",
        "in_filter": """{metrics: [], group_by: [\"Entity('item')\"], where: ["{{ Dimension('order__is_gift') }}"]}""",
        "with_metric": "{metrics: [items_sold], group_by: [\"Dimension('order__is_gift')\"]}",
        "ordinary": "{metrics: [], group_by: [\"Entity('item')\"]}",
    }
    saved_queries = tuple(f"saved_query: {{name: {name}, query_params: {query}}}" for name, query in queries.items())
    manifest = _load_manifest(_SEPARATOR.join((*yaml_documents, *saved_queries)), "shop", is_transformed=False)
    compiler = EhatCompiler(manifest, "duckdb")
    name_to_query = {saved_query.name: saved_query for saved_query in compiler.saved_queries()}
    for name in queries:
        reason = name_to_query[name].unsupported_reason
        if is_valid or name in ("with_metric", "ordinary"):
            compiler.compile(saved_query=name)
            if reason is not None or len(name_to_query[name].group_by) != 1:
                pytest.fail(f"Expected that {name} is supported: {name_to_query[name]}")
            continue
        with pytest.raises(EhatQueryError) as error_info:
            compiler.compile(saved_query=name)
        if reason != error_info.value.message or "order__is_gift" not in reason:
            pytest.fail(f"Expected the error {error_info.value.message} for {name}, got {reason}")

    for metric_names, is_reachable in (((), is_valid), (("items_sold",), True)):
        result = compiler.inspect_graph(metric_names, ("order__is_gift", "item__sold_at__day"))
        names = {dimension.dim_name for dimension in result.reachable}
        unreachable = {dimension.dim_name: dimension.reason for dimension in result.unreachable}
        expected_unreachable = {} if is_reachable else {"order__is_gift": "MISSING_METRIC"}
        if unreachable != expected_unreachable or "item__sold_at__day" not in names:
            pytest.fail(f"Unexpected result with {metric_names}: {result}")


@pytest.mark.parametrize(
    "group_by_names, expected_item",
    (
        # Only the customers are missing.
        (("order__is_gift", "customer__amount_paid"), "customer__amount_paid"),
        # It isn't only one of them, as each works on its own.
        (("order__is_gift", "product__times_sold"), None),
    ),
)
def test_name_in_error(group_by_names: Sequence[str], expected_item: str | None) -> None:
    """The error has the name of the dimension that needs a metric, and not the first one in the query."""
    group_by = ", ".join(f"\"Dimension('{name}')\"" for name in group_by_names)
    saved_query = f"saved_query: {{name: some_query, query_params: {{metrics: [], group_by: [{group_by}]}}}}"
    manifest = _load_manifest(_SEPARATOR.join((_without("customers"), saved_query)), "shop", is_transformed=False)
    compiler = EhatCompiler(manifest, "duckdb")
    compiler.compile((), ("order__is_gift",))
    (resolved_query,) = compiler.saved_queries()
    with pytest.raises(EhatQueryError) as error_info:
        compiler.compile((), group_by_names)
    error = error_info.value
    if error.code != "MISSING_METRIC" or error.offending_item != expected_item:
        pytest.fail(f"Expected {expected_item}, got {error.code} {error.offending_item}")
    if resolved_query.unsupported_reason != error.message:
        pytest.fail(f"Expected {error.message}, got {resolved_query.unsupported_reason}")


def test_primary_model_is_found_once(engine: EhatEngine, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Several dimensions of an entity, also through a role, have the same table with its rows."""
    entity_names = []
    find_primary_node = AggregatedDimensionJoiner._find_primary_node

    def _find_and_record(
        self: AggregatedDimensionJoiner,
        nodes: Sequence[DataflowPlanNode],
        entity_reference: EntityReference,
        dimension_name: str,
    ) -> DataflowPlanNode:
        entity_names.append(entity_reference.element_name)
        return find_primary_node(self, nodes, entity_reference, dimension_name)

    monkeypatch.setattr(AggregatedDimensionJoiner, "_find_primary_node", _find_and_record)
    for group_by_names, expected_entity_names in (
        (("order__is_gift", "order__number_of_tags", "order__total_weight"), ["order"]),
        (("customer__amount_paid", "customer__first_order_at", "payer__amount_paid"), ["customer"]),
    ):
        entity_names.clear()
        engine.explain(EhatQueryRequest.create(group_by_names=("order", *group_by_names)))
        if sorted(entity_names) != expected_entity_names:
            pytest.fail(f"Expected {expected_entity_names} for {group_by_names}, got {entity_names}")


def test_filter_keeps_rows_without_an_order(
    engine_factory: _EngineFactory, reference_database: duckdb.DuckDBPyConnection  # noqa: F811
) -> None:
    """An item without an order isn't a gift, like `NOT EXISTS(...)`."""
    sql = "SELECT item_id, 1 FROM items LEFT JOIN order_values USING (order_id) WHERE NOT COALESCE(is_gift, FALSE)"
    rows = reference_database.execute(sql).fetchall()
    if 3 not in {row[0] for row in rows}:
        pytest.fail(f"Expected the item without an order in {rows}")
    for yaml in (_YAML, _without("orders")):
        _check_rows(
            engine_factory.create(yaml), rows, ("items_sold",), ("item",), ("NOT {{ Dimension('order__is_gift') }}",)
        )


# Only the `payer` of an order is known, and no semantic model has a plain `customer`.
_ONLY_ROLE = (
    _without("customers")
    .replace("    - {name: customer, type: foreign, expr: customer_id}\n", "")
    .replace("entity: customer}", "entity: payer}")
    .replace("entity: customer\n", "entity: payer\n")
)


@pytest.mark.parametrize(
    "yaml, expected_names, unexpected_names",
    (
        (
            _YAML,
            {"order__is_gift", "customer__amount_paid", "payer__amount_paid", "referrer__first_order_at"},
            {"tag__is_gift", "order__first_order_at"},
        ),
        (_without("orders", "customers"), {"order__is_gift"}, {"tag__is_gift"}),
        (_ONLY_ROLE, {"payer__amount_paid", "payer__first_order_at"}, {"customer__amount_paid"}),
    ),
    ids=("all", "no_orders_or_customers", "only_role"),
)
def test_listed_names(
    engine_factory: _EngineFactory, yaml: str, expected_names: Set[str], unexpected_names: Set[str]
) -> None:
    """Each way to list the names has the ones that a query accepts, and no others."""
    other_engine = engine_factory.create(yaml)
    manifest = _load_manifest(yaml, "shop", is_transformed=False)
    compiler = EhatCompiler(manifest, "duckdb")
    element_names = {
        dimension.name for model in manifest.semantic_models for dimension in model.dimensions if dimension.measure
    }
    entity_names = compiler.queryable_names().entity_names | {"customer"}
    possible_names = {f"{entity_name}__{name}" for entity_name in entity_names for name in element_names}

    accepted_names: set[str] = set()
    for metric_names in ((), *((metric.name,) for metric in manifest.metrics)):
        for name in possible_names - accepted_names:
            try:
                compiler.compile(metric_names, (name,))
            except EhatQueryError:
                continue
            accepted_names.add(name)
    if not expected_names <= accepted_names or unexpected_names & accepted_names:
        pytest.fail(f"Unexpected names: {accepted_names}")

    queryable_names = compiler.queryable_names()
    time_names = {name_and_grain.name for name_and_grain in queryable_names.time_dimension_grains}
    name_lists = {
        "queryable_names": possible_names & (queryable_names.dimension_names | time_names),
        "list_dimensions": {
            dimension.dunder_name for dimension in other_engine.list_dimensions() if dimension.measure is not None
        },
        "group_by_exists": {
            name
            for name in possible_names
            if other_engine.group_by_exists(StructuredLinkableSpecName.from_name(name, ()))
        },
    }
    for function_name, names in name_lists.items():
        if names != accepted_names:
            pytest.fail(
                f"{function_name} has {names - accepted_names}, which no query accepts, and lacks {accepted_names - names}"
            )


def test_one_name_for_each_value(engine: EhatEngine) -> None:  # noqa: F811
    """`payer__customer` is the payer again. The one who referred the payer is another customer."""
    names = {dimension.dunder_name for dimension in engine.list_dimensions(["revenue"])}
    expected_names = {"customer__amount_paid", "payer__amount_paid", "payer__referrer__amount_paid"}
    if not expected_names <= names:
        pytest.fail(f"Expected {expected_names} in {names}")
    for name in ("payer__customer__amount_paid", "payer__customer__first_order_at", "order__payer__amount_paid"):
        if name in names:
            pytest.fail(f"Unexpected {name}")
    with pytest.raises(InvalidQueryException, match="payer__customer__amount_paid"):
        engine.explain(
            EhatQueryRequest.create(metric_names=("revenue",), group_by_names=("payer__customer__amount_paid",))
        )
    # The same through another table.
    names = {dimension.dunder_name for dimension in engine.list_dimensions(["items_sold"])}
    if "order__payer__amount_paid" not in names or any("payer__customer" in name for name in names):
        pytest.fail(f"Unexpected names: {names}")


def test_each_graph_edge_once() -> None:
    """Several dimensions for the same entity, and several names of an entity, don't repeat the edges."""
    lookup = ManifestObjectLookup(_load_manifest(_YAML, "shop", is_transformed=True))
    edges = tuple(AggregatedDimensionSubgraphGenerator(lookup).generate_edges())
    repeated_edges = [edge for edge, count in collections.Counter(edges).items() if count > 1]
    if len(edges) == 0 or repeated_edges:
        pytest.fail(f"Repeated edges: {repeated_edges}")


def test_definition_in_each(engine: EhatEngine) -> None:  # noqa: F811
    """A listed `EACH(...)` has the measure of the dimension, as there's no `expr`."""
    name_to_measure: dict[str, str | None] = {}
    for group_by in engine.list_group_bys(["revenue"]):
        match group_by:
            case Dimension(groups_can_overlap=True):
                name_to_measure[group_by.name] = group_by.measure.name if group_by.measure else None
    for name, expected_measure in (
        ("EACH(customer__paid_orders.latest_status)", "last_status"),
        ("EACH(customer__paid_orders.customer__region)", None),
    ):
        if name not in name_to_measure or name_to_measure[name] != expected_measure:
            pytest.fail(f"Expected {name} with {expected_measure} in {name_to_measure}")


def test_fields_of_rows(engine: EhatEngine) -> None:  # noqa: F811
    """In the condition of an `EXISTS`, a dimension is a field of the order or its items, and not of a single tag."""
    fields = {
        collection.dunder_name: set(collection.field_names) for collection in engine.list_collections(["items_sold"])
    }
    if "tag_name" not in fields["order__tags"] or "is_gift" in fields["order__tags"]:
        pytest.fail(f"Unexpected fields of a tag: {fields['order__tags']}")
    if "order__is_gift" not in fields["product__items"] or "order__first_order_at" in fields["product__items"]:
        pytest.fail(f"Unexpected fields of an item: {fields['product__items']}")


_FILLED_REVENUE = """
metric:
  name: filled_revenue
  type: simple
  type_params:
    expr: amount
    join_to_timespine: true
    fill_nulls_with: 0
    metric_aggregation_params: {semantic_model: orders, agg: sum}
"""


def test_added_months(engine_factory: _EngineFactory) -> None:
    """A row for a month without orders isn't about an order, so every dimension is NULL there, as `order__is_big` is.

    That's different for a row without an order, such as an item. See `test_filter_keeps_rows_without_an_order`.
    """
    other_engine = engine_factory.create(
        _YAML.replace(
            "    - {name: ordered_at, type: time, type_params: {time_granularity: day}}\n",
            "    - {name: ordered_at, type: time, type_params: {time_granularity: day}}\n"
            "    - {name: is_big, type: categorical, expr: amount > 50}\n",
        ),
        _FILLED_REVENUE,
    )
    in_march = "{{ TimeDimension('metric_time', 'month') }} = '2020-03-01'"
    names = ("metric_time__month", "order__is_gift", "order__number_of_tags", "order__is_big")
    rows = ((datetime.datetime(2020, 3, 1), None, None, None, 0),)
    _check_rows(other_engine, rows, ("filled_revenue",), names, (in_march,))
    for name in ("order__is_gift", "order__is_big"):
        _check_rows(other_engine, (), ("filled_revenue",), names, (in_march, "NOT {{ Dimension('" + name + "') }}"))


_OVER_TIME = """
metric:
  name: revenue_to_date
  type: cumulative
  type_params: {cumulative_type_params: {metric: {name: revenue}}}
---
metric:
  name: revenue_of_last_month
  type: derived
  type_params: {expr: previous, metrics: [{name: revenue, offset_window: 1 month, alias: previous}]}
"""


@pytest.mark.parametrize(
    "metric_name, day, condition",
    (
        ("revenue_to_date", "2020-02-06", "ordered_at <= '2020-02-06'"),
        ("revenue_of_last_month", "2020-02-05", "ordered_at = '2020-01-05'"),
    ),
)
def test_metrics_over_time(
    engine_factory: _EngineFactory,
    reference_database: duckdb.DuckDBPyConnection,  # noqa: F811
    metric_name: str,
    day: str,
    condition: str,
) -> None:
    """Running totals and offsets use the value of the order as well."""
    sql = f"""
        SELECT CAST('{day}' AS TIMESTAMP), is_gift, SUM(amount)
        FROM orders JOIN order_values USING (order_id) WHERE {condition} GROUP BY 2
    """
    where = ("{{ TimeDimension('metric_time', 'day') }} = " + f"'{day}'",)
    _check_rows(
        engine_factory.create(_YAML, _OVER_TIME),
        reference_database.execute(sql).fetchall(),
        (metric_name,),
        ("metric_time__day", "order__is_gift"),
        where,
    )
