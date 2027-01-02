#!/usr/bin/env python3
"""Compile every case in `tests_ehat/sf_civic/cases/` with MetricFlow v2, and save the SQL.

MetricFlow v2's own converter turns our definitions into its format, so there is no second copy to keep up to date.
`tests_ehat/sf_civic/test_metricflow_v2_differences.py` runs the saved SQL and compares the rows with ehat's.

    uv run --project examples/sf_civic/metricflow_v2 python examples/sf_civic/metricflow_v2/compile_cases.py
"""

from __future__ import annotations

import copy
import json
import logging
import tempfile
from pathlib import Path
from typing import Any

import yaml
from metricflow_sql.compiler.catalog.cluster import Cluster
from metricflow_sql.compiler.catalog.semantic import SemanticCatalog
from metricflow_sql.compiler.compiler import Compiler
from metricflow_sql.converters.legacy import Converter
from metricflow_sql.objects.base import DEFAULT_NAMESPACE
from metricflow_sql.registry.memory import InMemoryRegistry
from metricflow_sql.registry.operation import Batch, Insert
from metricflow_sql.schemas.bundle import Bundle, bundle_dialect, bundle_normalization_strategy, load_bundle

logger = logging.getLogger(__name__)

TEST_DIRECTORY = Path(__file__).resolve().parents[3] / "tests_ehat" / "sf_civic"
CALCULATED_DIMENSIONS = Path(__file__).resolve().parents[1] / "calculated_dimensions.yml"
# The test replaces this name with the schema that holds the made-up rows.
SCHEMA = "sf_civic_source"
DIALECT = "duckdb"


def _group_by_item(name: str) -> str:
    """Write a group-by item the way a saved query does, e.g. `metric_time__day` -> `TimeDimension('metric_time', 'day')`."""
    if "(" in name:
        return name
    prefix, _, grain = name.partition("__")
    return f"TimeDimension('metric_time', '{grain}')" if prefix == "metric_time" else f"Dimension('{name}')"


def _order_by_item(name: str, metric_names: list[str]) -> str:
    """Write a name to order by the way a saved query does, e.g. `-bookings` -> `Metric('bookings').descending(True)`."""
    item_name = name.removeprefix("-")
    item = f"Metric('{item_name}')" if item_name in metric_names else _group_by_item(item_name)
    return f"{item}.descending({name.startswith('-')})"


def _as_saved_query(case: dict[str, Any], saved_queries: dict[str, Any]) -> dict[str, Any]:
    """The case as a saved query, which is the only kind of query the converter reads."""
    if "saved_query" in case:
        if {"where", "time_range", "order_by", "limit"} & case.keys():
            raise ValueError(f"{case['name']}: changes to a saved query aren't passed on to MetricFlow v2 yet.")
        return {**copy.deepcopy(saved_queries[case["saved_query"]]), "name": case["name"]}
    filters = list(case.get("where", ()))
    if "time_range" in case:
        start, end = case["time_range"]
        day = "{{ TimeDimension('metric_time', 'day') }}"
        filters += [f"{day} >= '{start}'", f"{day} <= '{end}'"]
    metric_names = case.get("metrics", [])
    return {
        "name": case["name"],
        "exports": [],
        "tags": [],
        "query_params": {
            "metrics": metric_names,
            "group_by": [_group_by_item(name) for name in case.get("group_by", ())],
            "order_by": [_order_by_item(name, metric_names) for name in case.get("order_by", ())],
            "limit": case.get("limit"),
            "where": {"where_filters": [{"where_sql_template": f} for f in filters]} if filters else None,
        },
    }


def _with_copies_for_roles(semantic_models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace each role with a copy of the semantic model that it links to, since MetricFlow v2 doesn't know roles.

    For example, `origin_station` becomes an entity with its own copy of the stations.
    """
    without_roles = copy.deepcopy(semantic_models)
    role_to_entity_name: dict[str, str] = {}
    for semantic_model in without_roles:
        for entity in semantic_model.get("entities", ()):
            if "role" in entity:
                role = entity.pop("role")
                if role_to_entity_name.setdefault(role, entity["name"]) != entity["name"]:
                    raise ValueError(f"The role `{role}` is for different entities, so it needs several copies.")
                entity["name"] = role
    copies = []
    for role, entity_name in role_to_entity_name.items():
        original = next(
            semantic_model
            for semantic_model in semantic_models
            if any(entity["name"] == entity_name and entity["type"] == "primary" for entity in semantic_model.get("entities", ()))
        )
        model_copy = {**copy.deepcopy(original), "name": f"{original['name']}_as_{role}", "measures": []}
        model_copy["entities"] = [
            {**entity, "name": role} if entity["name"] == entity_name else entity
            for entity in model_copy["entities"]
            if "role" not in entity
        ]
        copies.append(model_copy)
    return without_roles + copies


def _build_compiler(fragment: dict[str, Any]) -> Compiler:
    with tempfile.TemporaryDirectory() as directory:
        (Path(directory) / "fragment.json").write_text(json.dumps(fragment))
        bundle = Bundle.from_directory(Path(directory))
        strategy = bundle_normalization_strategy(bundle)
        registry = InMemoryRegistry(dialect=bundle_dialect(bundle), normalization_strategy=strategy)
        registry.apply(Batch([Insert(item) for item in load_bundle(bundle, strategy)]))
    return Compiler(
        cluster=Cluster({"metrics": SemanticCatalog(registry)}, normalization_strategy=strategy),
        catalog="metrics",
        db=DEFAULT_NAMESPACE,
        normalization_strategy=strategy,
    )


def compile_cases() -> dict[str, dict[str, str]]:
    """Return each case's SQL, or the reason there isn't any."""
    manifest = json.loads((TEST_DIRECTORY / "semantic_manifest.json").read_text())
    cases = [
        case for path in sorted((TEST_DIRECTORY / "cases").glob("*.yaml")) for case in yaml.safe_load(path.read_text())
    ]
    manifest["semantic_models"] = _with_copies_for_roles(manifest["semantic_models"])
    for item in (*manifest["semantic_models"], *manifest["project_configuration"]["time_spines"]):
        alias = item["node_relation"]["alias"]
        item["node_relation"] = {"alias": alias, "schema_name": SCHEMA, "relation_name": f"{SCHEMA}.{alias}"}

    # MetricFlow v2 doesn't know dimensions that are calculated from many rows, or the measures that are only for those.
    calculated_dimensions = yaml.safe_load(CALCULATED_DIMENSIONS.read_text())
    for semantic_model in manifest["semantic_models"]:
        added_measures = calculated_dimensions.get(semantic_model["name"], {}).get("measures", ())
        added_names = {measure["name"] for measure in added_measures}
        semantic_model["measures"] = [
            measure for measure in semantic_model.get("measures", ()) if measure["name"] not in added_names
        ]
        semantic_model["dimensions"] = [
            dimension for dimension in semantic_model.get("dimensions", ()) if "measure" not in dimension
        ]

    saved_queries = {query["name"]: query for query in manifest["saved_queries"]}
    # A saved query has no way to ask for only the first and last value.
    convertible_cases = [case for case in cases if not case.get("min_max_only")]
    manifest["saved_queries"] = [_as_saved_query(case, saved_queries) for case in convertible_cases]
    conversion = Converter(manifest, "sf_civic", DIALECT, convert_saved_queries=True).convert()
    compiler = _build_compiler(conversion.fragment)

    reasons = {warning.path: warning.message for warning in conversion.warnings}

    results: dict[str, dict[str, str]] = {}
    for case in cases:
        name = case["name"]
        if name not in conversion.queries:
            results[name] = {
                "not_compiled": reasons.get(f"saved query '{name}'", "A saved query can't express this case.")
            }
            continue
        try:
            compiled = compiler.compile(conversion.queries[name], input_dialect=DIALECT, output_dialect=DIALECT)
            results[name] = {"sql": compiled.out_sql}
        except Exception as error:  # Any failure is a result to record here, not a reason to stop.
            results[name] = {"not_compiled": " ".join(str(error).split())[:300]}
    return results


def main() -> None:
    """Write the compiled cases next to the tests."""
    logging.basicConfig(level=logging.ERROR)
    results = compile_cases()
    output_path = TEST_DIRECTORY / "metricflow_v2_sql.json"
    output_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    compiled_count = sum("sql" in result for result in results.values())
    print(f"MetricFlow v2 compiled {compiled_count} of {len(results)} cases. Wrote {output_path}")


if __name__ == "__main__":
    main()
