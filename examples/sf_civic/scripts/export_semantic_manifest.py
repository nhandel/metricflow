#!/usr/bin/env python3
"""Write the semantic manifest that ehat's tests use, from the one that `dbt parse` generates.

Adds the roles in `roles.yml`, the join paths in `default_paths.yml` and the dimensions in `calculated_dimensions.yml` and
`top_level_dimensions.yml`, which dbt doesn't know. Drops empty fields and the database name, so the file is small and doesn't
depend on a warehouse. With `--check`, fails if the file in the repository is out of date instead of writing it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

EXAMPLE_DIR = Path(__file__).resolve().parent.parent
DBT_MANIFEST = EXAMPLE_DIR / "dbt_project" / "target" / "semantic_manifest.json"
DEFAULT_PATHS = EXAMPLE_DIR / "default_paths.yml"
ROLES = EXAMPLE_DIR / "roles.yml"
CALCULATED_DIMENSIONS = EXAMPLE_DIR / "calculated_dimensions.yml"
TOP_LEVEL_DIMENSIONS = EXAMPLE_DIR / "top_level_dimensions.yml"
TEST_MANIFEST = EXAMPLE_DIR.parent.parent / "tests_ehat" / "sf_civic" / "semantic_manifest.json"


def without_empty_fields(value: Any) -> Any:
    """Drop null and empty fields at every level, e.g. `{"a": 1, "b": null, "c": {}}` becomes `{"a": 1}`."""
    if isinstance(value, dict):
        fields = {key: without_empty_fields(field) for key, field in value.items()}
        return {key: field for key, field in fields.items() if field is not None and field not in ("", [], {})}
    if isinstance(value, list):
        return [without_empty_fields(item) for item in value]
    return value


def add_roles(manifest: dict[str, Any], decisions: dict[str, Any]) -> None:
    """Use roles instead of copies of a semantic model, and add links. Fails for a name that doesn't exist."""
    semantic_models = {semantic_model["name"]: semantic_model for semantic_model in manifest["semantic_models"]}
    for model_name in decisions["remove_semantic_models"]:
        manifest["semantic_models"].remove(semantic_models.pop(model_name))
    new_links = []
    for model_name, role_to_fields in decisions["entity_to_use"].items():
        entities = {entity["name"]: entity for entity in semantic_models[model_name]["entities"]}
        for role, fields in role_to_fields.items():
            entities[role].update(**fields, role=role)
            new_links.append(entities[role])
    for model_name, new_entities in decisions["add_entities"].items():
        semantic_models[model_name]["entities"] += new_entities
        new_links += new_entities
    primary_names = {
        entity["name"]
        for semantic_model in semantic_models.values()
        for entity in semantic_model.get("entities") or ()
        if entity["type"] == "primary"
    }
    for entity in new_links:
        if entity["name"] not in primary_names:
            raise ValueError(f"The role `{entity['role']}` uses `{entity['name']}`, which isn't a primary entity.")


def add_default_paths(manifest: dict[str, Any], decisions: dict[str, Any]) -> None:
    """Add the fields for join paths to semantic models, their entities and metrics. Fails for a name that doesn't exist."""
    semantic_models = {semantic_model["name"]: semantic_model for semantic_model in manifest["semantic_models"]}
    for model_name, fields in decisions.get("semantic_models", {}).items():
        semantic_model = semantic_models[model_name]
        semantic_model["no_default_path_to"] = fields.get("no_default_path_to", [])
        entities = {entity.get("role") or entity["name"]: entity for entity in semantic_model["entities"]}
        for entity_name, targets in fields.get("default_path_to", {}).items():
            entities[entity_name]["default_path_to"] = targets
    metrics = {metric["name"]: metric for metric in manifest["metrics"]}
    for metric_name, default_paths in decisions.get("metrics", {}).items():
        metrics[metric_name]["default_paths"] = default_paths


def add_calculated_dimensions(manifest: dict[str, Any], model_name_to_elements: dict[str, Any]) -> None:
    """Add dimensions with a `measure`, and the new measures, to the semantic models. Fails for a model that doesn't exist."""
    semantic_models = {semantic_model["name"]: semantic_model for semantic_model in manifest["semantic_models"]}
    for model_name, elements in model_name_to_elements.items():
        semantic_models[model_name]["measures"] += elements.get("measures", [])
        semantic_models[model_name]["dimensions"] += elements.get("dimensions", [])


def render(manifest: dict[str, Any]) -> str:
    """The manifest as JSON, with one line per semantic model, metric, dimension and saved query so that diffs are readable."""
    for semantic_model in manifest["semantic_models"]:
        relation = semantic_model["node_relation"]
        semantic_model["node_relation"] = {"alias": relation["alias"], "schema_name": relation["schema_name"]}
    time_spines = manifest["project_configuration"]["time_spines"]
    # dbt lists them in the order it finds the files, which depends on the operating system.
    time_spines.sort(key=lambda time_spine: time_spine["node_relation"]["alias"])
    for time_spine in time_spines:
        relation = time_spine["node_relation"]
        time_spine["node_relation"] = {"alias": relation["alias"], "schema_name": relation["schema_name"]}
    sections = []
    for key in ("semantic_models", "metrics", "dimensions", "saved_queries"):
        items = sorted((without_empty_fields(item) for item in manifest[key]), key=lambda item: item["name"])
        lines = ",\n".join(json.dumps(item, ensure_ascii=False) for item in items)
        sections.append(f'"{key}": [\n{lines}\n]')
    sections.append(f'"project_configuration": {json.dumps(without_empty_fields(manifest["project_configuration"]))}')
    return "{\n" + ",\n".join(sections) + "\n}\n"


def main() -> None:
    """Write or check the test manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dbt-manifest", type=Path, default=DBT_MANIFEST)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(args.dbt_manifest.read_text())
    add_roles(manifest, yaml.safe_load(ROLES.read_text()))
    add_default_paths(manifest, yaml.safe_load(DEFAULT_PATHS.read_text()))
    add_calculated_dimensions(manifest, yaml.safe_load(CALCULATED_DIMENSIONS.read_text()))
    manifest["dimensions"] = [
        document["dimension"] for document in yaml.safe_load_all(TOP_LEVEL_DIMENSIONS.read_text())
    ]
    rendered = render(manifest)
    if not args.check:
        TEST_MANIFEST.write_text(rendered)
    elif not TEST_MANIFEST.exists() or TEST_MANIFEST.read_text() != rendered:
        sys.exit(f"{TEST_MANIFEST} is out of date. Run `dbt parse`, then this script without `--check`.")


if __name__ == "__main__":
    main()
