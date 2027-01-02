"""Writes the schema of the YAML files to one JSON file, which editors can use.

Run it after a change in `schemas.py`: python -m ehat_semantic_interfaces.parsing.generate_json_schema_file
"""

from __future__ import annotations

import json
import logging
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

from ehat_semantic_interfaces.parsing import schemas

logger = logging.getLogger(__name__)

JSON_SCHEMA_PATH = Path(__file__).parent / "generated_json_schemas" / "default_explicit_schema.json"


def generate_json_schema() -> str:
    """Return one schema with all others in `definitions`."""
    definitions: Dict[str, Any] = {}  # type: ignore[misc]
    for name, schema in schemas.schema_store.items():
        definition = deepcopy(schema)
        definitions.update(definition.pop("definitions", {}))
        definitions[name] = definition

    def point_to_definitions(fields: Dict[str, Any]) -> Dict[str, Any]:  # type: ignore[misc]
        # e.g. {"$ref": "metric_schema"} -> {"$ref": "#/definitions/metric_schema"}
        reference = fields.get("$ref")
        return {**fields, "$ref": f"#/definitions/{reference}"} if reference in schemas.schema_store else fields

    json_schema = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": "ehat file schema",
        "type": "object",
        "properties": {
            "dimension": {"$ref": "top_level_dimension_schema"},
            "metric": {"$ref": "metric_schema"},
            "project_configuration": {"$ref": "project_configuration_schema"},
            "semantic_model": {"$ref": "semantic_model_schema"},
        },
        "definitions": definitions,
    }
    json_schema = json.loads(json.dumps(json_schema), object_hook=point_to_definitions)
    return json.dumps(json_schema, indent=4, sort_keys=True) + "\n"


if __name__ == "__main__":
    JSON_SCHEMA_PATH.write_text(generate_json_schema())
