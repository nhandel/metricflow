"""A field that ehat doesn't know is an error at every level, as it would be ignored otherwise."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional, Sequence, Set, Tuple, Type

import pytest

from ehat_pydantic_shim import BaseModel, ValidationError
from ehat_semantic_interfaces.implementations.filters.where_filter import PydanticWhereFilterIntersection
from ehat_semantic_interfaces.implementations.metadata import PydanticMetadata
from ehat_semantic_interfaces.implementations.metric import PydanticMetricTimeWindow
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.implementations.semantic_version import PydanticSemanticVersion
from ehat_semantic_interfaces.parsing import schemas
from ehat_semantic_interfaces.parsing.dir_to_model import (
    parse_directory_of_yaml_files_to_semantic_manifest,
    parse_yaml_files_to_semantic_manifest,
)
from ehat_semantic_interfaces.parsing.generate_json_schema_file import JSON_SCHEMA_PATH, generate_json_schema
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from ehat_semantic_interfaces.parsing.parse_errors import find_parse_problems
from tests_ehat_semantic_interfaces.example_project_configuration import EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE

logger = logging.getLogger(__name__)

_MADE_UP_NAME = "made_up_field"
# The name of each list in a manifest, and the schema of its items in YAML.
_FIELD_TO_SCHEMA: Mapping[str, Mapping[str, Any]] = {  # type: ignore[misc]
    "semantic_models": schemas.semantic_model_schema,
    "metrics": schemas.metric_schema,
    "project_configuration": schemas.project_configuration_schema,
    "saved_queries": schemas.saved_query_schema,
    "dimensions": schemas.top_level_dimension_schema,
}
# These are written as text in YAML, or ehat writes them, so the schema for YAML doesn't have their fields.
_CLASSES_WITHOUT_SCHEMA: Set[Type[BaseModel]] = {
    PydanticMetadata,
    PydanticMetricTimeWindow,
    PydanticSemanticVersion,
    PydanticWhereFilterIntersection,
}
# The fields that are only in JSON.
_FIELDS_WITHOUT_SCHEMA = {
    ("semantic_models", "entities"): {"description"},
    ("metrics", "type_params"): {"input_measures"},
    ("metrics", "type_params", "metric_aggregation_params"): {"where"},
    ("project_configuration",): {"dsi_package_version"},
}


def _find_levels(
    model: Type[BaseModel], skipped_classes: Set[Type[BaseModel]], path: Tuple[str, ...] = ()
) -> Iterator[Tuple[Tuple[str, ...], Type[BaseModel]]]:
    """Find all places in a manifest that have fields, by the classes."""
    yield path, model
    for field in model.__fields__.values():
        field_type = field.type_
        if field_type in skipped_classes or not isinstance(field_type, type) or not issubclass(field_type, BaseModel):
            continue
        yield from _find_levels(field_type, skipped_classes, (*path, field.alias))


_LEVELS = tuple(_find_levels(PydanticSemanticManifest, skipped_classes=set()))
_LEVELS_IN_YAML = tuple(
    (path, model)
    for path, model in _find_levels(PydanticSemanticManifest, skipped_classes=_CLASSES_WITHOUT_SCHEMA)
    if path and path[-1] != "input_measures"
)


def _name_level(level: object) -> Optional[str]:
    match level:
        case tuple():
            return ".".join(level) or "manifest"
    return None


def test_levels() -> None:
    """The other tests are only useful if the levels are found."""
    paths = {path for path, _ in _LEVELS}
    assert {
        (),
        ("metrics", "type_params", "cumulative_type_params", "metric"),
        ("metrics", "type_params", "metric_aggregation_params", "non_additive_dimension"),
        ("project_configuration", "time_spines", "primary_column"),
        ("semantic_models", "dimensions", "type_params", "validity_params"),
        ("dimensions", "config"),
        ("saved_queries", "exports", "config"),
    } <= paths


@pytest.mark.parametrize("path, model", _LEVELS, ids=_name_level)
def test_json(path: Sequence[str], model: Type[BaseModel]) -> None:  # noqa: D103
    fields: Dict[str, Any] = {_MADE_UP_NAME: 1}  # type: ignore[misc]
    parent_model: Type[BaseModel] = PydanticSemanticManifest
    shapes = []
    for name in path:
        field = next(field for field in parent_model.__fields__.values() if field.alias == name)
        shapes.append(field.shape)
        parent_model = field.type_
    for name, shape in zip(reversed(path), reversed(shapes)):
        # 1 is for a single object, and others are lists.
        fields = {name: fields if shape == 1 else [fields]}

    with pytest.raises(ValidationError) as error_info:
        PydanticSemanticManifest.parse_raw(json.dumps(fields))

    problems = [str(problem) for problem in find_parse_problems(error_info.value, fields)]
    names = [field.alias for field in model.__fields__.values()]
    (message,) = (problem for problem in problems if f"unknown field `{_MADE_UP_NAME}`" in problem)
    assert all(f"`{name}`" in message for name in names) or "Did you mean" in message


def _get_schema(path: Sequence[str]) -> Mapping[str, Any]:  # type: ignore[misc]
    """Return the schema at the path."""
    id_to_schema = {schema["$id"]: schema for schema in schemas.schema_store.values()}
    schema = _FIELD_TO_SCHEMA[path[0]]
    for name in (*path[1:], None):
        while "properties" not in schema:
            if "$ref" in schema:
                reference = schema["$ref"]
                schema = schemas.schema_store.get(reference) or id_to_schema[reference]
            elif "items" in schema:
                schema = schema["items"]
            else:
                # e.g. an input is a name or an object.
                schema = next(item for item in schema["oneOf"] if item.get("type") != "string")
        if name is not None:
            schema = schema["properties"][name]
    return schema


@pytest.mark.parametrize("path, model", _LEVELS_IN_YAML, ids=_name_level)
def test_yaml_schema_has_same_fields_as_class(path: Tuple[str, ...], model: Type[BaseModel]) -> None:
    """If the schema had another field, it would be ignored. If it didn't have one, nobody could use it."""
    schema = _get_schema(path)
    assert schema["additionalProperties"] is False
    names = {field.alias for field in model.__fields__.values()}
    assert set(schema["properties"]) == names - {"metadata"} - _FIELDS_WITHOUT_SCHEMA.get(path, set())


def test_all_schemas_are_for_known_types() -> None:
    """A typo in the name of a keyword turns a check off, e.g. `type:` instead of `type`."""
    keywords = {"$id", "$ref", "type", "enum", "properties", "items", "required", "pattern", "additionalProperties"}
    keywords |= {"oneOf", "anyOf", "not", "propertyNames", "definitions"}

    def check(schema: Mapping[str, Any]) -> None:  # type: ignore[misc]
        assert set(schema) <= keywords
        for child in (
            *schema.get("properties", {}).values(),
            *schema.get("definitions", {}).values(),
            *schema.get("oneOf", ()),
            *schema.get("anyOf", ()),
            *((schema["items"],) if "items" in schema else ()),
        ):
            check(child)

    for schema in schemas.schema_store.values():
        check(schema)


def test_generated_schema_is_current() -> None:
    """If this fails, run `python -m ehat_semantic_interfaces.parsing.generate_json_schema_file`."""
    assert JSON_SCHEMA_PATH.read_text() == generate_json_schema()


_YAML = """\
semantic_model:
  name: orders
  node_relation: {schema_name: shop, alias: orders}
  defaults: {agg_time_dimension: ordered_at}
  entities:
    - name: order
      type: primary
  dimensions:
    - name: ordered_at
      type: time
      type_params: {time_granularity: day}
---
metric:
  name: revenue
  type: simple
  type_params:
    metric_aggregation_params: {semantic_model: orders, agg: sum}
    expr: amount
---
metric:
  name: running
  type: cumulative
  type_params:
    cumulative_type_params:
      metric:
        name: revenue
        filter: "{{ Dimension('order__country') }} = 'US'"
---
dimension:
  name: order_size
  entity: order
  type: categorical
  metrics: [revenue]
  expr: revenue > 100
"""


def _find_problems(yaml: str) -> Sequence[Tuple[str, Optional[int]]]:
    """Return the message and the line of each error."""
    result = parse_yaml_files_to_semantic_manifest(
        [EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE, YamlConfigFile(filepath="shop.yml", contents=yaml)]
    )
    return [
        (issue.message, issue.context.line_number if issue.context is not None else None)
        for issue in result.issues.all_issues
    ]


@pytest.mark.parametrize(
    "old, new, message, line_number",
    (
        (
            "        filter: ",
            "        fliter: ",
            "metric `running`, input `revenue`: unknown field `fliter`. Did you mean `filter`?",
            27,
        ),
        (
            "      type: primary",
            "      tpye: primary",
            "semantic model `orders`, entity `order`: unknown field `tpye`.",
            7,
        ),
        ("  type: cumulative", "  __type__: 1", "metric `running`: unknown field `__type__`. Did you mean `type`?", 22),
        (
            "    expr: amount",
            "    sql: amount",
            "metric `revenue`, `type_params`: unknown field `sql`. Use one of: ",
            18,
        ),
        (
            "  metrics: [revenue]",
            "  metric: [revenue]",
            "dimension `order_size`: unknown field `metric`. Did you mean `metrics`?",
            33,
        ),
        # Nothing reads these, and the schema had them.
        ("      type: primary", "      type: primary\n      entity: orders", "unknown field `entity`. Use one of", 8),
        ("agg: sum}", "agg: sum, window: 7 days}", "unknown field `window`. Use one of: ", 17),
    ),
)
def test_yaml(old: str, new: str, message: str, line_number: int) -> None:  # noqa: D103
    assert _find_problems(_YAML) == []
    ((actual_message, actual_line_number),) = _find_problems(_YAML.replace(old, new))
    assert message in actual_message
    assert actual_line_number == line_number


def test_meta_has_free_keys(tmp_path: Path) -> None:
    """Only `meta` does. The manifest can also be written, which used to fail for an object in an object."""
    config = "  config:\n    meta: {owner: me, tests: [{kind: unique, options: {is_strict: true}}]}\n"
    yaml = _YAML.replace("  type: cumulative\n", f"  type: cumulative\n{config}")
    manifest = parse_yaml_files_to_semantic_manifest(
        [EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE, YamlConfigFile(filepath="shop.yml", contents=yaml)]
    ).semantic_manifest
    (metric,) = (metric for metric in manifest.metrics if metric.name == "running")
    assert metric.config is not None
    assert metric.config.meta == {"owner": "me", "tests": [{"kind": "unique", "options": {"is_strict": True}}]}
    assert PydanticSemanticManifest.parse_raw(manifest.json()) == manifest

    ((message, _),) = _find_problems(yaml.replace("    meta: ", "    mta: "))
    assert message == "metric `running`, `config`: unknown field `mta`. Did you mean `meta`?"


@pytest.mark.parametrize(
    "old, new, message",
    (
        (
            "    expr: amount",
            "    expr: amount\n    expr: 1",
            "`expr` is there twice, on lines 18 and 19. Keep one of them",
        ),
        ("    - name: order\n", "    - name: order\n      name: shop\n", "`name` is there twice, on lines 6 and 7."),
        (
            "  type: cumulative\n",
            "  type: cumulative\n  config: {meta: {owner: me, owner: you}}\n",
            "`owner` is there twice, on lines 23 and 23.",
        ),
        (
            "---\nmetric:\n  name: running",
            "metric:\n  name: running",
            "`metric` is there twice, on lines 13 and 19. Keep one of them, or write `---` between them",
        ),
        (
            "  metrics: [revenue]",
            "  metrics: [revenue]\n  metrics: []",
            "`metrics` is there twice, on lines 33 and 34. Keep one of them",
        ),
    ),
)
def test_repeated_key_in_yaml(old: str, new: str, message: str) -> None:  # noqa: D103
    ((actual_message, _),) = _find_problems(_YAML.replace(old, new))
    assert message in actual_message


def test_anchor_in_yaml() -> None:
    """Replacing a key of an anchor isn't a repeated key, and one document can have two anchors."""
    yaml = """\
metric:
  name: revenue
  type: simple
  type_params:
    metric_aggregation_params: &orders {semantic_model: orders, agg: sum}
    expr: amount
---
metric:
  name: first_order
  type: simple
  config: {meta: {first: &first {a: 1}, second: &second {b: 2}, both: {<<: [*first, *second], a: 3}}}
  type_params:
    metric_aggregation_params: {semantic_model: orders, agg: min}
    expr: amount
"""
    manifest = parse_yaml_files_to_semantic_manifest(
        [EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE, YamlConfigFile(filepath="shop.yml", contents=yaml)]
    ).semantic_manifest
    assert manifest.metrics[1].config is not None
    assert manifest.metrics[1].config.meta["both"] == {"a": 3, "b": 2}


def test_repeated_merge_key_in_yaml() -> None:
    """If both mappings have a key, one of the values would be ignored."""
    yaml = _YAML.replace("  type: cumulative\n", "  type: cumulative\n  <<: {label: a}\n  <<: {label: b}\n")
    ((message, _),) = _find_problems(yaml)
    assert (
        "`<<` is there twice, on lines 23 and 24. Keep one of them, with a list such as `<<: [*first, *second]`"
        in message
    )


def test_repeated_key_in_json() -> None:  # noqa: D103
    metric = '{"name": "revenue", "type": "simple", "type_params": {"expr": "a", "expr": "b"}}'
    with pytest.raises(ValidationError, match="`expr` is there twice. Keep one of them"):
        PydanticSemanticManifest.parse_raw(f'{{"semantic_models": [], "metrics": [{metric}]}}')


@pytest.mark.parametrize(
    "template_mapping, expected_expr",
    (
        (None, "price$usd * $1 + $$5$$"),
        ({"column": "amount"}, None),
        ({"usd": "_in_dollars"}, None),
    ),
)
def test_dollar_sign(tmp_path: Path, template_mapping: Optional[Dict[str, str]], expected_expr: Optional[str]) -> None:
    """It's only replaced if there's something to replace it with."""
    (tmp_path / "project.yaml").write_text(EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE.contents)
    (tmp_path / "shop.yaml").write_text(_YAML.replace("expr: amount", "expr: price$usd * $1 + $$5$$"))
    if expected_expr is None:
        # A name that isn't in the mapping is still an error.
        with pytest.raises((KeyError, ValueError)):
            parse_directory_of_yaml_files_to_semantic_manifest(str(tmp_path), template_mapping=template_mapping)
        return
    manifest = parse_directory_of_yaml_files_to_semantic_manifest(str(tmp_path)).semantic_manifest
    assert manifest.metrics[0].type_params.expr == expected_expr


def test_dollar_sign_with_mapping(tmp_path: Path) -> None:  # noqa: D103
    (tmp_path / "project.yaml").write_text(EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE.contents)
    (tmp_path / "shop.yaml").write_text(_YAML.replace("expr: amount", "expr: $column * $$1"))
    manifest = parse_directory_of_yaml_files_to_semantic_manifest(
        str(tmp_path), template_mapping={"column": "amount"}
    ).semantic_manifest
    assert manifest.metrics[0].type_params.expr == "amount * $1"
