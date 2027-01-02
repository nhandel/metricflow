"""Tests that `sum_boolean`, which doesn't exist anymore, is an error with the replacement in it."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence

import pytest

from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.parsing.dir_to_model import (
    SemanticManifestBuildResult,
    parse_yaml_files_to_validation_ready_semantic_manifest,
)
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from ehat_semantic_interfaces.validations.semantic_manifest_validator import SemanticManifestValidator
from tests_ehat_semantic_interfaces.example_project_configuration import (
    EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE,
)

logger = logging.getLogger(__name__)

_MODEL: Mapping[str, object] = {
    "name": "tags",
    "node_relation": {"schema_name": "shop", "alias": "tags"},
    "defaults": {"agg_time_dimension": "tagged_at"},
    "entities": [{"name": "tag", "type": "primary", "expr": "tag_id"}],
    "dimensions": [
        {"name": "tagged_at", "type": "time", "type_params": {"time_granularity": "day"}},
        {"name": "tag_name", "type": "categorical"},
    ],
}
_IS_GIFT = "tag_name = 'gift' OR color = 'red'"
_SUM_OF_IS_GIFT = {"agg": "sum", "expr": f"CASE WHEN {_IS_GIFT} THEN 1 ELSE 0 END"}


def _build(
    measures: Sequence[Mapping[str, object]], metrics: Sequence[Mapping[str, object]]
) -> SemanticManifestBuildResult:
    """Load the definitions as YAML, which JSON is as well."""
    documents = (
        {"semantic_model": {**_MODEL, "measures": [*measures]}},
        *({"metric": metric} for metric in metrics),
    )
    return parse_yaml_files_to_validation_ready_semantic_manifest(
        [
            EXAMPLE_PROJECT_CONFIGURATION_YAML_CONFIG_FILE,
            YamlConfigFile(filepath="shop.yaml", contents="\n---\n".join(json.dumps(x, indent=2) for x in documents)),
        ],
        raise_issues_as_exceptions=False,
    )


def _create_metric(agg: str, **type_params: object) -> Mapping[str, object]:
    return {
        "name": "gifts",
        "type": "simple",
        "type_params": {"metric_aggregation_params": {"semantic_model": "tags", "agg": agg}, **type_params},
    }


@pytest.mark.parametrize(
    "measures, metrics, expected_problems",
    (
        (
            ({"name": "gift_tags", "agg": "sum_boolean", "expr": _IS_GIFT},),
            (),
            (
                "Measure `gift_tags` in semantic model `tags` has `agg: sum_boolean`, which doesn't exist anymore. For the same "
                f"numbers, use `agg: sum` with `expr: CASE WHEN {_IS_GIFT} THEN 1 ELSE 0 END`. To leave out groups without a "
                f"match, use `agg: count` without an `expr` and with `where: {_IS_GIFT}`.",
            ),
        ),
        # Without an `expr`, it's the column with the name. All measures with a problem are in the message.
        (
            (
                {"name": "is_gift", "agg": "SUM_BOOLEAN"},
                {"name": "tag_count", "agg": "count"},
                {"name": "heavy_gifts", "agg": "sum_boolean", "expr": "weight > 2", "where": _IS_GIFT},
            ),
            (),
            (
                "Measure `is_gift` in semantic model `tags` has `agg: sum_boolean`, which doesn't exist anymore. For the same "
                "numbers, use `agg: sum` with `expr: CASE WHEN is_gift THEN 1 ELSE 0 END`. To leave out groups without a match, "
                "use `agg: count` without an `expr` and with `where: is_gift`.",
                "Measure `heavy_gifts` in semantic model `tags` has `agg: sum_boolean`, which doesn't exist anymore. For the "
                "same numbers, use `agg: sum` with `expr: CASE WHEN weight > 2 THEN 1 ELSE 0 END`. To leave out groups without a "
                f"match, use `agg: count` without an `expr` and with `where: ({_IS_GIFT}) AND (weight > 2)`.",
            ),
        ),
        (
            (),
            (_create_metric("sum_boolean", expr=_IS_GIFT),),
            (
                "Metric `gifts` has `agg: sum_boolean`, which doesn't exist anymore. For the same numbers, use `agg: sum` with "
                f"`expr: CASE WHEN {_IS_GIFT} THEN 1 ELSE 0 END`. To leave out groups without a match, use `agg: count` with "
                f"`expr: 1`, and a `filter` on dimensions that says the same as `{_IS_GIFT}`.",
            ),
        ),
    ),
)
def test_replacement(
    measures: Sequence[Mapping[str, object]],
    metrics: Sequence[Mapping[str, object]],
    expected_problems: Sequence[str],
) -> None:
    """The message is the same for YAML and for JSON, such as the manifest from `dbt parse`."""
    (error,) = _build(measures, metrics).issues.errors
    assert error.message == "\n".join(expected_problems)

    valid_manifest = json.loads(_build((), ()).semantic_manifest.json())
    valid_manifest["semantic_models"][0]["measures"] = measures
    valid_manifest["metrics"] = metrics
    with pytest.raises(ValueError) as exception_info:
        PydanticSemanticManifest.parse_raw(json.dumps(valid_manifest))
    for problem in expected_problems:
        assert problem in str(exception_info.value)


@pytest.mark.parametrize(
    "measure, metric",
    (
        ({"name": "gift_tags", "create_metric": True, **_SUM_OF_IS_GIFT}, None),
        ({"name": "gift_tags", "agg": "count", "where": _IS_GIFT, "create_metric": True}, None),
        (None, _create_metric("sum", expr=_SUM_OF_IS_GIFT["expr"])),
        (None, {**_create_metric("count", expr="1"), "filter": "{{ Dimension('tag__tag_name') }} = 'gift'"}),
    ),
)
def test_replacement_is_valid(measure: Mapping[str, object] | None, metric: Mapping[str, object] | None) -> None:
    """What the message says works."""
    result = _build((measure,) if measure else (), (metric,) if metric else ())
    assert result.issues.errors == ()
    validator = SemanticManifestValidator[PydanticSemanticManifest]()
    assert validator.validate_semantic_manifest(result.semantic_manifest).errors == ()


def test_malformed_definitions() -> None:
    """Something else that's wrong still has its own error."""
    for measures, metrics, message in (
        (("gift_tags",), (), "is not of type 'object'"),
        ((), ({"name": "gifts", "type": "simple", "type_params": "sum_boolean"},), "is not of type 'object'"),
        (({"name": "gift_tags", "agg": "sum_bool"},), (), "'sum_bool' is not one of"),
    ):
        errors = _build(measures, metrics).issues.errors  # type: ignore[arg-type]
        assert any(message in error.message for error in errors), errors
