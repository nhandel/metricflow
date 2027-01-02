from __future__ import annotations

import logging

from typing_extensions import override

from ehat_semantic_interfaces.errors import ModelTransformError
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.protocols import ProtocolHint
from ehat_semantic_interfaces.transformations.transform_rule import SemanticManifestTransformRule
from ehat_semantic_interfaces.validations.metrics import (
    MetricsCountAggregationExprRule,
    MetricsPercentileAggregationRule,
)
from ehat_semantic_interfaces.validations.one_source import MetricCycleRule, OneSourceRule

logger = logging.getLogger(__name__)


class CheckDefinitionRule(ProtocolHint[SemanticManifestTransformRule[PydanticSemanticManifest]]):
    """Raises an error for what can't be checked anymore after the other transformations.

    YAML files are only validated after those. But they keep one of two definitions, and convert counts and medians.
    They also need an end for the inputs of inputs.
    """

    @override
    def _implements_protocol(self) -> SemanticManifestTransformRule[PydanticSemanticManifest]:  # noqa: D102
        return self

    @staticmethod
    def transform_model(semantic_manifest: PydanticSemanticManifest) -> PydanticSemanticManifest:  # noqa: D102
        issues = tuple(
            issue
            for rule in (
                MetricCycleRule[PydanticSemanticManifest](),
                OneSourceRule[PydanticSemanticManifest](),
                MetricsCountAggregationExprRule[PydanticSemanticManifest](),
                MetricsPercentileAggregationRule[PydanticSemanticManifest](),
            )
            for issue in rule.validate_manifest(semantic_manifest)
        )
        if issues:
            raise ModelTransformError(
                "\n".join(
                    issue.message if issue.context is None else f"{issue.context.context_str()}: {issue.message}"
                    for issue in issues
                )
            )
        return semantic_manifest
