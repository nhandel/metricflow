from __future__ import annotations

import logging

from typing_extensions import override

from ehat_semantic_interfaces.implementations.semantic_manifest import (
    PydanticSemanticManifest,
)
from ehat_semantic_interfaces.protocols import ProtocolHint
from ehat_semantic_interfaces.transformations.convert_count import ConvertCountToSumRule
from ehat_semantic_interfaces.transformations.transform_rule import (
    SemanticManifestTransformRule,
)
from ehat_semantic_interfaces.type_enums import MetricType

logger = logging.getLogger(__name__)


class FixProxyMetricsRule(ProtocolHint[SemanticManifestTransformRule[PydanticSemanticManifest]]):
    """Fixes simple metrics expr.

    Currently, we allow users to set an expr on simple metrics that just references a measure.
    This is technically allowed in the spec, but we don't actually use it to do anything as
    the expr that gets rendered will always be the referenced measure's expr. With the migration
    to the new spec where measures are removed, we are now using the metric.expr field to render
    the SQL. However, this ends up breaking old specs where the metric.expr is now being rendered
    which causes unexpected changes. This transformation will just set the expr to the measure expr
    if it exists to conform with the current behaviour.
    """

    @override
    def _implements_protocol(self) -> SemanticManifestTransformRule[PydanticSemanticManifest]:  # noqa: D102
        return self

    @staticmethod
    def transform_model(semantic_manifest: PydanticSemanticManifest) -> PydanticSemanticManifest:
        """Fixes simple metrics expr."""
        all_measures = {
            measure.name: measure
            for semantic_model in semantic_manifest.semantic_models
            for measure in semantic_model.measures
        }

        for metric in semantic_manifest.metrics:
            if metric.type != MetricType.SIMPLE:
                # Only fix simple metrics
                continue
            if metric.type_params.measure is None:
                # No measure input, so no expr to fix
                # Likely the new spec where measures are removed
                continue

            # Override the expr to the measure expr or name if it is not set.
            referenced_measure = all_measures.get(metric.type_params.measure.name)

            if referenced_measure is None:
                logger.warning(f"Measure {metric.type_params.measure.name} not found")
                continue

            # `CheckDefinitionRule` raises an error if the metric has another definition. But it can be the same before counts
            # are converted to sums. So use the aggregation that belongs to the `expr`, or the `expr` is converted twice.
            referenced_measure = ConvertCountToSumRule.convert_measure(referenced_measure)
            aggregation_params = metric.type_params.metric_aggregation_params
            if aggregation_params is not None:
                aggregation_params.agg = referenced_measure.agg
                agg_params = referenced_measure.agg_params
                aggregation_params.agg_params = agg_params.copy(deep=True) if agg_params is not None else None
            metric.type_params.expr = referenced_measure.expr or referenced_measure.name
        return semantic_manifest
