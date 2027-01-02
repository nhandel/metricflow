from __future__ import annotations

import re
from typing import Literal, NoReturn, Optional

from typing_extensions import override

from ehat_semantic_interfaces.errors import ModelTransformError
from ehat_semantic_interfaces.implementations.elements.measure import PydanticMeasure
from ehat_semantic_interfaces.implementations.semantic_manifest import (
    PydanticSemanticManifest,
)
from ehat_semantic_interfaces.protocols import ProtocolHint
from ehat_semantic_interfaces.transformations.transform_rule import (
    SemanticManifestTransformRule,
)
from ehat_semantic_interfaces.type_enums import AggregationType
from ehat_semantic_interfaces.type_enums.metric_type import MetricType

ONE = "1"


class ConvertCountMetricToSumRule(ProtocolHint[SemanticManifestTransformRule[PydanticSemanticManifest]]):
    """Converts any COUNT metrics to SUM equivalent.

    This only applies to SIMPLE metrics.
    """

    TRANSFORMED_AGG_TYPE = AggregationType.SUM
    # Pattern that matches the CASE WHEN expression produced by transform_expression.
    # Used by downstream consumers (e.g. MSIToOSIConverter) to detect and re-qualify converted exprs.
    COUNT_CONVERSION_RE = re.compile(r"^CASE WHEN ([A-Za-z_][A-Za-z0-9_]*) IS NOT NULL THEN 1 ELSE 0 END$")

    @override
    def _implements_protocol(self) -> SemanticManifestTransformRule[PydanticSemanticManifest]:  # noqa: D102
        return self

    @staticmethod
    def transform_model(semantic_manifest: PydanticSemanticManifest) -> PydanticSemanticManifest:  # noqa: D102
        for metric in semantic_manifest.metrics:
            if (
                metric.type == MetricType.SIMPLE
                and metric.type_params.metric_aggregation_params is not None
                and metric.type_params.metric_aggregation_params.agg == AggregationType.COUNT
            ):
                if metric.type_params.expr is None:
                    ConvertCountMetricToSumRule._throw_missing_expr_error(
                        object_name=metric.name,
                        object_type="Metric",
                    )
                metric.type_params.expr = ConvertCountMetricToSumRule.transform_expression(metric.type_params.expr)
                metric.type_params.metric_aggregation_params.agg = ConvertCountMetricToSumRule.TRANSFORMED_AGG_TYPE
        return semantic_manifest

    @staticmethod
    def transform_expression(expr: str) -> str:
        """Transforms the expression if it is not ONE, otherwise returns the expression unchanged."""
        if expr == ONE:
            # Just leave it as SUM(1) if we want to count all
            return expr
        # `NOT`, `AND`, and `OR` bind less tightly than `IS NOT NULL`, so anything but a column name needs parentheses.
        # e.g. "a OR b" -> "CASE WHEN (a OR b) IS NOT NULL THEN 1 ELSE 0 END"
        operand = expr if expr.isidentifier() else f"({expr})"
        return f"CASE WHEN {operand} IS NOT NULL THEN 1 ELSE 0 END"

    @staticmethod
    def is_count_expression(expr: Optional[str]) -> bool:
        """Return whether a SUM of `expr` is a count, e.g. `1` or `CASE WHEN id IS NOT NULL THEN 1 ELSE 0 END`."""
        return expr is not None and (
            expr == ONE or (expr.startswith("CASE WHEN ") and expr.endswith(" IS NOT NULL THEN 1 ELSE 0 END"))
        )

    @staticmethod
    def _throw_missing_expr_error(  # noqa: D102
        object_name: str,
        object_type: Literal["Metric", "Measure"],
    ) -> NoReturn:
        raise ModelTransformError(
            f"{object_type} '{object_name}' uses a COUNT aggregation, which requires an expr to be "
            f"provided. Provide 'expr: 1' if a count of all rows is desired."
        )


class ConvertCountToSumRule(ConvertCountMetricToSumRule):
    """Converts any COUNT measures to SUM equivalent.

    This is a *legacy* behavior that will be irrelevant once measures are no longer supported.
    """

    @override
    def _implements_protocol(self) -> SemanticManifestTransformRule[PydanticSemanticManifest]:  # noqa: D102
        return self

    @staticmethod
    def transform_model(semantic_manifest: PydanticSemanticManifest) -> PydanticSemanticManifest:  # noqa: D102
        for semantic_model in semantic_manifest.semantic_models:
            for measure in semantic_model.measures_without_dimension:
                if measure.agg is AggregationType.COUNT:
                    converted_measure = ConvertCountToSumRule.convert_measure(measure)
                    measure.expr = converted_measure.expr
                    measure.agg = converted_measure.agg
        return semantic_manifest

    @staticmethod
    def convert_measure(measure: PydanticMeasure) -> PydanticMeasure:
        """Return a SUM for a COUNT, and other measures as they are. Without an `expr`, a COUNT is for all rows.

        Metrics use this for a measure that a dimension uses too, as that one stays a COUNT in the manifest.
        """
        if measure.agg is not AggregationType.COUNT:
            return measure
        return measure.copy(
            update={
                "expr": ConvertCountMetricToSumRule.transform_expression(measure.expr or ONE),
                "agg": ConvertCountMetricToSumRule.TRANSFORMED_AGG_TYPE,
            }
        )
