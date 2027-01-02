from __future__ import annotations

from typing import List, Optional

import pytest

from ehat_semantic_interfaces.implementations.elements.dimension import (
    PydanticDimension,
    PydanticDimensionTypeParams,
)
from ehat_semantic_interfaces.implementations.elements.entity import PydanticEntity
from ehat_semantic_interfaces.implementations.elements.measure import PydanticMeasure
from ehat_semantic_interfaces.implementations.filters.where_filter import (
    PydanticWhereFilter,
    PydanticWhereFilterIntersection,
)
from ehat_semantic_interfaces.implementations.metric import (
    PydanticConstantPropertyInput,
    PydanticConversionTypeParams,
    PydanticMetric,
    PydanticMetricAggregationParams,
    PydanticMetricInput,
    PydanticMetricInputMeasure,
    PydanticMetricTimeWindow,
    PydanticMetricTypeParams,
)
from ehat_semantic_interfaces.implementations.semantic_manifest import (
    PydanticSemanticManifest,
)
from ehat_semantic_interfaces.test_utils import (
    metric_with_guaranteed_meta,
    semantic_model_with_guaranteed_meta,
)
from ehat_semantic_interfaces.transformations.semantic_manifest_transformer import (
    PydanticSemanticManifestTransformer,
)
from ehat_semantic_interfaces.type_enums import (
    AggregationType,
    DimensionType,
    EntityType,
    MetricType,
    TimeGranularity,
)
from ehat_semantic_interfaces.validations.metrics import ConversionMetricRule
from ehat_semantic_interfaces.validations.semantic_manifest_validator import (
    SemanticManifestValidator,
)
from tests_ehat_semantic_interfaces.example_project_configuration import EXAMPLE_PROJECT_CONFIGURATION
from tests_ehat_semantic_interfaces.validations.validation_test_utils import check_error_in_issues

BASE_MEASURE_NAME = "base_measure"
CONVERSION_MEASURE_NAME = "conversion_measure"
ENTITY_NAME = "entity"
INVALID_ENTITY_NAME = "bad_entity"
INVALID_MEASURE_NAME = "invalid_measure"
DEFAULT_WINDOW = PydanticMetricTimeWindow.parse("7 days")

INPUT_CONVERSION_METRIC_NAME = "conversion_input_metric"
INPUT_CONVERSION_METRIC = metric_with_guaranteed_meta(
    name=INPUT_CONVERSION_METRIC_NAME,
    type=MetricType.SIMPLE,
    type_params=PydanticMetricTypeParams(
        metric_aggregation_params=PydanticMetricAggregationParams(
            agg=AggregationType.COUNT,
            semantic_model="conversion",
        ),
        expr="1",
    ),
)

INPUT_BASE_METRIC_NAME = "base_input_metric"
INPUT_BASE_METRIC = metric_with_guaranteed_meta(
    name=INPUT_BASE_METRIC_NAME,
    type=MetricType.SIMPLE,
    type_params=PydanticMetricTypeParams(
        metric_aggregation_params=PydanticMetricAggregationParams(
            agg=AggregationType.COUNT,
            semantic_model="base",
        ),
        expr="1",
    ),
)

METRIC_WITH_NON_EXISTENT_MODEL_NAME = "metric_with_nonexistent_model"
METRIC_WITH_NON_EXISTENT_MODEL = metric_with_guaranteed_meta(
    name=METRIC_WITH_NON_EXISTENT_MODEL_NAME,
    type=MetricType.SIMPLE,
    type_params=PydanticMetricTypeParams(
        metric_aggregation_params=PydanticMetricAggregationParams(
            agg=AggregationType.COUNT,
            semantic_model="this_model_does_not_exist",
        ),
        expr="1",
    ),
)

BASE_SUM_METRIC_NAME = "sum_metric"
BASE_SUM_METRIC = metric_with_guaranteed_meta(
    name=BASE_SUM_METRIC_NAME,
    type=MetricType.SIMPLE,
    type_params=PydanticMetricTypeParams(
        metric_aggregation_params=PydanticMetricAggregationParams(
            agg=AggregationType.SUM,
            semantic_model="base",
        ),
    ),
)

NON_SIMPLE_METRIC_NAME = "non_simple_metric"
NON_SIMPLE_METRIC = metric_with_guaranteed_meta(
    name=NON_SIMPLE_METRIC_NAME,
    type=MetricType.CUMULATIVE,
    type_params=PydanticMetricTypeParams(
        measure=PydanticMetricInputMeasure(name=BASE_MEASURE_NAME),
        grain_to_date=TimeGranularity.MONTH,
    ),
)

VALIDATOR = SemanticManifestValidator[PydanticSemanticManifest]([ConversionMetricRule()])
SEMANTIC_MODELS = [
    semantic_model_with_guaranteed_meta(
        name="base",
        measures=[
            PydanticMeasure(name=BASE_MEASURE_NAME, agg=AggregationType.COUNT, agg_time_dimension="ds", expr="1"),
            PydanticMeasure(name=INVALID_MEASURE_NAME, agg=AggregationType.MAX, agg_time_dimension="ds"),
        ],
        dimensions=[
            PydanticDimension(
                name="ds",
                type=DimensionType.TIME,
                type_params=PydanticDimensionTypeParams(
                    time_granularity=TimeGranularity.DAY,
                ),
            ),
        ],
        entities=[
            PydanticEntity(name=ENTITY_NAME, type=EntityType.PRIMARY),
        ],
    ),
    semantic_model_with_guaranteed_meta(
        name="conversion",
        measures=[
            PydanticMeasure(name=CONVERSION_MEASURE_NAME, agg=AggregationType.COUNT, agg_time_dimension="ds", expr="1")
        ],
        dimensions=[
            PydanticDimension(
                name="ds",
                type=DimensionType.TIME,
                type_params=PydanticDimensionTypeParams(
                    time_granularity=TimeGranularity.DAY,
                ),
            ),
        ],
        entities=[
            PydanticEntity(name=ENTITY_NAME, type=EntityType.PRIMARY),
        ],
    ),
]


@pytest.mark.parametrize(
    "agg, expr, is_valid",
    [
        (AggregationType.COUNT, "1", True),
        (AggregationType.COUNT, "order_id", True),
        (AggregationType.COUNT, "raw_data:order_id::INT", True),
        (AggregationType.SUM, "order_total", False),
    ],
)
def test_count_input_after_transformation(agg: AggregationType, expr: str, is_valid: bool) -> None:
    """Counts are rewritten as sums before validation, and should still be accepted as counts."""
    base_metric, conversion_metric = (
        metric_with_guaranteed_meta(
            name=name,
            type=MetricType.SIMPLE,
            type_params=PydanticMetricTypeParams(
                metric_aggregation_params=PydanticMetricAggregationParams(agg=agg, semantic_model=semantic_model),
                expr=expr,
            ),
        )
        for name, semantic_model in (("visits", "base"), ("orders", "conversion"))
    )
    metric = metric_with_guaranteed_meta(
        name="visit_to_order_conversions",
        type=MetricType.CONVERSION,
        type_params=PydanticMetricTypeParams(
            conversion_type_params=PydanticConversionTypeParams(
                base_metric=PydanticMetricInput(name=base_metric.name),
                conversion_metric=PydanticMetricInput(name=conversion_metric.name),
                window=DEFAULT_WINDOW,
                entity=ENTITY_NAME,
            )
        ),
    )
    manifest = PydanticSemanticManifestTransformer.transform(
        PydanticSemanticManifest(
            semantic_models=SEMANTIC_MODELS,
            metrics=[metric, base_metric, conversion_metric],
            project_configuration=EXAMPLE_PROJECT_CONFIGURATION,
        )
    )
    errors = VALIDATOR.validate_semantic_manifest(manifest).errors

    expected_error_count = 0 if is_valid else 2
    if len(errors) != expected_error_count:
        pytest.fail(f"Expected {expected_error_count} errors, but got {errors}")


@pytest.mark.parametrize(
    "conversion_measure, entity, window, constant_property, error_substring",
    [
        (CONVERSION_MEASURE_NAME, ENTITY_NAME, "7 days", "ds", None),
        ("order_total", ENTITY_NAME, "7 days", "ds", "Metric 'order_total' is agg type: AggregationType.SUM"),
        (CONVERSION_MEASURE_NAME, INVALID_ENTITY_NAME, "7 days", "ds", "Entity: bad_entity not found"),
        (CONVERSION_MEASURE_NAME, ENTITY_NAME, "7 moons", "ds", "Invalid time granularity 'moons'"),
        (CONVERSION_MEASURE_NAME, ENTITY_NAME, "7 days", "color", "The provided constant property: color"),
    ],
)
def test_measure_inputs_after_transformation(
    conversion_measure: str, entity: str, window: str, constant_property: str, error_substring: Optional[str]
) -> None:
    """Transformations add a metric for each input measure. That should not turn off the other checks."""
    base_model, conversion_model = SEMANTIC_MODELS[:2]
    metric = metric_with_guaranteed_meta(
        name="visit_to_order_rate",
        type=MetricType.CONVERSION,
        type_params=PydanticMetricTypeParams(
            conversion_type_params=PydanticConversionTypeParams(
                base_measure=PydanticMetricInputMeasure(name=BASE_MEASURE_NAME),
                conversion_measure=PydanticMetricInputMeasure(name=conversion_measure),
                window=PydanticMetricTimeWindow.parse(window),
                entity=entity,
                constant_properties=[
                    PydanticConstantPropertyInput(base_property=constant_property, conversion_property="ds")
                ],
            )
        ),
    )
    order_total = PydanticMeasure(name="order_total", agg=AggregationType.SUM, agg_time_dimension="ds")
    manifest = PydanticSemanticManifestTransformer.transform(
        PydanticSemanticManifest(
            semantic_models=[
                base_model,
                conversion_model.copy(update={"measures": [*conversion_model.measures, order_total]}),
            ],
            metrics=[metric],
            project_configuration=EXAMPLE_PROJECT_CONFIGURATION,
        )
    )
    errors = VALIDATOR.validate_semantic_manifest(manifest).errors

    if error_substring is not None:
        check_error_in_issues(error_substrings=[error_substring], issues=errors)
    elif errors:
        pytest.fail(f"Expected no errors, but got {errors}")


@pytest.mark.parametrize(
    "metric, error_substrings_if_errors, warning_substrings_if_warnings",
    [
        # ======================= Basic Happy Example Tests =======================
        (
            metric_with_guaranteed_meta(
                name="proper_metric_with_measure_base_and_measure_conversion",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(
                    conversion_type_params=PydanticConversionTypeParams(
                        base_measure=PydanticMetricInputMeasure(name=BASE_MEASURE_NAME),
                        conversion_measure=PydanticMetricInputMeasure(name=CONVERSION_MEASURE_NAME),
                        window=DEFAULT_WINDOW,
                        entity=ENTITY_NAME,
                    )
                ),
            ),
            None,  # No error; this should pass
            None,  # No warning; this should pass
        ),
        (
            metric_with_guaranteed_meta(
                name="proper_metric_with_metric_base_and_measure_conversion",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(
                    conversion_type_params=PydanticConversionTypeParams(
                        base_metric=PydanticMetricInput(name=INPUT_BASE_METRIC_NAME),
                        conversion_measure=PydanticMetricInputMeasure(name=CONVERSION_MEASURE_NAME),
                        window=DEFAULT_WINDOW,
                        entity=ENTITY_NAME,
                    )
                ),
            ),
            None,  # No error; this should pass
            None,  # No warning; this should pass
        ),
        (
            metric_with_guaranteed_meta(
                name="proper_metric_with_measure_base_and_metric_conversion",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(
                    conversion_type_params=PydanticConversionTypeParams(
                        base_measure=PydanticMetricInputMeasure(name=BASE_MEASURE_NAME),
                        conversion_metric=PydanticMetricInput(name=INPUT_CONVERSION_METRIC_NAME),
                        window=DEFAULT_WINDOW,
                        entity=ENTITY_NAME,
                    )
                ),
            ),
            None,  # No error; this should pass
            None,  # No warning; this should pass
        ),
        (
            metric_with_guaranteed_meta(
                name="proper_metric_with_metric_base_and_metric_conversion",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(
                    conversion_type_params=PydanticConversionTypeParams(
                        base_metric=PydanticMetricInput(name=INPUT_BASE_METRIC_NAME),
                        conversion_metric=PydanticMetricInput(name=INPUT_CONVERSION_METRIC_NAME),
                        window=DEFAULT_WINDOW,
                        entity=ENTITY_NAME,
                    )
                ),
            ),
            None,  # No error; this should pass
            None,  # No warning; this should pass
        ),
        # =============== Basic Missing Params Validation(s) =======================
        (
            metric_with_guaranteed_meta(
                name="missing_conversion_type_params",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(),
            ),
            ["Conversion metric 'missing_conversion_type_params' must have conversion_type_params."],
            None,  # No warning; this should pass
        ),
        # =============== Entity, Constant, Window, Grain - General Tests ===============
        (
            metric_with_guaranteed_meta(
                name="entity_doesnt_exist",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(
                    conversion_type_params=PydanticConversionTypeParams(
                        base_measure=PydanticMetricInputMeasure(name=BASE_MEASURE_NAME),
                        conversion_measure=PydanticMetricInputMeasure(name=CONVERSION_MEASURE_NAME),
                        window=DEFAULT_WINDOW,
                        entity=INVALID_ENTITY_NAME,
                    )
                ),
            ),
            [
                f"Entity: {INVALID_ENTITY_NAME} not found in base semantic model: base",
            ],
            None,  # No warning; this should pass
        ),
        (
            metric_with_guaranteed_meta(
                name="constant_property_doesnt_exist",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(
                    conversion_type_params=PydanticConversionTypeParams(
                        base_measure=PydanticMetricInputMeasure(name=BASE_MEASURE_NAME),
                        conversion_measure=PydanticMetricInputMeasure(name=CONVERSION_MEASURE_NAME),
                        window=DEFAULT_WINDOW,
                        entity=ENTITY_NAME,
                        constant_properties=[
                            PydanticConstantPropertyInput(base_property="bad_dim", conversion_property="bad_dim2")
                        ],
                    )
                ),
            ),
            [
                "The provided constant property: bad_dim, cannot be found in semantic model base",
                "The provided constant property: bad_dim2, cannot be found in semantic model conversion",
            ],
            None,  # No warning; this should pass
        ),
        (
            metric_with_guaranteed_meta(
                name="bad_window",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(
                    conversion_type_params=PydanticConversionTypeParams(
                        base_measure=PydanticMetricInputMeasure(name=BASE_MEASURE_NAME),
                        conversion_measure=PydanticMetricInputMeasure(
                            name=CONVERSION_MEASURE_NAME,
                        ),
                        window=PydanticMetricTimeWindow.parse("7 moons"),
                        entity=ENTITY_NAME,
                    )
                ),
            ),
            [
                "Invalid time granularity 'moons' in window: '7 moons'",
            ],
            None,
        ),
        (
            metric_with_guaranteed_meta(
                name="custom_grain_window",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(
                    conversion_type_params=PydanticConversionTypeParams(
                        base_measure=PydanticMetricInputMeasure(name=BASE_MEASURE_NAME),
                        conversion_measure=PydanticMetricInputMeasure(
                            name=CONVERSION_MEASURE_NAME,
                        ),
                        window=PydanticMetricTimeWindow.parse("7 martian_week"),
                        entity=ENTITY_NAME,
                    )
                ),
            ),
            [
                "Invalid time granularity 'martian_week' in window: '7 martian_week' "
                "Custom granularities are not supported for this field yet.",
            ],
            None,
        ),
        (
            metric_with_guaranteed_meta(
                name="custom_grain_window_plural_grain_name",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(
                    conversion_type_params=PydanticConversionTypeParams(
                        base_measure=PydanticMetricInputMeasure(name=BASE_MEASURE_NAME),
                        conversion_measure=PydanticMetricInputMeasure(
                            name=CONVERSION_MEASURE_NAME,
                        ),
                        window=PydanticMetricTimeWindow.parse("7 martian_weeks"),
                        entity=ENTITY_NAME,
                    )
                ),
            ),
            [
                "Invalid time granularity 'martian_week' in window: '7 martian_weeks' "
                "Custom granularities are not supported for this field yet."
            ],
            None,
        ),
        # =============== Input Measures / Metrics Property Validations ====================
        (
            metric_with_guaranteed_meta(
                name="bad_measure_agg_type_metric",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(
                    conversion_type_params=PydanticConversionTypeParams(
                        base_measure=PydanticMetricInputMeasure(name=INVALID_MEASURE_NAME),
                        conversion_measure=PydanticMetricInputMeasure(name=CONVERSION_MEASURE_NAME),
                        window=DEFAULT_WINDOW,
                        entity=ENTITY_NAME,
                    )
                ),
            ),
            [
                "For conversion metrics, the input measure must be COUNT/SUM(1)/COUNT_DISTINCT. "
                f"Measure '{INVALID_MEASURE_NAME}' is agg type: AggregationType.MAX",
            ],
            None,  # No warning; this should pass
        ),
        (
            metric_with_guaranteed_meta(
                name="bad_metric_agg_type_metric",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(
                    conversion_type_params=PydanticConversionTypeParams(
                        base_metric=PydanticMetricInput(name=BASE_SUM_METRIC_NAME),
                        conversion_measure=PydanticMetricInputMeasure(name=CONVERSION_MEASURE_NAME),
                        window=DEFAULT_WINDOW,
                        entity=ENTITY_NAME,
                    )
                ),
            ),
            [
                "For conversion metrics, the input metric must be COUNT/SUM(1)/COUNT_DISTINCT. "
                f"Metric '{BASE_SUM_METRIC_NAME}' is agg type: AggregationType.SUM",
            ],
            None,  # No warning; this should pass
        ),
        (
            metric_with_guaranteed_meta(
                name="reused_conversion_measure",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(
                    conversion_type_params=PydanticConversionTypeParams(
                        base_measure=PydanticMetricInputMeasure(name=BASE_MEASURE_NAME),
                        conversion_measure=PydanticMetricInputMeasure(name=BASE_MEASURE_NAME),
                        entity=ENTITY_NAME,
                    )
                ),
            ),
            ["requires distinct base and conversion inputs"],
            None,
        ),
        (
            metric_with_guaranteed_meta(
                name="different_fill_on_same_measure",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(
                    conversion_type_params=PydanticConversionTypeParams(
                        base_measure=PydanticMetricInputMeasure(name=BASE_MEASURE_NAME),
                        conversion_measure=PydanticMetricInputMeasure(name=BASE_MEASURE_NAME, fill_nulls_with=0),
                        entity=ENTITY_NAME,
                    )
                ),
            ),
            None,
            None,
        ),
        (
            metric_with_guaranteed_meta(
                name="reused_conversion_input",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(
                    conversion_type_params=PydanticConversionTypeParams(
                        base_metric=PydanticMetricInput(name=INPUT_BASE_METRIC_NAME),
                        conversion_metric=PydanticMetricInput(
                            name=INPUT_BASE_METRIC_NAME,
                            filter=PydanticWhereFilterIntersection(
                                where_filters=[PydanticWhereFilter(where_sql_template="1 = 0")]
                            ),
                        ),
                        entity=ENTITY_NAME,
                    )
                ),
            ),
            ["requires distinct base and conversion inputs"],
            None,
        ),
        (
            metric_with_guaranteed_meta(
                name="filter_on_conversion_metric",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(
                    conversion_type_params=PydanticConversionTypeParams(
                        base_measure=PydanticMetricInputMeasure(name=BASE_MEASURE_NAME),
                        conversion_metric=PydanticMetricInput(
                            name=INPUT_CONVERSION_METRIC_NAME,
                            filter=PydanticWhereFilterIntersection(
                                where_filters=[
                                    PydanticWhereFilter(where_sql_template="""{{ Entity('entity') }} IS NOT NULL""")
                                ]
                            ),
                        ),
                        window=DEFAULT_WINDOW,
                        entity=ENTITY_NAME,
                    )
                ),
            ),
            None,  # No errors
            None,  # No warnings
        ),
        (
            metric_with_guaranteed_meta(
                name="filter_on_conversion_measure",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(
                    conversion_type_params=PydanticConversionTypeParams(
                        base_measure=PydanticMetricInputMeasure(name=BASE_MEASURE_NAME),
                        conversion_measure=PydanticMetricInputMeasure(
                            name=CONVERSION_MEASURE_NAME,
                            filter=PydanticWhereFilterIntersection(
                                where_filters=[
                                    PydanticWhereFilter(where_sql_template="""{{ Entity('entity') }} IS NOT NULL""")
                                ]
                            ),
                        ),
                        window=DEFAULT_WINDOW,
                        entity=ENTITY_NAME,
                    )
                ),
            ),
            None,  # No errors
            None,  # No warnings
        ),
        (
            metric_with_guaranteed_meta(
                name="input_metric_has_nonexistent_model",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(
                    conversion_type_params=PydanticConversionTypeParams(
                        base_metric=PydanticMetricInput(name=METRIC_WITH_NON_EXISTENT_MODEL_NAME),
                        conversion_measure=PydanticMetricInputMeasure(
                            name=CONVERSION_MEASURE_NAME,
                        ),
                        window=DEFAULT_WINDOW,
                        entity=ENTITY_NAME,
                    )
                ),
            ),
            [
                f"Input metric '{METRIC_WITH_NON_EXISTENT_MODEL_NAME}' for conversion metric "
                "'input_metric_has_nonexistent_model' is linked to a semantic model "
                "that does not exist in your manifest.",
            ],
            None,
        ),
        (
            metric_with_guaranteed_meta(
                name="input_measure_is_not_real",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(
                    conversion_type_params=PydanticConversionTypeParams(
                        base_measure=PydanticMetricInputMeasure(name=BASE_MEASURE_NAME),
                        conversion_measure=PydanticMetricInputMeasure(
                            name="i_am_not_real",
                        ),
                        window=DEFAULT_WINDOW,
                        entity=ENTITY_NAME,
                    )
                ),
            ),
            [
                "Input measure 'i_am_not_real' for conversion metric "
                "'input_measure_is_not_real' does not exist in your manifest.",
            ],
            None,
        ),
        # =============== Correct Inputs Provided Validations ====================
        (
            metric_with_guaranteed_meta(
                name="bad_metric_has_neither_base_measure_nor_base_metric",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(
                    conversion_type_params=PydanticConversionTypeParams(
                        conversion_measure=PydanticMetricInputMeasure(
                            name="conversion_measure",
                        ),
                        entity="primary_entity",
                    ),
                ),
            ),
            [
                "Conversion metric 'bad_metric_has_neither_base_measure_nor_base_metric' must "
                "have either a base measure "
                "or a base metric as an input. Please add one of them.",
            ],
            None,  # No warnings
        ),
        (
            metric_with_guaranteed_meta(
                name="bad_metric_has_neither_conversion_measure_nor_conversion_metric",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(
                    conversion_type_params=PydanticConversionTypeParams(
                        entity="primary_entity",
                        base_metric=PydanticMetricInput(name=INPUT_BASE_METRIC_NAME),
                    ),
                ),
            ),
            [
                "Conversion metric 'bad_metric_has_neither_conversion_measure_nor_conversion_metric' "
                "must have either a "
                "conversion measure or a conversion metric as an input. Please add one of them.",
            ],
            None,  # No warnings
        ),
        (
            metric_with_guaranteed_meta(
                name="bad_metric_has_non_simple_metric_as_base_metric",
                type=MetricType.CONVERSION,
                type_params=PydanticMetricTypeParams(
                    conversion_type_params=PydanticConversionTypeParams(
                        base_metric=PydanticMetricInput(name=NON_SIMPLE_METRIC_NAME),
                        conversion_measure=PydanticMetricInputMeasure(name=CONVERSION_MEASURE_NAME),
                        entity="primary_entity",
                    ),
                ),
            ),
            [
                f"Metric '{NON_SIMPLE_METRIC_NAME}' is not a Simple metric, so it cannot be "
                "used as an input for Conversion metric 'bad_metric_has_non_simple_metric_as_base_metric'.",
            ],
            None,  # No warnings
        ),
    ],
)
def test_conversion_metrics(  # noqa: D103
    metric: PydanticMetric,
    error_substrings_if_errors: Optional[List[str]],
    warning_substrings_if_warnings: Optional[List[str]],
) -> None:
    validation_results = VALIDATOR.validate_semantic_manifest(
        PydanticSemanticManifest(
            semantic_models=SEMANTIC_MODELS,
            metrics=[
                metric,
                INPUT_CONVERSION_METRIC,
                INPUT_BASE_METRIC,
                BASE_SUM_METRIC,
                NON_SIMPLE_METRIC,
                METRIC_WITH_NON_EXISTENT_MODEL,
            ],
            project_configuration=EXAMPLE_PROJECT_CONFIGURATION,
        )
    )
    if error_substrings_if_errors:
        check_error_in_issues(error_substrings=error_substrings_if_errors, issues=validation_results.errors)
    if warning_substrings_if_warnings:
        check_error_in_issues(error_substrings=warning_substrings_if_warnings, issues=validation_results.warnings)
    if not error_substrings_if_errors and not warning_substrings_if_warnings:
        assert len(validation_results.all_issues) == 0, "expected this metric to pass validation, but it did not"


@pytest.mark.parametrize("legacy_base", [False, True])
def test_mixed_conversion_input_identity(legacy_base: bool) -> None:
    """Check identity after migration resolves a legacy measure to the explicitly named simple metric."""
    simple = metric_with_guaranteed_meta(
        name=INPUT_BASE_METRIC_NAME,
        type=MetricType.SIMPLE,
        type_params=PydanticMetricTypeParams(measure=PydanticMetricInputMeasure(name=BASE_MEASURE_NAME)),
    )
    measure = PydanticMetricInputMeasure(name=BASE_MEASURE_NAME)
    metric_input = PydanticMetricInput(name=simple.name)
    conversion = metric_with_guaranteed_meta(
        name="mixed_conversion",
        type=MetricType.CONVERSION,
        type_params=PydanticMetricTypeParams(
            conversion_type_params=PydanticConversionTypeParams(
                base_measure=measure if legacy_base else None,
                base_metric=None if legacy_base else metric_input,
                conversion_measure=None if legacy_base else measure,
                conversion_metric=metric_input if legacy_base else None,
                entity=ENTITY_NAME,
            )
        ),
    )
    manifest = PydanticSemanticManifestTransformer.transform(
        PydanticSemanticManifest(
            semantic_models=SEMANTIC_MODELS,
            metrics=[simple, conversion],
            project_configuration=EXAMPLE_PROJECT_CONFIGURATION,
        )
    )
    results = VALIDATOR.validate_semantic_manifest(manifest)
    check_error_in_issues(error_substrings=["requires distinct base and conversion inputs"], issues=results.errors)
