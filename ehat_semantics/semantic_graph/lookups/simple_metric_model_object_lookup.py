from __future__ import annotations

import logging
from collections import defaultdict
from functools import cached_property
from typing import Iterable, Mapping, Optional, Sequence

from ehat_semantics.errors.error_classes import EhatInternalError, InvalidManifestException
from ehat_semantics.model.semantics.simple_metric_input import (
    RowColumn,
    SimpleMetricInput,
    SimpleMetricInputAggregation,
    SimpleMetricInputNonAdditiveDimension,
)
from ehat_semantics.semantic_graph.lookups.model_object_lookup import ModelObjectLookup
from ehat_semantics.specs.metadata_spec import MetadataSpec
from ehat_semantics.toolkit.dataclass_helpers import fast_frozen_dataclass
from ehat_semantics.toolkit.ehat_logging.attribute_pretty_format import AttributeMapping
from ehat_semantics.toolkit.ehat_logging.lazy_formattable import LazyFormat
from typing_extensions import override

from ehat_semantic_interfaces.aggregated_dimensions import find_row_key
from ehat_semantic_interfaces.implementations.filters.where_filter import PydanticWhereFilterIntersection
from ehat_semantic_interfaces.protocols import Metric, SemanticModel
from ehat_semantic_interfaces.type_enums import DimensionType, MetricType, TimeGranularity

logger = logging.getLogger(__name__)


@fast_frozen_dataclass()
class SimpleMetricAggregationConfiguration:
    """Key that is used to group the simple metrics in a semantic model by the associated aggregation time dimension."""

    time_dimension_name: str
    time_grain: TimeGranularity


class _RowColumnFactory:
    """Creates the columns of a semantic model that are for the same setting, e.g. `_where_1` and `_where_2`.

    Names in a model start with a letter, so a dimension can't have the same name. The name of a metric isn't used, as some
    engines cut off long names.
    """

    def __init__(self, name_prefix: str) -> None:
        self._name_prefix = name_prefix
        self._sql_to_column: dict[str, RowColumn] = {}

    def get_column(self, sql: Optional[str]) -> Optional[RowColumn]:
        if sql is None:
            return None
        name = f"{self._name_prefix}_{len(self._sql_to_column) + 1}"
        return self._sql_to_column.setdefault(sql, RowColumn(sql=sql, spec=MetadataSpec(name)))


class SimpleMetricModelObjectLookup(ModelObjectLookup):
    """A lookup for models associated with simple metrics.

    A separate lookup class helps to break out the lookup classes and provide better typing (fewer `None` cases).
    """

    def __init__(  # noqa: D107
        self, semantic_model: SemanticModel, simple_metrics: Optional[Sequence[Metric]] = None
    ) -> None:
        super().__init__(semantic_model)
        model_name = semantic_model.name
        # Sanity checks.
        if not simple_metrics:
            raise EhatInternalError(
                LazyFormat(
                    "Can't initialize with empty `simple_metrics`",
                    simple_metrics=simple_metrics,
                )
            )
        for metric in simple_metrics:
            if metric.type is not MetricType.SIMPLE:
                raise EhatInternalError(
                    LazyFormat("Can't initialize with a metric that is not a simple metric", metric=metric)
                )
            metric_aggregation_params = metric.type_params.metric_aggregation_params
            if metric_aggregation_params is None or metric_aggregation_params.semantic_model != model_name:
                raise EhatInternalError(
                    LazyFormat(
                        "Can't initialize with a metric that is not associated with this semantic model",
                        metric=metric,
                        model_name=model_name,
                    )
                )
        self._simple_metrics = simple_metrics

    @cached_property
    def _simple_metric_inputs_from_metrics(self) -> Sequence[SimpleMetricInput]:
        simple_metric_inputs: list[SimpleMetricInput] = []
        where_columns = _RowColumnFactory("_where")
        order_by_columns = _RowColumnFactory("_order_by")
        row_key_columns = _RowColumnFactory("_row_key")
        row_key = find_row_key(self._semantic_model)
        for metric in self._simple_metrics:
            metric_type_params = metric.type_params
            metric_aggregation_params = metric.type_params.metric_aggregation_params
            assert metric_aggregation_params is not None, "`metric_aggregation_params` should be set for all metrics"

            agg_time_dimension_name = metric_aggregation_params.agg_time_dimension or (
                self._semantic_model.defaults.agg_time_dimension if self._semantic_model.defaults is not None else None
            )
            agg_time_dimension_grain = (
                self._time_dimension_name_to_grain.get(agg_time_dimension_name)
                if agg_time_dimension_name is not None
                else None
            )
            if agg_time_dimension_name is None or agg_time_dimension_grain is None:
                raise InvalidManifestException(
                    LazyFormat(
                        "Invalid aggregation time dimension configuration",
                        metric=metric,
                        semantic_model=self._semantic_model,
                    )
                )

            agg_params = metric_aggregation_params.agg_params
            uses_one_row = metric_aggregation_params.agg.uses_one_row
            simple_metric_input = SimpleMetricInput(
                name=metric.name,
                agg=metric_aggregation_params.agg,
                expr=metric_type_params.expr or metric.name,
                agg_params=SimpleMetricInputAggregation.create_from_pydantic(agg_params),
                join_to_timespine=metric.type_params.join_to_timespine,
                fill_nulls_with=metric.type_params.fill_nulls_with,
                non_additive_dimension=SimpleMetricInputNonAdditiveDimension.create_from_non_additive_dimension(
                    metric_aggregation_params.non_additive_dimension
                ),
                agg_time_dimension_name=agg_time_dimension_name,
                agg_time_dimension_grain=agg_time_dimension_grain,
                model_id=self.model_id,
                filter=metric.filter or PydanticWhereFilterIntersection(where_filters=[]),
                where=where_columns.get_column(metric_aggregation_params.where),
                order_by=order_by_columns.get_column(
                    agg_params.order_by if uses_one_row and agg_params is not None else None
                ),
                row_key=row_key_columns.get_column(
                    row_key.expr or row_key.name if uses_one_row and row_key is not None else None
                ),
            )
            simple_metric_inputs.append(simple_metric_input)

        return simple_metric_inputs

    @cached_property
    def aggregation_time_dimension_name_to_simple_metric_inputs(self) -> Mapping[str, Iterable[SimpleMetricInput]]:
        """Mapping from the name of the aggregation time dimension to the `SimpleMetricInputs` for this model."""
        current_aggregation_time_dimension_name_to_simple_metric_inputs: dict[
            str, list[SimpleMetricInput]
        ] = defaultdict(list)

        for simple_metric_input in self._simple_metric_inputs_from_metrics:
            current_aggregation_time_dimension_name_to_simple_metric_inputs[
                simple_metric_input.agg_time_dimension_name
            ].append(simple_metric_input)

        return current_aggregation_time_dimension_name_to_simple_metric_inputs

    @cached_property
    def aggregation_configuration_to_simple_metric_inputs(
        self,
    ) -> Mapping[SimpleMetricAggregationConfiguration, Iterable[SimpleMetricInput]]:
        """Mapping from the aggregation configuration to the `SimpleMetricInputs` for this model."""
        current_aggregation_configuration_to_simple_metric_inputs: defaultdict[
            SimpleMetricAggregationConfiguration, list[SimpleMetricInput]
        ] = defaultdict(list)

        for simple_metric_input in self._simple_metric_inputs_from_metrics:
            aggregation_configuration = SimpleMetricAggregationConfiguration(
                time_dimension_name=simple_metric_input.agg_time_dimension_name,
                time_grain=simple_metric_input.agg_time_dimension_grain,
            )

            current_aggregation_configuration_to_simple_metric_inputs[aggregation_configuration].append(
                simple_metric_input
            )

        return current_aggregation_configuration_to_simple_metric_inputs

    @cached_property
    def _time_dimension_name_to_grain(self) -> Mapping[str, TimeGranularity]:
        return {
            dimension.name: (
                dimension.type_params.time_granularity
                if dimension.type_params is not None and dimension.type_params.time_granularity is not None
                else TimeGranularity.DAY
            )
            for dimension in self._semantic_model.dimensions
            if dimension.type is DimensionType.TIME
        }

    @cached_property
    @override
    def _attribute_mapping(self) -> AttributeMapping:
        return dict(
            **super()._attribute_mapping,
            **{
                "aggregation_configuration_to_simple_metric_inputs": {
                    configuration: [simple_metric_input.name for simple_metric_input in simple_metric_inputs]
                    for configuration, simple_metric_inputs in self.aggregation_configuration_to_simple_metric_inputs.items()
                }
            },
        )
