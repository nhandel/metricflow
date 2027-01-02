from __future__ import annotations

import logging
from collections import defaultdict
from functools import cached_property
from typing import Dict, Final, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from ehat_semantics.errors.error_classes import (
    DuplicateMetricError,
    EhatInternalError,
    InvalidManifestException,
    MetricNotFoundError,
    UnknownMetricError,
)
from ehat_semantics.model.linkable_element_property import GroupByItemProperty
from ehat_semantics.model.semantics.element_filter import GroupByItemSetFilter
from ehat_semantics.model.semantics.linkable_element_set_base import BaseGroupByItemSet
from ehat_semantics.model.semantics.linkable_spec_resolver import (
    GroupByItemSetResolver,
)
from ehat_semantics.semantic_graph.attribute_resolution.group_by_item_set import (
    GroupByItemSet,
)
from ehat_semantics.semantic_graph.lookups.manifest_object_lookup import ManifestObjectLookup
from ehat_semantics.specs.instance_spec import InstanceSpec, LinkableInstanceSpec
from ehat_semantics.specs.patterns.full_name import FullNamePattern
from ehat_semantics.specs.spec_set import group_specs_by_type
from ehat_semantics.specs.time_dimension_spec import TimeDimensionSpec
from ehat_semantics.toolkit.cache.result_cache import ResultCache
from ehat_semantics.toolkit.collections.ordered_set import FrozenOrderedSet, MutableOrderedSet, OrderedSet
from ehat_semantics.toolkit.ehat_logging.lazy_formattable import LazyFormat

from ehat_semantic_interfaces.enum_extension import assert_values_exhausted
from ehat_semantic_interfaces.join_paths import JoinPathLookup
from ehat_semantic_interfaces.naming.keywords import METRIC_TIME_ELEMENT_NAME
from ehat_semantic_interfaces.protocols import MetricInput
from ehat_semantic_interfaces.protocols.entity import Entity
from ehat_semantic_interfaces.protocols.metric import Metric, MetricType
from ehat_semantic_interfaces.protocols.semantic_manifest import SemanticManifest
from ehat_semantic_interfaces.references import MetricReference, SemanticModelReference
from ehat_semantic_interfaces.type_enums import AggregationType, ConversionCalculationType
from ehat_semantic_interfaces.type_enums.time_granularity import TimeGranularity
from ehat_semantic_interfaces.validations.metrics import RatioMetricRule

logger = logging.getLogger(__name__)


DEFAULT_COMMON_SET_FILTER: Final[GroupByItemSetFilter] = GroupByItemSetFilter.create(
    any_properties_denylist=(GroupByItemProperty.METRIC,)
)


class MetricLookup:
    """Tracks semantic information for metrics by linking them to semantic models."""

    def __init__(
        self,
        semantic_manifest: SemanticManifest,
        group_by_item_set_resolver: GroupByItemSetResolver,
        manifest_object_lookup: ManifestObjectLookup,
    ) -> None:
        """Initializer.

        Args:
            semantic_manifest: used to fetch and load the metrics and initialize the linkable spec resolver
        """
        self._metrics: Dict[MetricReference, Metric] = {}
        self._manifest_object_lookup = manifest_object_lookup

        for metric in semantic_manifest.metrics:
            alias_error = RatioMetricRule.input_alias_error(metric)
            if alias_error is not None:
                raise InvalidManifestException(alias_error.message)
            metric_reference = MetricReference(element_name=metric.name)
            if metric_reference in self._metrics:
                raise DuplicateMetricError(
                    LazyFormat(
                        "A duplicate metric was found in the manifest",
                        conflicting_metrics=[self._metrics[metric_reference], metric],
                    )
                )
            self._metrics[metric_reference] = metric

        self._group_by_item_set_resolver = group_by_item_set_resolver

        self._result_cache_for_get_min_queryable_time_granularity: ResultCache[
            MetricReference, TimeGranularity
        ] = ResultCache()
        self._result_cache_for_aggregation_time_dimension_specs: ResultCache[
            str, FrozenOrderedSet[TimeDimensionSpec]
        ] = ResultCache()
        self._result_cache_for_derived_from_semantic_models: ResultCache[
            MetricReference, FrozenOrderedSet[SemanticModelReference]
        ] = ResultCache()

    def get_group_by_items_for_distinct_values_query(
        self, set_filter: GroupByItemSetFilter = GroupByItemSetFilter.create()
    ) -> BaseGroupByItemSet:
        """Return the reachable linkable elements for a dimension values query with no metrics."""
        return self._group_by_item_set_resolver.get_set_for_distinct_values_query(set_filter)

    def get_derived_from_semantic_models(self, metric_reference: MetricReference) -> OrderedSet[SemanticModelReference]:
        """Return the semantic models that the given metric is derived from.

        i.e. the set of semantic models where constituent simple metrics are located.
        """
        result_cache = self._result_cache_for_derived_from_semantic_models
        result = result_cache.get(metric_reference)
        if result:
            return result.value

        metric = self.get_metric(metric_reference)
        metric_inputs = MetricLookup.metric_inputs(metric, include_conversion_metric_input=True)

        model_references: MutableOrderedSet[SemanticModelReference] = MutableOrderedSet()
        if len(metric_inputs) == 0:
            metric_aggregation_params = metric.type_params.metric_aggregation_params
            if metric_aggregation_params is None:
                raise EhatInternalError(LazyFormat("Expected `metric_aggregation_params` to be set", metric=metric))
            model_references.add(SemanticModelReference(metric_aggregation_params.semantic_model))
        else:
            model_references.update(
                *(
                    self.get_derived_from_semantic_models(MetricReference(metric_input.name))
                    for metric_input in metric_inputs
                )
            )

        return self._result_cache_for_derived_from_semantic_models.set_and_get(
            metric_reference, model_references.as_frozen()
        )

    @cached_property
    def _join_path_lookup(self) -> JoinPathLookup:
        semantic_manifest = self._manifest_object_lookup.semantic_manifest
        return JoinPathLookup(semantic_manifest.semantic_models, semantic_manifest.dimensions)

    def get_simple_metrics(self, metric_reference: MetricReference) -> Sequence[Metric]:
        """Return the simple metrics that the metric is built from, or the metric itself if it's one.

        This doesn't include the conversion input of a conversion metric, as group-by items come from the base input.
        """
        metric = self.get_metric(metric_reference)
        if metric.type is MetricType.SIMPLE:
            return (metric,)
        return tuple(
            simple_metric
            for metric_input in MetricLookup.metric_inputs(metric, include_conversion_metric_input=False)
            for simple_metric in self.get_simple_metrics(MetricReference(metric_input.name))
        )

    def find_full_name(
        self, simple_metric: Metric, name_elements: Tuple[str, ...], available_specs: Sequence[InstanceSpec]
    ) -> Optional[Tuple[str, ...]]:
        """Return the full name for a name in a query for the metric, or None if it isn't clear which joins it means.

        e.g. `(customer, country)` -> `(order, customer, country)`. If one of the available specs has the name as it is, that's
        the full name.
        """
        if FullNamePattern(name_elements).matches_any(available_specs):
            return name_elements

        return self._join_path_lookup.find_full_name(
            model_name=self._get_model_name(simple_metric),
            entity_names=name_elements[:-1],
            element_name=name_elements[-1],
            default_paths=simple_metric.default_paths,
        )

    def find_full_names(
        self, metric_reference: MetricReference, name_elements: Tuple[str, ...]
    ) -> Mapping[MetricReference, Optional[Tuple[str, ...]]]:
        """Return the full name that each simple metric uses for a name in a query for the metric.

        e.g. for events and orders by `customer__country`, that's `order__customer__country` and `customer__country`.
        """
        full_names: Dict[MetricReference, Optional[Tuple[str, ...]]] = {}
        for simple_metric in self.get_simple_metrics(metric_reference):
            simple_metric_reference = MetricReference(simple_metric.name)
            items = self.get_common_group_by_items(metric_references=(simple_metric_reference,))
            full_names[simple_metric_reference] = self.find_full_name(
                simple_metric,
                name_elements,
                available_specs=(*items.specs, *(annotated_spec.spec for annotated_spec in items.ambiguous_specs)),
            )
        return full_names

    def get_listed_group_by_items(
        self, metric_references: Sequence[MetricReference], set_filter: GroupByItemSetFilter
    ) -> BaseGroupByItemSet:
        """Return the common items, and the short names that each metric uses its own path for.

        e.g. for events and orders, `customer__country` is `order__customer__country` and `customer__country`.
        """
        common_items = self.get_common_group_by_items(metric_references, set_filter)
        name_to_metric = {
            simple_metric.name: simple_metric
            for metric_reference in metric_references
            for simple_metric in self.get_simple_metrics(metric_reference)
        }
        # A single metric has the full names.
        if len(name_to_metric) <= 1:
            return common_items

        metrics_and_items = tuple(
            (metric, self.get_common_group_by_items((MetricReference(name),), set_filter))
            for name, metric in name_to_metric.items()
        )
        possible_names = set.intersection(
            *(self._get_possible_names(items.specs) for _, items in metrics_and_items)
        ).difference(self._get_full_names(common_items.specs))

        for name in sorted(possible_names):
            full_names = tuple(
                self.find_full_name(metric, name, available_specs=items.specs) for metric, items in metrics_and_items
            )
            # If it's the same path in all metrics, the full name is one of the common items.
            if None in full_names or len(set(full_names)) == 1:
                continue
            first_items, *other_items = (
                items.filter_by_spec_patterns((FullNamePattern(full_name),)).with_name(name)
                for (_, items), full_name in zip(metrics_and_items, full_names)
                if full_name is not None
            )
            common_items = common_items.union(first_items.intersection(*other_items))
        return common_items

    @staticmethod
    def _get_full_names(specs: Iterable[LinkableInstanceSpec]) -> Set[Tuple[str, ...]]:
        return {
            tuple(entity_link.element_name for entity_link in spec.entity_links) + (spec.element_name,)
            for spec in specs
        }

    def _get_possible_names(self, specs: Iterable[LinkableInstanceSpec]) -> Set[Tuple[str, ...]]:
        """Return the full names and the names that they could have without the start, or with an entity for its role."""
        names = {full_name[index:] for full_name in self._get_full_names(specs) for index in range(len(full_name))}
        return names.union(
            (entity.name,) + name[1:] for name in names for entity in self._role_to_entities.get(name[0], ())
        )

    @cached_property
    def _role_to_entities(self) -> Mapping[str, Sequence[Entity]]:
        role_to_entities: Dict[str, List[Entity]] = defaultdict(list)
        for semantic_model in self._manifest_object_lookup.semantic_models:
            for entity in semantic_model.entities:
                if entity.role is not None:
                    role_to_entities[entity.role].append(entity)
        return role_to_entities

    def is_join_path(self, simple_metric: Metric, full_name: Tuple[str, ...]) -> bool:
        """See `JoinPathLookup.is_join_path`."""
        return self._join_path_lookup.is_join_path(self._get_model_name(simple_metric), full_name)

    def find_column_name(self, simple_metric: Metric, full_name: Tuple[str, ...]) -> Tuple[str, ...]:
        """See `JoinPathLookup.find_column_name`."""
        return self._join_path_lookup.find_column_name(self._get_model_name(simple_metric), full_name)

    @staticmethod
    def _get_model_name(simple_metric: Metric) -> str:
        metric_aggregation_params = simple_metric.type_params.metric_aggregation_params
        if metric_aggregation_params is None:
            raise EhatInternalError(LazyFormat("Expected `metric_aggregation_params` to be set", metric=simple_metric))
        return metric_aggregation_params.semantic_model

    def get_common_group_by_items(
        self,
        metric_references: Iterable[MetricReference] = (),
        set_filter: GroupByItemSetFilter = DEFAULT_COMMON_SET_FILTER,
        joins_disallowed: bool = False,
    ) -> BaseGroupByItemSet:
        """Gets the set of the valid group-by items common to all inputs."""
        if set_filter.element_name_allowlist is None:
            return self._group_by_item_set_resolver.get_common_set(
                metric_references=metric_references,
                set_filter=set_filter,
                joins_disallowed=joins_disallowed,
            )

        # If the filter specifies element names, make the call to the resolver without element names to get better
        # cache hit rates.
        filter_without_element_name_condition = set_filter.without_element_name_allowlist()

        result_superset = self._group_by_item_set_resolver.get_common_set(
            metric_references=metric_references,
            set_filter=filter_without_element_name_condition,
            joins_disallowed=joins_disallowed,
        )

        return GroupByItemSet(
            annotated_specs=tuple(
                annotated_spec
                for annotated_spec in result_superset.annotated_specs
                if annotated_spec.element_name in set_filter.element_name_allowlist
            ),
            ambiguous_specs=tuple(
                annotated_spec
                for annotated_spec in result_superset.ambiguous_specs
                if annotated_spec.element_name in set_filter.element_name_allowlist
            ),
        )

    def get_metrics(self, metric_references: Iterable[MetricReference]) -> Sequence[Metric]:  # noqa: D102
        return tuple(self.get_metric(metric_reference) for metric_reference in metric_references)

    @cached_property
    def metric_references(self) -> OrderedSet[MetricReference]:  # noqa: D102
        return FrozenOrderedSet(sorted(self._metrics.keys()))

    def get_metric(self, metric_reference: MetricReference) -> Metric:  # noqa: D102
        metric = self._metrics.get(metric_reference)
        if metric is None:
            raise MetricNotFoundError(LazyFormat("The given metric is not known", metric_reference=metric_reference))
        return metric

    def get_value_without_rows(self, metric_reference: MetricReference) -> Optional[int]:
        """Return the value of the metric for a group without any rows, or None if there is no value.

        A count or a sum of nothing is 0, e.g. the number of tags for an order without tags. There is no average, maximum
        or ratio of nothing. `fill_nulls_with` takes precedence, as it's the value that the user chose.

        This doesn't distinguish counts from other sums since a `count` is a `sum` in the manifest used
        for queries.
        """
        metric = self.get_metric(metric_reference)
        if metric.type_params.fill_nulls_with is not None:
            return metric.type_params.fill_nulls_with

        metric_type = metric.type
        if metric_type is MetricType.SIMPLE:
            metric_aggregation_params = metric.type_params.metric_aggregation_params
            if metric_aggregation_params is None:
                raise EhatInternalError(LazyFormat("Expected `metric_aggregation_params` to be set", metric=metric))
            aggregation_type = metric_aggregation_params.agg
            if (
                aggregation_type is AggregationType.COUNT
                or aggregation_type is AggregationType.COUNT_DISTINCT
                or aggregation_type is AggregationType.SUM
            ):
                return 0
            elif (
                aggregation_type is AggregationType.AVERAGE
                or aggregation_type is AggregationType.MIN
                or aggregation_type is AggregationType.MAX
                or aggregation_type is AggregationType.MEDIAN
                or aggregation_type is AggregationType.PERCENTILE
                or aggregation_type is AggregationType.STDDEV
                or aggregation_type is AggregationType.MIN_BY
                or aggregation_type is AggregationType.MAX_BY
                # Metrics can't have this, see `MeasureAggregationRule`.
                or aggregation_type is AggregationType.ANY
            ):
                return None
            else:
                assert_values_exhausted(aggregation_type)
        elif metric_type is MetricType.CUMULATIVE:
            (metric_input,) = self.metric_inputs(metric, include_conversion_metric_input=False)
            return self.get_value_without_rows(metric_input.as_reference)
        elif metric_type is MetricType.CONVERSION:
            conversion_type_params = metric.type_params.conversion_type_params
            if (
                conversion_type_params is None
                or conversion_type_params.calculation is ConversionCalculationType.CONVERSION_RATE
            ):
                return None
            _, conversion_metric_input = self.metric_inputs(metric, include_conversion_metric_input=True)
            return self.get_value_without_rows(conversion_metric_input.as_reference)
        elif metric_type is MetricType.RATIO or metric_type is MetricType.DERIVED:
            return None
        else:
            assert_values_exhausted(metric_type)

    @staticmethod
    def metric_inputs(metric: Metric, include_conversion_metric_input: bool) -> Sequence[MetricInput]:
        """Returns the metric inputs for the given metric."""
        metric_type = metric.type
        metric_inputs: list[MetricInput] = []

        if metric_type is MetricType.SIMPLE:
            pass
        elif metric_type is MetricType.CUMULATIVE:
            cumulative_type_params = metric.type_params.cumulative_type_params
            if cumulative_type_params is None:
                raise EhatInternalError(
                    LazyFormat(
                        "Expected `cumulative_type_params` to be set for a cumulative metric",
                        complex_metric=metric,
                    )
                )

            input_metric_for_cumulative_metric = cumulative_type_params.metric
            if input_metric_for_cumulative_metric is None:
                raise EhatInternalError(
                    LazyFormat(
                        "Expected `metric` to be set for a cumulative metric",
                        complex_metric=metric,
                    )
                )

            metric_inputs.append(input_metric_for_cumulative_metric)
        elif metric_type is MetricType.RATIO:
            numerator = metric.type_params.numerator
            if numerator is None:
                raise EhatInternalError(
                    LazyFormat(
                        "Expected `numerator` to be set for a ratio metric",
                        complex_metric=metric,
                    )
                )
            metric_inputs.append(numerator)

            denominator = metric.type_params.denominator
            if denominator is None:
                raise EhatInternalError(
                    LazyFormat(
                        "Expected `denominator` to be set for a ratio metric",
                        complex_metric=metric,
                    )
                )
            metric_inputs.append(denominator)
        elif metric_type is MetricType.CONVERSION:
            conversion_type_params = metric.type_params.conversion_type_params
            if conversion_type_params is None:
                raise EhatInternalError(
                    LazyFormat(
                        "Expected `conversion_type_params` to be set for a conversion metric",
                        complex_metric=metric,
                    )
                )
            base_metric = conversion_type_params.base_metric
            if base_metric is None:
                raise EhatInternalError(
                    LazyFormat("Expected `base_metric` to be set for a conversion metric", complex_metric=metric)
                )
            metric_inputs.append(base_metric)

            if include_conversion_metric_input:
                conversion_metric = conversion_type_params.conversion_metric
                if conversion_metric is None:
                    raise EhatInternalError(
                        LazyFormat(
                            "Expected `conversion_metric` to be set for a conversion metric", complex_metric=metric
                        )
                    )
                metric_inputs.append(conversion_metric)

        elif metric_type is MetricType.DERIVED:
            metrics = metric.type_params.metrics
            if not metrics:
                raise EhatInternalError(
                    LazyFormat("Expected `metrics` to be set for a derived metric", derived_metric=metric)
                )
            metric_inputs.extend(metrics)
        else:
            assert_values_exhausted(metric_type)

        return metric_inputs

    def get_aggregation_time_dimension_specs(self, metric_reference: MetricReference) -> OrderedSet[TimeDimensionSpec]:
        """Return the time dimension specs that are used for aggregating the simple metric."""
        metric_name = metric_reference.element_name
        cache_key = metric_name
        result = self._result_cache_for_aggregation_time_dimension_specs.get(cache_key)
        if result:
            return result.value

        metric_inputs = MetricLookup.metric_inputs(
            self.get_metric(metric_reference), include_conversion_metric_input=False
        )
        if len(metric_inputs) > 0:
            intersection_result = MutableOrderedSet(
                self.get_aggregation_time_dimension_specs(MetricReference(metric_inputs[0].name))
            )
            for metric_input in metric_inputs[1:]:
                intersection_result.intersection_update(
                    self.get_aggregation_time_dimension_specs(MetricReference(metric_input.name))
                )
        else:
            simple_metric_input = self._manifest_object_lookup.simple_metric_name_to_input.get(metric_name)
            if simple_metric_input is None:
                raise ValueError(
                    LazyFormat(
                        "Unable to find a simple metric with the given name",
                        metric_name=metric_name,
                    )
                )

            group_by_item_set = self.get_common_group_by_items(
                metric_references=(metric_reference,),
                set_filter=GroupByItemSetFilter.create(
                    element_name_allowlist=(simple_metric_input.agg_time_dimension_name, METRIC_TIME_ELEMENT_NAME)
                ),
                joins_disallowed=True,
            )
            spec_set = group_specs_by_type(group_by_item_set.specs)
            intersection_result = MutableOrderedSet(spec_set.time_dimension_specs)

        return self._result_cache_for_aggregation_time_dimension_specs.set_and_get(
            cache_key, intersection_result.as_frozen()
        )

    def get_min_queryable_time_granularity(self, metric_reference: MetricReference) -> TimeGranularity:
        """The minimum grain that can be queried with this metric.

        Maps to the largest granularity defined for any of the metric's agg_time_dimensions.
        """
        cache = self._result_cache_for_get_min_queryable_time_granularity
        cache_key = metric_reference
        result = cache.get(cache_key)
        if result:
            return result.value

        metric = self.get_metric(metric_reference)
        metric_type = metric.type

        agg_time_dimension_grains: set[TimeGranularity] = set()

        if metric_type is MetricType.SIMPLE:
            metric_name = metric_reference.element_name
            simple_metric_input = self._manifest_object_lookup.simple_metric_name_to_input.get(metric_name)
            if simple_metric_input is None:
                raise UnknownMetricError((metric_name,))
            agg_time_dimension_grains.add(simple_metric_input.agg_time_dimension_grain)
        elif (
            metric_type is MetricType.CONVERSION
            or metric_type is MetricType.DERIVED
            or metric_type is MetricType.RATIO
            or metric_type is MetricType.CUMULATIVE
        ):
            metric_inputs = MetricLookup.metric_inputs(metric, include_conversion_metric_input=True)
            if not metric_inputs:
                raise InvalidManifestException(
                    LazyFormat("Expected `metrics` to be non-empty for a non-simple metric", metric=metric)
                )
            agg_time_dimension_grains.update(
                (
                    self.get_min_queryable_time_granularity(MetricReference(metric_input.name))
                    for metric_input in metric_inputs
                )
            )
        else:
            assert_values_exhausted(metric_type)

        if len(agg_time_dimension_grains) == 0:
            raise RuntimeError(
                LazyFormat("Unable to resolve an aggregation-time-dimension grain for the given metric", metric=metric)
            )

        return cache.set_and_get(
            key=cache_key, value=max(agg_time_dimension_grains, key=lambda time_grain: time_grain.to_int())
        )
