from __future__ import annotations

import itertools
import logging
import time
from collections import defaultdict
from collections.abc import Set
from dataclasses import dataclass
from typing import Dict, Hashable, List, Optional, Sequence, Tuple

from ehat_semantics.errors.error_classes import InvalidManifestException
from ehat_semantics.model.semantic_manifest_lookup import SemanticManifestLookup
from ehat_semantics.model.semantic_model_derivation import SemanticModelDerivation
from ehat_semantics.model.semantics.linkable_element_set_base import BaseGroupByItemSet
from ehat_semantics.naming.metric_scheme import MetricNamingScheme
from ehat_semantics.query.group_by_item.each_resolver import EachResolver
from ehat_semantics.query.group_by_item.filter_spec_resolution.filter_location import WhereFilterLocationType
from ehat_semantics.query.group_by_item.filter_spec_resolution.filter_pattern_factory import (
    WhereFilterPatternFactory,
)
from ehat_semantics.query.group_by_item.filter_spec_resolution.filter_spec_lookup import (
    FilterSpecResolutionLookUp,
)
from ehat_semantics.query.group_by_item.filter_spec_resolution.filter_spec_resolver import (
    WhereFilterSpecResolver,
)
from ehat_semantics.query.group_by_item.group_by_item_resolver import GroupByItemResolution, GroupByItemResolver
from ehat_semantics.query.group_by_item.resolution_dag.dag import GroupByItemResolutionDag
from ehat_semantics.query.group_by_item.resolution_dag.dag_builder import GroupByItemResolutionDagBuilder
from ehat_semantics.query.group_by_item.resolution_dag.resolution_nodes.query_resolution_node import (
    QueryGroupByItemResolutionNode,
)
from ehat_semantics.query.group_by_item.resolution_path import EhatQueryResolutionPath
from ehat_semantics.query.issues.group_by_item_resolver.collection_issue import CollectionIssue
from ehat_semantics.query.issues.issues_base import (
    EhatQueryResolutionIssueSet,
)
from ehat_semantics.query.issues.parsing.invalid_apply_group_by import InvalidApplyGroupByIssue
from ehat_semantics.query.issues.parsing.invalid_limit import InvalidLimitIssue
from ehat_semantics.query.issues.parsing.invalid_metric import InvalidMetricIssue
from ehat_semantics.query.issues.parsing.invalid_min_max_only import InvalidMinMaxOnlyIssue
from ehat_semantics.query.issues.parsing.invalid_order import InvalidOrderByItemIssue
from ehat_semantics.query.issues.parsing.no_metric_or_group_by import NoMetricOrGroupByIssue
from ehat_semantics.query.order_by_helper import OrderByHelper
from ehat_semantics.query.other_paths import OtherPathFinder, OtherPaths
from ehat_semantics.query.query_resolution import (
    EhatQueryResolution,
    InputToIssueSetMapping,
    InputToIssueSetMappingItem,
)
from ehat_semantics.query.resolver_inputs.query_resolver_inputs import (
    ResolverInputForApplyGroupBy,
    ResolverInputForGroupByItem,
    ResolverInputForLimit,
    ResolverInputForMetric,
    ResolverInputForMinMaxOnly,
    ResolverInputForOrderByItem,
    ResolverInputForQuery,
    ResolverInputForQueryLevelWhereFilterIntersection,
    ResolverInputForWhereFilterIntersection,
)
from ehat_semantics.query.suggestion_generator import QueryItemSuggestionGenerator
from ehat_semantics.query.validation_rules.duplicate_metric import DuplicateMetricValidationRule
from ehat_semantics.query.validation_rules.metric_time_requirements import MetricTimeQueryValidationRule
from ehat_semantics.query.validation_rules.query_validator import PostResolutionQueryValidator
from ehat_semantics.query.validation_rules.unique_column_names import UniqueOutputColumnValidationRule
from ehat_semantics.semantic_graph.attribute_resolution.group_by_item_set import (
    GroupByItemSet,
)
from ehat_semantics.specs.each_group_by import EachGroupBy
from ehat_semantics.specs.entity_spec import EntitySpec
from ehat_semantics.specs.instance_spec import InstanceSpec, LinkableInstanceSpec
from ehat_semantics.specs.metric_spec import MetricSpec
from ehat_semantics.specs.order_by_spec import OrderBySpec
from ehat_semantics.specs.patterns.full_name import FullNamePattern
from ehat_semantics.specs.patterns.spec_pattern import SpecPattern
from ehat_semantics.specs.query_spec import EhatQuerySpec, InputSpecOrder
from ehat_semantics.specs.spec_set import group_specs_by_type
from ehat_semantics.toolkit.collections.ordered_set import MutableOrderedSet
from ehat_semantics.toolkit.ehat_logging.lazy_formattable import LazyFormat
from ehat_semantics.toolkit.ehat_logging.pretty_print import ehat_pformat
from ehat_semantics.toolkit.performance_helpers import ehat_log_duration
from ehat_semantics.toolkit.syntactic_sugar import ehat_first_item

from ehat_semantic_interfaces.call_parameter_sets import EachCallParameterSet, MetricCallParameterSet
from ehat_semantic_interfaces.references import MetricReference, SemanticModelReference

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ResolveOrderByResult:
    """Result of resolving order-by inputs to specs."""

    order_by_specs: Tuple[OrderBySpec, ...]
    input_to_issue_set_mapping: InputToIssueSetMapping


@dataclass(frozen=True)
class ResolveMetricsResult:
    """Result of resolving a metric input to specs."""

    metric_specs: Tuple[MetricSpec, ...]
    input_to_issue_set_mapping: InputToIssueSetMapping


@dataclass(frozen=True)
class ResolveLimitResult:
    """Result of resolving a limit input."""

    limit: Optional[int]
    input_to_issue_set_mapping: InputToIssueSetMapping


@dataclass(frozen=True)
class ResolveMinMaxOnlyResult:
    """Result of resolving a limit input."""

    min_max_only: bool
    input_to_issue_set_mapping: InputToIssueSetMapping


@dataclass(frozen=True)
class ResolveApplyGroupByResult:
    """Result of resolving a apply group by input."""

    apply_group_by: bool
    input_to_issue_set_mapping: InputToIssueSetMapping


@dataclass(frozen=True)
class ResolveGroupByItemsResult:
    """Result of resolving group-by inputs to specs."""

    resolution_dag: GroupByItemResolutionDag
    group_by_item_specs: Tuple[LinkableInstanceSpec, ...]
    input_to_issue_set_mapping: InputToIssueSetMapping
    linkable_element_set: BaseGroupByItemSet
    # Describes the items in the specs that are from an `EACH(...)`.
    each_group_bys: Tuple[EachGroupBy, ...]


@dataclass(frozen=True)
class ResolveMetricOrGroupByItemsResult:
    """Result of checking that there are metrics or group by items in the query."""

    input_to_issue_set_mapping: InputToIssueSetMapping


class EhatQueryResolver:
    """Resolves inputs to a query (e.g. metrics, group by items into concrete specs."""

    def __init__(  # noqa: D107
        self,
        manifest_lookup: SemanticManifestLookup,
        where_filter_pattern_factory: WhereFilterPatternFactory,
    ) -> None:
        self._manifest_lookup = manifest_lookup
        self._post_resolution_query_validator = PostResolutionQueryValidator()
        self._where_filter_pattern_factory = where_filter_pattern_factory

    @staticmethod
    def _resolve_has_metric_or_group_by_inputs(
        resolver_input_for_query: ResolverInputForQuery, query_resolution_path: EhatQueryResolutionPath
    ) -> ResolveMetricOrGroupByItemsResult:
        if len(resolver_input_for_query.metric_inputs) == 0 and len(resolver_input_for_query.group_by_item_inputs) == 0:
            return ResolveMetricOrGroupByItemsResult(
                input_to_issue_set_mapping=InputToIssueSetMapping.from_one_item(
                    resolver_input=resolver_input_for_query,
                    issue_set=EhatQueryResolutionIssueSet.from_issue(
                        NoMetricOrGroupByIssue.from_parameters(
                            resolver_input_for_query=resolver_input_for_query,
                            query_resolution_path=query_resolution_path,
                        ),
                    ),
                )
            )
        return ResolveMetricOrGroupByItemsResult(input_to_issue_set_mapping=InputToIssueSetMapping.empty_instance())

    @staticmethod
    def _resolve_group_by_item_input(
        group_by_item_input: ResolverInputForGroupByItem,
        group_by_item_resolver: GroupByItemResolver,
    ) -> GroupByItemResolution:
        suggestion_generator = QueryItemSuggestionGenerator(
            input_naming_scheme=group_by_item_input.input_obj_naming_scheme,
            input_str=str(group_by_item_input.input_obj),
            candidate_filters=QueryItemSuggestionGenerator.GROUP_BY_ITEM_CANDIDATE_FILTERS,
        )
        resolution = group_by_item_resolver.resolve_matching_item_for_querying(
            spec_pattern=group_by_item_input.spec_pattern,
            suggestion_generator=suggestion_generator,
        )
        if group_by_item_input.alias:
            resolution = resolution.with_alias(group_by_item_input.alias)
        return resolution

    def _resolve_metric_input(
        self, spec_pattern: SpecPattern, available_metric_specs: Sequence[MetricSpec]
    ) -> List[MetricSpec]:
        start_time = time.perf_counter()
        matching_specs = set(spec_pattern.match(available_metric_specs))

        filtered_metric_specs: List[MetricSpec] = []
        for metric_spec in available_metric_specs:
            if metric_spec in matching_specs:
                filtered_metric_specs.append(metric_spec)

        logger.debug(LazyFormat(lambda: f"Filtering valid metrics took: {time.perf_counter() - start_time:.2f}s"))
        return filtered_metric_specs

    def _resolve_metric_inputs(
        self,
        metric_inputs: Sequence[ResolverInputForMetric],
        query_resolution_path: EhatQueryResolutionPath,
    ) -> ResolveMetricsResult:
        """Resolve the metric specs associated with the given inputs.

        The order of outputs should be the same as the order of inputs.
        """
        # Build a list of metrics that are available from the manifest.
        available_metric_specs = tuple(
            MetricSpec.from_reference(metric_reference)
            for metric_reference in self._manifest_lookup.metric_lookup.metric_references
        )
        metric_specs: List[MetricSpec] = []
        input_to_issue_set_mapping_items: List[InputToIssueSetMappingItem] = []
        alias_to_metrics: Dict[str, List[Tuple[ResolverInputForMetric, MetricReference]]] = defaultdict(list)

        # Find the metric that matches the metric pattern from the input.
        for metric_input in metric_inputs:
            matching_specs = self._resolve_metric_input(
                spec_pattern=metric_input.spec_pattern, available_metric_specs=available_metric_specs
            )
            if len(matching_specs) == 1:
                matching_spec = matching_specs[0]
                alias = metric_input.alias
                if alias:
                    matching_spec = matching_spec.with_alias(alias)
                metric_specs.append(matching_spec)
                resolved_name = matching_spec.alias or matching_spec.dunder_name
                alias_to_metrics[resolved_name].append((metric_input, matching_spec.reference))
            else:
                suggestion_generator = QueryItemSuggestionGenerator(
                    input_naming_scheme=MetricNamingScheme(),
                    input_str=str(metric_input.input_obj),
                    candidate_filters=(),
                )
                metric_suggestions = suggestion_generator.input_suggestions(candidate_specs=available_metric_specs)
                input_to_issue_set_mapping_items.append(
                    InputToIssueSetMappingItem(
                        resolver_input=metric_input,
                        issue_set=EhatQueryResolutionIssueSet.from_issue(
                            InvalidMetricIssue.from_parameters(
                                metric_suggestions=metric_suggestions,
                                query_resolution_path=query_resolution_path,
                            )
                        ),
                    )
                )

        return ResolveMetricsResult(
            metric_specs=tuple(metric_specs),
            input_to_issue_set_mapping=InputToIssueSetMapping(items=tuple(input_to_issue_set_mapping_items)),
        )

    def _resolve_group_by_items_result(
        self,
        metric_references: Sequence[MetricReference],
        group_by_item_inputs: Sequence[ResolverInputForGroupByItem],
        filter_input: ResolverInputForQueryLevelWhereFilterIntersection,
    ) -> ResolveGroupByItemsResult:
        """Resolve the group-by-item specs associated with the given inputs.

        The order of items in the result should be the same as the order of inputs.
        """
        resolution_dag_builder = GroupByItemResolutionDagBuilder(
            manifest_lookup=self._manifest_lookup,
        )
        resolution_dag = resolution_dag_builder.build(
            metric_references=metric_references,
            where_filter_intersection=filter_input.where_filter_intersection,
        )
        logger.debug(LazyFormat(lambda: f"Resolution DAG is:\n{resolution_dag.structure_text()}"))

        group_by_item_resolver = GroupByItemResolver(
            manifest_lookup=self._manifest_lookup,
            resolution_dag=resolution_dag,
        )

        input_to_issue_set_mapping_items: List[InputToIssueSetMappingItem] = []
        group_by_item_specs: List[LinkableInstanceSpec] = []
        linkable_element_sets: List[BaseGroupByItemSet] = []
        each_column_names = EachCallParameterSet.get_column_names(
            tuple(
                group_by_item_input.each_call
                for group_by_item_input in group_by_item_inputs
                if group_by_item_input.each_call is not None
            )
        )
        # By what's the same for fields of the same rows, e.g. `EACH(order__tags.tag_name)` and `EACH(order__tags.color)`.
        rows_key_to_each: Dict[Tuple[Tuple[EntitySpec, ...], Hashable], Tuple[EachCallParameterSet, EachGroupBy]] = {}

        for group_by_item_input in group_by_item_inputs:
            each_call = group_by_item_input.each_call
            if each_call is not None:
                each_resolution = EachResolver(self._manifest_lookup, resolution_dag).resolve(
                    call=each_call,
                    column_name=each_column_names[each_call],
                    entity_pattern=group_by_item_input.spec_pattern,
                )
                if each_resolution.issue_set.has_issues:
                    input_to_issue_set_mapping_items.append(
                        InputToIssueSetMappingItem(
                            resolver_input=group_by_item_input, issue_set=each_resolution.issue_set
                        )
                    )
                elif each_resolution.each is not None:
                    each = each_resolution.each
                    rows = each.rows
                    rows_key = (
                        # `customer` and `order__customer` can be the same entity.
                        each_resolution.row_entities,
                        (rows.model_reference, rows.entity_reference, each_call.rows.simplified_condition),
                    )
                    other_call, each_with_same_rows = rows_key_to_each.get(rows_key, (each_call, None))
                    problems: List[str] = []
                    if other_call.rows.condition != each_call.rows.condition:
                        problems.append(
                            f"The conditions in {other_call.text} and {each_call.text} only differ in spaces, or "
                            f"in upper and lower case. Write them the same way."
                        )
                    # Otherwise, a metric with the same entity for both would have a row for each combination of their values.
                    problems.extend(
                        f"{partly_same_call.text} and {each_call.text} are for the same rows in some of the metrics, but not "
                        f"in all of them. Use the same entity in both."
                        for (row_entities, other_rows_key), (partly_same_call, _) in rows_key_to_each.items()
                        if other_rows_key == rows_key[1]
                        and row_entities != each_resolution.row_entities
                        and any(
                            entity == other_entity
                            for entity, other_entity in zip(each_resolution.row_entities, row_entities)
                        )
                    )
                    for problem in problems:
                        issue = CollectionIssue.create(
                            description=problem,
                            query_resolution_path=EhatQueryResolutionPath.from_path_item(resolution_dag.sink_node),
                        )
                        input_to_issue_set_mapping_items.append(
                            InputToIssueSetMappingItem(
                                resolver_input=group_by_item_input,
                                issue_set=EhatQueryResolutionIssueSet.from_issue(issue),
                            )
                        )
                    rows_key_to_each[rows_key] = (
                        each_call,
                        each if each_with_same_rows is None else each_with_same_rows.with_fields_of(each),
                    )
                    group_by_item_specs.extend(each.specs)
                    linkable_element_sets.append(each_resolution.entity_resolution.linkable_element_set)
                continue

            resolution = EhatQueryResolver._resolve_group_by_item_input(
                group_by_item_resolver=group_by_item_resolver,
                group_by_item_input=group_by_item_input,
            )
            if resolution.issue_set.has_issues:
                input_to_issue_set_mapping_items.append(
                    InputToIssueSetMappingItem(resolver_input=group_by_item_input, issue_set=resolution.issue_set)
                )
            if resolution.spec is not None:
                group_by_item_specs.append(resolution.spec)
                linkable_element_sets.append(resolution.linkable_element_set)

        linkable_element_set: BaseGroupByItemSet
        if len(linkable_element_sets) == 0:
            linkable_element_set = GroupByItemSet()
        else:
            linkable_element_set = linkable_element_sets[0].union(*linkable_element_sets[1:])

        return ResolveGroupByItemsResult(
            resolution_dag=resolution_dag,
            group_by_item_specs=tuple(group_by_item_specs),
            input_to_issue_set_mapping=InputToIssueSetMapping(tuple(input_to_issue_set_mapping_items)),
            linkable_element_set=linkable_element_set,
            each_group_bys=tuple(each for _, each in rows_key_to_each.values()),
        )

    def _match_order_by(
        self, spec_pattern: SpecPattern, specs: Sequence[InstanceSpec], metric_specs: Sequence[MetricSpec]
    ) -> Set[InstanceSpec]:
        """Match an order-by item in the same way as a group-by item, i.e. with the default paths of the metrics."""
        name_elements = spec_pattern.name_elements
        if not name_elements or not metric_specs:
            return set(spec_pattern.match(specs))

        exact_matches = spec_pattern.with_name_elements(name_elements).match(
            FullNamePattern(name_elements).match(specs)
        )
        if exact_matches:
            return set(exact_matches)

        # Another name matches if it's for the same path in each metric. e.g. `customer` for the group-by item `order__customer`.
        full_names = self._find_full_names(name_elements, metric_specs)
        if None in full_names:
            return set()
        group_by_names = dict.fromkeys(
            tuple(entity_link.element_name for entity_link in spec.entity_links) + (spec.element_name,)
            for spec in group_specs_by_type(specs).linkable_specs
        )
        return {
            matching_spec
            for name in group_by_names
            if self._find_full_names(name, metric_specs) == full_names
            for matching_spec in spec_pattern.with_name_elements(name).match(FullNamePattern(name).match(specs))
        }

    def _find_full_names(
        self, name_elements: Tuple[str, ...], metric_specs: Sequence[MetricSpec]
    ) -> Sequence[Optional[Tuple[str, ...]]]:
        """Return the full name for each of the simple metrics in the query, in the same order for each name."""
        return tuple(
            full_name
            for metric_spec in metric_specs
            for full_name in self._manifest_lookup.metric_lookup.find_full_names(
                metric_spec.reference, name_elements
            ).values()
        )

    def _resolve_order_by(
        self,
        resolver_inputs_for_order_by_items: Sequence[ResolverInputForOrderByItem],
        metric_specs: Sequence[MetricSpec],
        group_by_item_specs: Sequence[LinkableInstanceSpec],
        query_resolution_path: EhatQueryResolutionPath,
    ) -> ResolveOrderByResult:
        mapping_items: List[InputToIssueSetMappingItem] = []
        order_by_specs: MutableOrderedSet[OrderBySpec] = MutableOrderedSet()

        # Match the pattern from the order by input to one of the metric or group-by-item specs.
        # The pattern needs to be used because there are cases where the order-by-item is specified in a different way
        # from the group-by-item, so an equality comparison won't work.

        order_by_helper = OrderByHelper(metric_specs, group_by_item_specs)

        for resolver_input_for_order_by in resolver_inputs_for_order_by_items:
            specs_matching_order_by: set[InstanceSpec] = set()
            for possible_input in resolver_input_for_order_by.possible_inputs:
                # If the order-by does not specify an alias, the matching can be done with all specs in the query.
                if possible_input.alias is None:
                    specs_matching_order_by.update(
                        self._match_order_by(
                            possible_input.spec_pattern, tuple(order_by_helper.all_specs), metric_specs
                        )
                    )
                # If an order-by specifies an alias, the matching can only be done with specs in the query that
                # have the same alias.
                else:
                    specs_matching_order_by.update(
                        self._match_order_by(
                            possible_input.spec_pattern,
                            tuple(order_by_helper.specs_with_alias(possible_input.alias)),
                            metric_specs,
                        )
                    )

            if len(specs_matching_order_by) != 1:
                candidate_specs = {
                    spec
                    for possible_input in resolver_input_for_order_by.possible_inputs
                    for spec in possible_input.spec_pattern.match_any_meaning(
                        group_by_item_specs, self._manifest_lookup.semantic_model_lookup.entity_name_to_roles
                    )
                }
                mapping_items.append(
                    InputToIssueSetMappingItem(
                        resolver_input=resolver_input_for_order_by,
                        issue_set=EhatQueryResolutionIssueSet.from_issue(
                            InvalidOrderByItemIssue.from_parameters(
                                order_by_item_input=resolver_input_for_order_by,
                                query_resolution_path=query_resolution_path,
                                candidate_specs=group_specs_by_type(candidate_specs).linkable_specs,
                            )
                        ),
                    )
                )
            else:
                order_by_specs.add(
                    OrderBySpec(
                        instance_spec=ehat_first_item(specs_matching_order_by),
                        descending=resolver_input_for_order_by.descending,
                    )
                )

        return ResolveOrderByResult(
            input_to_issue_set_mapping=InputToIssueSetMapping(items=tuple(mapping_items)),
            order_by_specs=tuple(order_by_specs),
        )

    @staticmethod
    def _resolve_limit_input(
        limit_input: ResolverInputForLimit, query_resolution_path: EhatQueryResolutionPath
    ) -> ResolveLimitResult:
        limit = limit_input.limit
        if limit is not None and limit < 0:
            return ResolveLimitResult(
                limit=limit,
                input_to_issue_set_mapping=InputToIssueSetMapping.from_one_item(
                    resolver_input=limit_input,
                    issue_set=EhatQueryResolutionIssueSet.from_issue(
                        InvalidLimitIssue.from_parameters(limit=limit, query_resolution_path=query_resolution_path),
                    ),
                ),
            )
        return ResolveLimitResult(limit=limit, input_to_issue_set_mapping=InputToIssueSetMapping.empty_instance())

    @staticmethod
    def _resolve_min_max_only_input(
        min_max_only_input: ResolverInputForMinMaxOnly,
        query_resolution_path: EhatQueryResolutionPath,
        metric_inputs: Tuple[ResolverInputForMetric, ...],
        group_by_item_inputs: Tuple[ResolverInputForGroupByItem, ...],
        order_by_item_inputs: Tuple[ResolverInputForOrderByItem, ...],
        limit_input: ResolverInputForLimit,
    ) -> ResolveMinMaxOnlyResult:
        min_max_only = min_max_only_input.min_max_only
        if min_max_only:
            if (
                metric_inputs
                or order_by_item_inputs
                or (limit_input.limit is not None)
                or len(group_by_item_inputs) != 1
            ):
                return ResolveMinMaxOnlyResult(
                    min_max_only=min_max_only,
                    input_to_issue_set_mapping=InputToIssueSetMapping.from_one_item(
                        resolver_input=min_max_only_input,
                        issue_set=EhatQueryResolutionIssueSet.from_issue(
                            InvalidMinMaxOnlyIssue.from_parameters(
                                min_max_only=min_max_only, query_resolution_path=query_resolution_path
                            ),
                        ),
                    ),
                )
        return ResolveMinMaxOnlyResult(
            min_max_only=min_max_only, input_to_issue_set_mapping=InputToIssueSetMapping.empty_instance()
        )

    @staticmethod
    def _resolve_apply_group_by_input(
        apply_group_by_input: ResolverInputForApplyGroupBy,
        metric_inputs: Tuple[ResolverInputForMetric, ...],
        query_resolution_path: EhatQueryResolutionPath,
    ) -> ResolveApplyGroupByResult:
        if metric_inputs and not apply_group_by_input.apply_group_by:
            return ResolveApplyGroupByResult(
                apply_group_by=apply_group_by_input.apply_group_by,
                input_to_issue_set_mapping=InputToIssueSetMapping.from_one_item(
                    resolver_input=apply_group_by_input,
                    issue_set=EhatQueryResolutionIssueSet.from_issue(
                        InvalidApplyGroupByIssue.from_parameters(
                            apply_group_by=apply_group_by_input.apply_group_by,
                            metric_inputs=metric_inputs,
                            query_resolution_path=query_resolution_path,
                        ),
                    ),
                ),
            )
        return ResolveApplyGroupByResult(
            apply_group_by=apply_group_by_input.apply_group_by,
            input_to_issue_set_mapping=InputToIssueSetMapping.empty_instance(),
        )

    def _build_filter_spec_lookup(
        self,
        resolution_dag: GroupByItemResolutionDag,
    ) -> FilterSpecResolutionLookUp:
        where_filter_spec_resolver = WhereFilterSpecResolver(
            manifest_lookup=self._manifest_lookup,
            resolution_dag=resolution_dag,
            spec_pattern_factory=self._where_filter_pattern_factory,
        )

        return where_filter_spec_resolver.resolve_lookup()

    @ehat_log_duration()
    def resolve_query(self, resolver_input_for_query: ResolverInputForQuery) -> EhatQueryResolution:
        """Resolve the query into specs that can be passed into the next stage in query processing."""
        metric_inputs = resolver_input_for_query.metric_inputs
        group_by_item_inputs = resolver_input_for_query.group_by_item_inputs
        order_by_item_inputs = resolver_input_for_query.order_by_item_inputs
        limit_input = resolver_input_for_query.limit_input
        query_level_filter_input = resolver_input_for_query.filter_input
        min_max_only_input = resolver_input_for_query.min_max_only
        apply_group_by_input = resolver_input_for_query.apply_group_by

        mappings_to_merge: List[InputToIssueSetMapping] = []

        # Resolve metrics.
        resolve_metrics_result = self._resolve_metric_inputs(
            metric_inputs=metric_inputs,
            query_resolution_path=EhatQueryResolutionPath.empty_instance(),
        )
        mappings_to_merge.append(resolve_metrics_result.input_to_issue_set_mapping)
        metric_specs = resolve_metrics_result.metric_specs

        # Define a resolution path for issues where the input is considered to be the whole query.
        query_resolution_path = EhatQueryResolutionPath.from_path_item(
            QueryGroupByItemResolutionNode.create(
                parent_nodes=(),
                metrics_in_query=tuple(metric_spec.reference for metric_spec in metric_specs),
                where_filter_intersection=query_level_filter_input.where_filter_intersection,
            )
        )

        # Check that the query contains metrics or group by items.
        resolve_metrics_or_group_by_result = self._resolve_has_metric_or_group_by_inputs(
            resolver_input_for_query=resolver_input_for_query, query_resolution_path=query_resolution_path
        )
        mappings_to_merge.append(resolve_metrics_or_group_by_result.input_to_issue_set_mapping)

        # Resolve limit
        resolve_limit_result = self._resolve_limit_input(
            limit_input=limit_input,
            query_resolution_path=query_resolution_path,
        )
        mappings_to_merge.append(resolve_limit_result.input_to_issue_set_mapping)

        # Resolve min max only
        resolve_min_max_only_result = self._resolve_min_max_only_input(
            min_max_only_input=min_max_only_input,
            query_resolution_path=query_resolution_path,
            metric_inputs=metric_inputs,
            group_by_item_inputs=group_by_item_inputs,
            order_by_item_inputs=order_by_item_inputs,
            limit_input=limit_input,
        )
        mappings_to_merge.append(resolve_min_max_only_result.input_to_issue_set_mapping)

        # Resolve apply group by
        resolve_apply_group_by_result = self._resolve_apply_group_by_input(
            apply_group_by_input=apply_group_by_input,
            metric_inputs=metric_inputs,
            query_resolution_path=query_resolution_path,
        )
        mappings_to_merge.append(resolve_apply_group_by_result.input_to_issue_set_mapping)

        # Early stop before resolving further as with invalid metrics, the errors won't be as useful.
        issue_set_mapping_so_far = InputToIssueSetMapping.merge_iterable(mappings_to_merge)
        if issue_set_mapping_so_far.has_issues:
            return EhatQueryResolution(
                query_spec=None,
                resolution_dag=None,
                filter_spec_lookup=FilterSpecResolutionLookUp.empty_instance(),
                input_to_issue_set=issue_set_mapping_so_far,
                queried_semantic_models=(),
            )

        # Resolve group by items.
        resolve_group_by_item_result = self._resolve_group_by_items_result(
            metric_references=tuple(metric_spec.reference for metric_spec in metric_specs),
            group_by_item_inputs=group_by_item_inputs,
            filter_input=query_level_filter_input,
        )
        resolution_dag = resolve_group_by_item_result.resolution_dag
        group_by_item_specs = resolve_group_by_item_result.group_by_item_specs
        mappings_to_merge.append(resolve_group_by_item_result.input_to_issue_set_mapping)

        # Resolve order by.
        resolve_order_by_result = self._resolve_order_by(
            resolver_inputs_for_order_by_items=order_by_item_inputs,
            metric_specs=metric_specs,
            group_by_item_specs=group_by_item_specs,
            query_resolution_path=query_resolution_path,
        )
        order_by_specs = resolve_order_by_result.order_by_specs
        if resolve_order_by_result.input_to_issue_set_mapping.has_issues:
            mappings_to_merge.append(resolve_order_by_result.input_to_issue_set_mapping)

        # Resolve all where filters in the DAG and generate mappings if there are issues.
        filter_spec_lookup = self._build_filter_spec_lookup(resolution_dag)
        for filter_spec_resolution in filter_spec_lookup.spec_resolutions:
            if filter_spec_resolution.issue_set.has_issues:
                mappings_to_merge.append(
                    InputToIssueSetMapping.from_one_item(
                        resolver_input=ResolverInputForWhereFilterIntersection(
                            filter_resolution_path=filter_spec_resolution.filter_location_path,
                            where_filter_intersection=filter_spec_resolution.where_filter_intersection,
                            object_builder_str=filter_spec_resolution.object_builder_str,
                        ),
                        issue_set=filter_spec_resolution.issue_set,
                    )
                )

        for non_parseable_resolution in filter_spec_lookup.non_parsable_resolutions:
            filter_resolver_input = ResolverInputForWhereFilterIntersection(
                filter_resolution_path=non_parseable_resolution.filter_location_path,
                where_filter_intersection=non_parseable_resolution.where_filter_intersection,
                object_builder_str=None,
            )
            mappings_to_merge.append(
                InputToIssueSetMapping.from_one_item(
                    resolver_input=filter_resolver_input,
                    issue_set=non_parseable_resolution.issue_set,
                )
            )

        # Return if there are any errors as issues generated by later validations may not make sense otherwise.
        issue_set_mapping_so_far = InputToIssueSetMapping.merge_iterable(mappings_to_merge)
        if issue_set_mapping_so_far.has_issues:
            return EhatQueryResolution(
                query_spec=None,
                resolution_dag=resolution_dag,
                filter_spec_lookup=filter_spec_lookup,
                input_to_issue_set=issue_set_mapping_so_far,
                queried_semantic_models=(),
            )

        # No errors.
        linkable_spec_set = group_specs_by_type(group_by_item_specs)
        logger.debug(
            LazyFormat(lambda: f"Group-by-items were resolved to:\n{ehat_pformat(linkable_spec_set.linkable_specs)}")
        )

        # Run post-resolution validation rules to generate issues that are generated at the query-level.
        query_level_issue_set = self._post_resolution_query_validator.validate_query(
            resolution_dag=resolution_dag,
            resolver_input_for_query=resolver_input_for_query,
            validation_rules=(
                MetricTimeQueryValidationRule(
                    manifest_lookup=self._manifest_lookup,
                    resolver_input_for_query=resolver_input_for_query,
                    resolve_group_by_item_result=resolve_group_by_item_result,
                    resolve_metric_result=resolve_metrics_result,
                ),
                DuplicateMetricValidationRule(
                    manifest_lookup=self._manifest_lookup,
                    resolver_input_for_query=resolver_input_for_query,
                    resolve_group_by_item_result=resolve_group_by_item_result,
                    resolve_metric_result=resolve_metrics_result,
                ),
                UniqueOutputColumnValidationRule(
                    manifest_lookup=self._manifest_lookup,
                    resolver_input_for_query=resolver_input_for_query,
                    resolve_group_by_item_result=resolve_group_by_item_result,
                    resolve_metric_result=resolve_metrics_result,
                ),
            ),
        )

        if query_level_issue_set.has_issues:
            mappings_to_merge.append(
                InputToIssueSetMapping(
                    (
                        InputToIssueSetMappingItem(
                            resolver_input=resolver_input_for_query,
                            issue_set=query_level_issue_set,
                        ),
                    )
                )
            )

        issue_set_mapping = InputToIssueSetMapping.merge_iterable(mappings_to_merge)

        if issue_set_mapping.has_issues:
            return EhatQueryResolution(
                query_spec=None,
                resolution_dag=resolution_dag,
                filter_spec_lookup=filter_spec_lookup,
                input_to_issue_set=issue_set_mapping,
                queried_semantic_models=(),
            )

        model_reference_set = set(resolve_group_by_item_result.linkable_element_set.derived_from_semantic_models)
        for filter_spec_resolution in filter_spec_lookup.spec_resolutions:
            model_reference_set.update(
                set(filter_spec_resolution.resolved_group_by_item_set.derived_from_semantic_models)
            )

        # Collect all semantic models referenced by the query.
        semantic_models_in_group_by_items = set(
            resolve_group_by_item_result.linkable_element_set.derived_from_semantic_models
        )
        each_group_bys = resolve_group_by_item_result.each_group_bys
        for each in each_group_bys:
            semantic_models_in_group_by_items.update(each.rows.model_references)
        semantic_models_in_filters = set(
            itertools.chain.from_iterable(
                filter_spec_resolution.resolved_group_by_item_set.derived_from_semantic_models
                for filter_spec_resolution in filter_spec_lookup.spec_resolutions
            )
        )
        semantic_models_in_filters.update(
            itertools.chain.from_iterable(
                exists_resolution.match.model_references for exists_resolution in filter_spec_lookup.exists_resolutions
            )
        )
        simple_metric_semantic_models = self._get_models_for_simple_metrics(resolution_dag)

        queried_semantic_models = set.union(
            semantic_models_in_group_by_items,
            semantic_models_in_filters,
            simple_metric_semantic_models,
        )
        queried_semantic_models -= {SemanticModelDerivation.VIRTUAL_SEMANTIC_MODEL_REFERENCE}

        # Sanity check to make sure that all queried semantic models are in the model.
        models_not_in_manifest = queried_semantic_models - {
            semantic_model.reference for semantic_model in self._manifest_lookup.semantic_manifest.semantic_models
        }

        # There are no known cases where this should happen, but adding this check just in case there's a bug where
        # a metric alias is used incorrectly.
        if len(models_not_in_manifest) > 0:
            logger.error(
                LazyFormat(
                    "Semantic references that aren't in the manifest were found in the set used in"
                    " a query. This is a bug, and to avoid potential issues, they will be filtered out.",
                    models_not_in_manifest=models_not_in_manifest,
                )
            )
        queried_semantic_models -= models_not_in_manifest

        return EhatQueryResolution(
            query_spec=EhatQuerySpec(
                metric_specs=metric_specs,
                dimension_specs=linkable_spec_set.dimension_specs,
                entity_specs=linkable_spec_set.entity_specs,
                time_dimension_specs=linkable_spec_set.time_dimension_specs,
                each_group_bys=each_group_bys,
                order_by_specs=tuple(order_by_specs),
                limit=limit_input.limit,
                filter_intersection=query_level_filter_input.where_filter_intersection,
                filter_spec_resolution_lookup=filter_spec_lookup,
                min_max_only=min_max_only_input.min_max_only,
                apply_group_by=apply_group_by_input.apply_group_by,
                input_spec_order=InputSpecOrder(
                    group_by_item_specs=group_by_item_specs,
                    metric_specs=metric_specs,
                ),
            ),
            resolution_dag=resolution_dag,
            filter_spec_lookup=filter_spec_lookup,
            input_to_issue_set=issue_set_mapping,
            queried_semantic_models=tuple(sorted(queried_semantic_models)),
            other_paths=self._find_other_paths(
                metric_specs, group_by_item_inputs, order_by_item_inputs, filter_spec_lookup
            ),
        )

    def _find_other_paths(
        self,
        metric_specs: Sequence[MetricSpec],
        group_by_item_inputs: Sequence[ResolverInputForGroupByItem],
        order_by_item_inputs: Sequence[ResolverInputForOrderByItem],
        filter_spec_lookup: FilterSpecResolutionLookUp,
    ) -> Tuple[OtherPaths, ...]:
        """Return the other join paths for the names in the query.

        This doesn't include filters in the definition of a metric, as those aren't in the query.
        """
        filter_resolutions = tuple(
            resolution
            for resolution in filter_spec_lookup.spec_resolutions
            if resolution.lookup_key.filter_location.location_type is WhereFilterLocationType.QUERY
        )
        metric_references = tuple(metric_spec.reference for metric_spec in metric_specs)
        finder = OtherPathFinder(self._manifest_lookup)
        finder.add_names(
            metric_references=metric_references,
            name_patterns=dict.fromkeys(
                (
                    *(group_by_item_input.spec_pattern for group_by_item_input in group_by_item_inputs),
                    *(
                        possible_input.spec_pattern
                        for order_by_item_input in order_by_item_inputs
                        for possible_input in order_by_item_input.possible_inputs
                    ),
                    *(resolution.spec_pattern for resolution in filter_resolutions),
                )
            ),
        )
        for resolution in filter_resolutions:
            match resolution.lookup_key.call_parameter_set:
                case MetricCallParameterSet() as metric_call:
                    finder.add_metric_call(metric_references, metric_call)
        return finder.other_paths

    def _get_models_for_simple_metrics(self, resolution_dag: GroupByItemResolutionDag) -> Set[SemanticModelReference]:
        """Return the semantic model references for all simple metrics used in the query."""
        resolution_dag_node_set = resolution_dag.sink_node.inclusive_ancestors()

        simple_metric_references: MutableOrderedSet[MetricReference] = MutableOrderedSet()

        # Collect simple metrics.
        for simple_metric_node in resolution_dag_node_set.simple_metric_nodes:
            simple_metric_references.add(simple_metric_node.metric_reference)

        # For conversion metrics, get the input conversion metric through the metric since those
        # aren't in the DAG.
        for metric_node in resolution_dag_node_set.complex_metric_nodes:
            metric = self._manifest_lookup.metric_lookup.get_metric(metric_node.metric_reference)
            conversion_type_params = metric.type_params.conversion_type_params
            if conversion_type_params is None:
                continue

            assert conversion_type_params.base_metric is not None, "A conversion metric must have a base metric."
            assert (
                conversion_type_params.conversion_metric is not None
            ), "A conversion metric must have an input conversion metric."
            # The input base metric should be in the DAG, but just in case.
            simple_metric_references.add(MetricReference(conversion_type_params.base_metric.name))
            simple_metric_references.add(MetricReference(conversion_type_params.conversion_metric.name))

        model_references: MutableOrderedSet[SemanticModelReference] = MutableOrderedSet()
        for simple_metric_reference in simple_metric_references:
            metric = self._manifest_lookup.metric_lookup.get_metric(simple_metric_reference)
            metric_aggregation_params = metric.type_params.metric_aggregation_params
            if metric_aggregation_params is None:
                raise InvalidManifestException(
                    LazyFormat("Metric does not have `metric_aggregation_params` set", metric=metric)
                )
            model_references.add(SemanticModelReference(metric_aggregation_params.semantic_model))

        return model_references
