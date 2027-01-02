from __future__ import annotations

import datetime
import logging
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

from ehat_semantics.errors.error_classes import InvalidQueryException, UnableToSatisfyQueryError
from ehat_semantics.filters.time_constraint import TimeRangeConstraint
from ehat_semantics.model.semantic_manifest_lookup import SemanticManifestLookup
from ehat_semantics.naming.dunder_scheme import DunderNamingScheme
from ehat_semantics.naming.metric_scheme import MetricNamingScheme
from ehat_semantics.naming.naming_scheme import QueryItemLocation
from ehat_semantics.naming.object_builder_scheme import ObjectBuilderNamingScheme
from ehat_semantics.protocols.query_parameter import (
    GroupByQueryParameter,
    MetricQueryParameter,
    OrderByQueryParameter,
    SavedQueryParameter,
)
from ehat_semantics.query.group_by_item.filter_spec_resolution.filter_pattern_factory import (
    DefaultWhereFilterPatternFactory,
    WhereFilterPatternFactory,
)
from ehat_semantics.query.group_by_item.group_by_item_resolver import GroupByItemResolver
from ehat_semantics.query.group_by_item.resolution_dag.dag import GroupByItemResolutionDag
from ehat_semantics.query.issues.issues_base import EhatQueryResolutionIssueSet
from ehat_semantics.query.issues.parsing.string_input_parsing_issue import StringInputParsingIssue
from ehat_semantics.query.other_paths import OtherPaths
from ehat_semantics.query.query_resolution import (
    EhatQueryResolution,
    InputToIssueSetMapping,
    InputToIssueSetMappingItem,
)
from ehat_semantics.query.query_resolver import EhatQueryResolver
from ehat_semantics.query.resolver_inputs.base_resolver_inputs import EhatQueryResolverInput
from ehat_semantics.query.resolver_inputs.query_resolver_inputs import (
    InvalidStringInput,
    ResolverInputForApplyGroupBy,
    ResolverInputForGroupByItem,
    ResolverInputForLimit,
    ResolverInputForMetric,
    ResolverInputForMinMaxOnly,
    ResolverInputForOrderByItem,
    ResolverInputForQuery,
    ResolverInputForQueryLevelWhereFilterIntersection,
)
from ehat_semantics.specs.group_by_metric_spec import GroupByMetricSpec
from ehat_semantics.specs.query_param_implementations import DimensionOrEntityParameter, MetricParameter
from ehat_semantics.specs.query_spec import EhatQuerySpec
from ehat_semantics.time.dateutil_adjuster import DateutilTimePeriodAdjuster
from ehat_semantics.toolkit.assert_one_arg import assert_at_most_one_arg_set
from ehat_semantics.toolkit.ehat_logging.lazy_formattable import LazyFormat
from ehat_semantics.toolkit.ehat_logging.pretty_print import ehat_pformat
from ehat_semantics.toolkit.performance_helpers import ehat_log_duration
from ehat_semantics.toolkit.string_helpers import ehat_indent

from ehat_semantic_interfaces.call_parameter_sets import (
    DimensionCallParameterSet,
    EachCallParameterSet,
    InvalidExistsException,
)
from ehat_semantic_interfaces.implementations.filters.where_filter import (
    PydanticWhereFilter,
    PydanticWhereFilterIntersection,
)
from ehat_semantic_interfaces.parsing.text_input.ti_description import QueryItemType
from ehat_semantic_interfaces.parsing.where_filter.exists_template import parse_each
from ehat_semantic_interfaces.parsing.where_filter.jinja_object_parser import JinjaObjectParser
from ehat_semantic_interfaces.protocols import SavedQuery
from ehat_semantic_interfaces.protocols.where_filter import WhereFilter
from ehat_semantic_interfaces.references import DimensionReference, SemanticModelReference
from ehat_semantic_interfaces.type_enums import TimeGranularity

logger = logging.getLogger(__name__)


class EhatQueryParser:
    """Parse input objects from the user into a metric query specification.

    Input objects are converted into *ResolverInput objects and then passed to the query resolver. The query resolver
    returns concrete specs corresponding to the request input / issues with query resolution.

    TODO: Add fuzzy match results.
    """

    def __init__(  # noqa: D107
        self,
        semantic_manifest_lookup: SemanticManifestLookup,
        where_filter_pattern_factory: WhereFilterPatternFactory = DefaultWhereFilterPatternFactory(),
    ) -> None:
        self._manifest_lookup = semantic_manifest_lookup
        self._metric_naming_schemes = (MetricNamingScheme(), ObjectBuilderNamingScheme())
        self._group_by_item_naming_schemes = (ObjectBuilderNamingScheme(), DunderNamingScheme())
        self._where_filter_pattern_factory = where_filter_pattern_factory
        self._time_period_adjuster = DateutilTimePeriodAdjuster()

    def parse_and_validate_saved_query(
        self,
        saved_query_parameter: SavedQueryParameter,
        where_filters: Optional[Sequence[WhereFilter]] = None,
        limit: Optional[int] = None,
        time_constraint_start: Optional[datetime.datetime] = None,
        time_constraint_end: Optional[datetime.datetime] = None,
        order_by_names: Optional[Sequence[str]] = None,
        order_by_parameters: Optional[Sequence[OrderByQueryParameter]] = None,
        min_max_only: bool = False,
        apply_group_by: bool = True,
    ) -> ParseQueryResult:
        """Parse and validate a query using parameters from a pre-defined / saved query.

        Additional parameters act in conjunction with the parameters in the saved query.
        """
        saved_query = self._get_saved_query(saved_query_parameter)

        # Merge interface could streamline this.
        parsed_where_filters: List[WhereFilter] = []
        if saved_query.query_params.where is not None:
            parsed_where_filters.extend(saved_query.query_params.where.where_filters)
        if where_filters is not None:
            parsed_where_filters.extend(where_filters)

        # Order by and limit passed into the query directly should override those in the YAML.
        if order_by_names is None and order_by_parameters is None:
            order_by_names = saved_query.query_params.order_by
        if limit is None:
            limit = saved_query.query_params.limit

        return self.parse_and_validate_query(
            metric_names=saved_query.query_params.metrics,
            metrics=None,
            group_by_names=saved_query.query_params.group_by,
            group_by=None,
            where_constraints=parsed_where_filters,
            where_constraint_strs=None,
            time_constraint_start=time_constraint_start,
            time_constraint_end=time_constraint_end,
            limit=limit,
            order_by_names=order_by_names,
            order_by=order_by_parameters,
            min_max_only=min_max_only,
            apply_group_by=apply_group_by,
        )

    def _get_saved_query(self, saved_query_parameter: SavedQueryParameter) -> SavedQuery:
        matching_saved_queries = [
            saved_query
            for saved_query in self._manifest_lookup.semantic_manifest.saved_queries
            if saved_query.name == saved_query_parameter.name
        ]

        if len(matching_saved_queries) != 1:
            known_saved_query_names = sorted(
                saved_query.name for saved_query in self._manifest_lookup.semantic_manifest.saved_queries
            )
            raise InvalidQueryException(
                f"Did not find saved query `{saved_query_parameter.name}` in known saved queries:\n"
                f"{ehat_pformat(known_saved_query_names)}"
            )

        return matching_saved_queries[0]

    def _get_smallest_requested_metric_time_granularity(
        self, query_spec: EhatQuerySpec, time_constraint: TimeRangeConstraint
    ) -> Optional[TimeGranularity]:
        """Use the finest requested aggregation time key, including named equivalents of metric time."""
        lookup = self._manifest_lookup.metric_lookup
        # A joined date such as a user's signup time must not set the bounds of an orders query.
        time_specs = tuple(
            spec
            for spec in query_spec.time_dimension_specs
            if spec.is_metric_time
            or (
                query_spec.metric_specs
                and all(
                    spec.with_alias(None) in lookup.get_aggregation_time_dimension_specs(metric.reference)
                    for metric in query_spec.metric_specs
                )
            )
        )
        # Prefer standard grains to custom periods of unknown length, as in MinimumTimeGrainPattern.
        grains = [spec.time_granularity for spec in time_specs if spec.time_granularity is not None]
        if grains:
            return min(grains, key=lambda grain: (grain.is_custom_granularity, grain.base_granularity)).base_granularity
        if query_spec.metric_specs:
            # Date parts have no grain. Constrain their source dates before extracting the part,
            # even when the metric's default display grain is coarser (e.g. weekly bookings).
            source_grain = max(
                lookup.get_min_queryable_time_granularity(metric.reference) for metric in query_spec.metric_specs
            )
            # Without a requested grain, two midnight endpoints denote inclusive dates.
            # Explicit clock times, e.g. 02:00 through 05:00, keep sub-day precision.
            date_only = time_constraint.start_time.time() == time_constraint.end_time.time() == datetime.time.min
            return max(source_grain, TimeGranularity.DAY if date_only else TimeGranularity.SECOND)
        return None

    @staticmethod
    def _as_naive_utc(time_value: Optional[datetime.datetime]) -> Optional[datetime.datetime]:
        """Express a time with an offset in UTC, since time dimensions do not have an offset.

        e.g. 2025-02-01T02:00:00+02:00 -> 2025-02-01T00:00:00
        """
        if time_value is None or time_value.tzinfo is None:
            return time_value
        return time_value.astimezone(datetime.timezone.utc).replace(tzinfo=None)

    def _adjust_time_constraint(
        self,
        resolution_dag: GroupByItemResolutionDag,
        query_spec: EhatQuerySpec,
        time_constraint: TimeRangeConstraint,
    ) -> TimeRangeConstraint:
        """Change the time range so that the ends are at the ends of the requested time granularity windows.

        e.g. [2020-01-15, 2020-2-15] with MONTH granularity -> [2020-01-01, 2020-02-29]
        """
        metric_time_granularity = self._get_smallest_requested_metric_time_granularity(query_spec, time_constraint)
        if metric_time_granularity is None:
            group_by_item_resolver = GroupByItemResolver(
                manifest_lookup=self._manifest_lookup,
                resolution_dag=resolution_dag,
            )
            metric_time_granularity = group_by_item_resolver.resolve_min_metric_time_grain()

        return self._time_period_adjuster.expand_time_constraint_to_fill_granularity(
            time_constraint=time_constraint,
            granularity=metric_time_granularity,
        )

    @staticmethod
    def _parse_each(name: str) -> Optional[EachCallParameterSet]:
        """Parse an item such as `EACH(order__tags.tag_name)`, or return `None` if it's something else."""
        try:
            return parse_each(name)
        except InvalidExistsException as e:
            raise InvalidQueryException(str(e)) from e

    def _parse_order_by_names(
        self,
        order_by_names: Sequence[str],
        group_by_each_calls: Sequence[EachCallParameterSet],
    ) -> Sequence[ResolverInputForOrderByItem]:
        resolver_inputs: List[ResolverInputForOrderByItem] = []
        each_column_names = EachCallParameterSet.get_column_names(group_by_each_calls)

        for order_by_name in order_by_names:
            possible_inputs: List[Union[ResolverInputForMetric, ResolverInputForGroupByItem]] = []
            descending = False
            if order_by_name[0] == "-":
                descending = True
                order_by_name_without_prefix = order_by_name[1:]
            else:
                order_by_name_without_prefix = order_by_name

            each_call = self._parse_each(order_by_name_without_prefix)
            if each_call is not None:
                try:
                    group_by_each_call = each_call.find_for_order_by(group_by_each_calls)
                except InvalidExistsException as e:
                    raise InvalidQueryException(str(e)) from e
                resolver_inputs.append(
                    ResolverInputForOrderByItem(
                        input_obj=order_by_name,
                        possible_inputs=(
                            ResolverInputForGroupByItem(
                                input_obj=order_by_name,
                                input_obj_naming_scheme=ObjectBuilderNamingScheme(),
                                spec_pattern=self._where_filter_pattern_factory.create_for_dimension_call_parameter_set(
                                    DimensionCallParameterSet(
                                        entity_path=(),
                                        dimension_reference=DimensionReference(each_column_names[group_by_each_call]),
                                    )
                                ),
                                each_call=each_call,
                            ),
                        )
                        if group_by_each_call is not None
                        else (),
                        descending=descending,
                    )
                )
                continue

            # Aside from the string syntax parsed above, object is the only naming scheme that supports `descending`.
            # Parse objects here to determine `descending` value before moving on to the other naming schemes.
            object_builder_scheme = ObjectBuilderNamingScheme()
            if object_builder_scheme.input_str_follows_scheme(
                order_by_name_without_prefix,
                semantic_manifest_lookup=self._manifest_lookup,
                query_item_location=QueryItemLocation.ORDER_BY,
            ):
                call_parameter_sets = JinjaObjectParser.parse_call_parameter_sets(
                    where_sql_template="{{ " + order_by_name_without_prefix + " }}",
                    custom_granularity_names=self._manifest_lookup.semantic_model_lookup.custom_granularity_names,
                    query_item_location=QueryItemLocation.ORDER_BY,
                )
                if len(call_parameter_sets.dimension_call_parameter_sets) > 0:
                    for dimension_call_parameter_set in call_parameter_sets.dimension_call_parameter_sets:
                        query_item_type = QueryItemType.DIMENSION
                        if dimension_call_parameter_set.descending is not None:
                            descending = dimension_call_parameter_set.descending
                elif len(call_parameter_sets.time_dimension_call_parameter_sets) > 0:
                    for time_dimension_call_parameter_set in call_parameter_sets.time_dimension_call_parameter_sets:
                        query_item_type = QueryItemType.TIME_DIMENSION
                        if time_dimension_call_parameter_set.descending is not None:
                            descending = time_dimension_call_parameter_set.descending
                elif len(call_parameter_sets.entity_call_parameter_sets) > 0:
                    for entity_call_parameter_set in call_parameter_sets.entity_call_parameter_sets:
                        query_item_type = QueryItemType.ENTITY
                        if entity_call_parameter_set.descending is not None:
                            descending = entity_call_parameter_set.descending
                elif len(call_parameter_sets.metric_call_parameter_sets) > 0:
                    for metric_call_parameter_set in call_parameter_sets.metric_call_parameter_sets:
                        query_item_type = QueryItemType.METRIC
                        if metric_call_parameter_set.descending is not None:
                            descending = metric_call_parameter_set.descending

                spec_pattern = object_builder_scheme.spec_pattern(
                    order_by_name_without_prefix,
                    semantic_manifest_lookup=self._manifest_lookup,
                    query_item_location=QueryItemLocation.ORDER_BY,
                )
                if query_item_type == QueryItemType.METRIC:
                    possible_inputs.append(
                        ResolverInputForMetric(
                            input_obj=order_by_name,
                            naming_scheme=object_builder_scheme,
                            spec_pattern=spec_pattern,
                        )
                    )
                else:
                    possible_inputs.append(
                        ResolverInputForGroupByItem(
                            input_obj=order_by_name,
                            input_obj_naming_scheme=object_builder_scheme,
                            spec_pattern=spec_pattern,
                        )
                    )
            else:
                for group_by_item_naming_scheme in set(self._group_by_item_naming_schemes).difference(
                    {object_builder_scheme}
                ):
                    if group_by_item_naming_scheme.input_str_follows_scheme(
                        order_by_name_without_prefix,
                        semantic_manifest_lookup=self._manifest_lookup,
                        query_item_location=QueryItemLocation.ORDER_BY,
                    ):
                        spec_pattern = group_by_item_naming_scheme.spec_pattern(
                            order_by_name_without_prefix,
                            semantic_manifest_lookup=self._manifest_lookup,
                            query_item_location=QueryItemLocation.ORDER_BY,
                        )
                        possible_inputs.append(
                            ResolverInputForGroupByItem(
                                input_obj=order_by_name,
                                input_obj_naming_scheme=group_by_item_naming_scheme,
                                spec_pattern=spec_pattern,
                            )
                        )

                for metric_naming_scheme in set(self._metric_naming_schemes).difference({object_builder_scheme}):
                    if metric_naming_scheme.input_str_follows_scheme(
                        order_by_name_without_prefix,
                        semantic_manifest_lookup=self._manifest_lookup,
                        query_item_location=QueryItemLocation.ORDER_BY,
                    ):
                        spec_pattern = metric_naming_scheme.spec_pattern(
                            order_by_name_without_prefix,
                            semantic_manifest_lookup=self._manifest_lookup,
                            query_item_location=QueryItemLocation.ORDER_BY,
                        )
                        possible_inputs.append(
                            ResolverInputForMetric(
                                input_obj=order_by_name,
                                naming_scheme=metric_naming_scheme,
                                spec_pattern=spec_pattern,
                            )
                        )

            resolver_inputs.append(
                ResolverInputForOrderByItem(
                    input_obj=order_by_name,
                    possible_inputs=tuple(possible_inputs),
                    descending=descending,
                )
            )

        return resolver_inputs

    def _parse_order_by(
        self,
        order_by: Sequence[OrderByQueryParameter],
    ) -> Sequence[ResolverInputForOrderByItem]:
        return tuple(
            order_by_query_parameter.query_resolver_input(semantic_manifest_lookup=self._manifest_lookup)
            for order_by_query_parameter in order_by
        )

    @staticmethod
    def generate_error_message(
        input_to_issue_set: InputToIssueSetMapping,
    ) -> str:
        """Create an error message that formats the inputs / issues."""
        lines: List[str] = ["Got error(s) during query resolution."]
        issue_counter = 0

        for item in input_to_issue_set.items:
            resolver_input = item.resolver_input
            issue_set = item.issue_set

            if not issue_set.has_errors:
                continue

            for error_issue in issue_set.errors:
                issue_counter += 1
                lines.append(f"\nError #{issue_counter}:")
                issue_set_lines: List[str] = [
                    "Message:\n",
                    ehat_indent(error_issue.ui_description(resolver_input)),
                ]
                resolver_input_description = resolver_input.ui_description
                if len(resolver_input_description) > 0:
                    issue_set_lines.extend(
                        (
                            "\nQuery Input:\n",
                            ehat_indent(resolver_input.ui_description),
                        )
                    )

                if len(error_issue.query_resolution_path.resolution_path_nodes) > 0:
                    issue_set_lines.extend(
                        [
                            "\nIssue Location:\n",
                            ehat_indent(error_issue.query_resolution_path.ui_description),
                        ]
                    )

                lines.extend(ehat_indent(issue_set_line) for issue_set_line in issue_set_lines)

        return "\n".join(lines)

    def _raise_exception_if_there_are_errors(
        self,
        input_to_issue_set: InputToIssueSetMapping,
    ) -> None:
        if not input_to_issue_set.merged_issue_set.has_errors:
            return

        raise InvalidQueryException(
            self.generate_error_message(input_to_issue_set=input_to_issue_set), input_to_issue_set=input_to_issue_set
        )

    @ehat_log_duration()
    def parse_and_validate_query(
        self,
        metric_names: Optional[Sequence[str]] = None,
        metrics: Optional[Sequence[MetricQueryParameter]] = None,
        group_by_names: Optional[Sequence[str]] = None,
        group_by: Optional[Tuple[GroupByQueryParameter, ...]] = None,
        limit: Optional[int] = None,
        time_constraint_start: Optional[datetime.datetime] = None,
        time_constraint_end: Optional[datetime.datetime] = None,
        where_constraints: Optional[Sequence[WhereFilter]] = None,
        where_constraint_strs: Optional[Sequence[str]] = None,
        order_by_names: Optional[Sequence[str]] = None,
        order_by: Optional[Sequence[OrderByQueryParameter]] = None,
        min_max_only: bool = False,
        apply_group_by: bool = True,
    ) -> ParseQueryResult:
        """Parse the query into spec objects, validating them in the process.

        e.g. make sure that the given metric is a valid metric name.
        """
        if min_max_only and (metric_names or metrics):
            raise InvalidQueryException("Cannot use min_max_only param for queries with metrics.")
        assert_at_most_one_arg_set(metric_names=metric_names, metrics=metrics)
        assert_at_most_one_arg_set(group_by_names=group_by_names, group_by=group_by)
        assert_at_most_one_arg_set(order_by_names=order_by_names, order_by=order_by)
        assert_at_most_one_arg_set(where_constraints=where_constraints, where_constraint_strs=where_constraint_strs)

        metric_names = metric_names or ()
        metrics = metrics or ()

        group_by_names = group_by_names or ()
        group_by = group_by or ()

        order_by_names = order_by_names or ()
        order_by = order_by or ()

        input_to_issue_set_mapping_item: List[InputToIssueSetMappingItem] = []

        resolver_inputs_for_metrics: List[ResolverInputForMetric] = []
        for metric_name in metric_names:
            resolver_input_for_metric: Optional[EhatQueryResolverInput] = None
            for metric_naming_scheme in self._metric_naming_schemes:
                if metric_naming_scheme.input_str_follows_scheme(
                    metric_name, semantic_manifest_lookup=self._manifest_lookup
                ):
                    resolver_input_for_metric = ResolverInputForMetric(
                        input_obj=metric_name,
                        naming_scheme=metric_naming_scheme,
                        spec_pattern=metric_naming_scheme.spec_pattern(
                            metric_name, semantic_manifest_lookup=self._manifest_lookup
                        ),
                    )
                    resolver_inputs_for_metrics.append(resolver_input_for_metric)
                    break
            if resolver_input_for_metric is None:
                resolver_input_for_metric = InvalidStringInput(metric_name)
                input_to_issue_set_mapping_item.append(
                    InputToIssueSetMappingItem(
                        resolver_input=resolver_input_for_metric,
                        issue_set=EhatQueryResolutionIssueSet.from_issue(
                            StringInputParsingIssue.from_parameters(
                                input_str=metric_name,
                            )
                        ),
                    )
                )

        for metric_query_parameter in metrics:
            resolver_inputs_for_metrics.append(
                metric_query_parameter.query_resolver_input(semantic_manifest_lookup=self._manifest_lookup)
            )

        resolver_inputs_for_group_by_items: List[ResolverInputForGroupByItem] = []
        for group_by_name in group_by_names:
            each_call = self._parse_each(group_by_name)
            if each_call is not None:
                resolver_inputs_for_group_by_items.append(
                    ResolverInputForGroupByItem(
                        input_obj=group_by_name,
                        input_obj_naming_scheme=ObjectBuilderNamingScheme(),
                        spec_pattern=self._where_filter_pattern_factory.create_for_entity_call_parameter_set(
                            each_call.rows.entity
                        ),
                        each_call=each_call,
                    )
                )
                continue

            resolver_input_for_group_by_item: Optional[EhatQueryResolverInput] = None
            for group_by_item_naming_scheme in self._group_by_item_naming_schemes:
                if group_by_item_naming_scheme.input_str_follows_scheme(
                    group_by_name, semantic_manifest_lookup=self._manifest_lookup
                ):
                    spec_pattern = group_by_item_naming_scheme.spec_pattern(
                        group_by_name, semantic_manifest_lookup=self._manifest_lookup
                    )
                    resolver_input_for_group_by_item = ResolverInputForGroupByItem(
                        input_obj=group_by_name,
                        input_obj_naming_scheme=group_by_item_naming_scheme,
                        spec_pattern=spec_pattern,
                    )
                    resolver_inputs_for_group_by_items.append(resolver_input_for_group_by_item)
                    break
            if resolver_input_for_group_by_item is None:
                resolver_input_for_group_by_item = InvalidStringInput(group_by_name)
                input_to_issue_set_mapping_item.append(
                    InputToIssueSetMappingItem(
                        resolver_input=resolver_input_for_group_by_item,
                        issue_set=EhatQueryResolutionIssueSet.from_issue(
                            StringInputParsingIssue.from_parameters(
                                input_str=group_by_name,
                            )
                        ),
                    )
                )

            logger.debug(
                LazyFormat(
                    lambda: "Converted group-by-item input:\n"
                    + ehat_indent(f"Input: {repr(group_by_name)}")
                    + "\n"
                    + ehat_indent(f"Resolver Input: {ehat_pformat(resolver_input_for_group_by_item)}")
                )
            )

        for group_by_parameter in group_by:
            resolver_input_for_group_by_parameter = group_by_parameter.query_resolver_input(
                semantic_manifest_lookup=self._manifest_lookup
            )
            resolver_inputs_for_group_by_items.append(resolver_input_for_group_by_parameter)
            logger.debug(
                LazyFormat(
                    lambda: "Converted group-by-item input:\n"
                    + ehat_indent(f"Input: {repr(group_by_parameter)}")
                    + "\n"
                    + ehat_indent(f"Resolver Input: {ehat_pformat(resolver_input_for_group_by_parameter)}")
                )
            )

        where_filters: List[PydanticWhereFilter] = []

        if where_constraints is not None:
            where_filters.extend(
                [
                    PydanticWhereFilter(where_sql_template=constraint.where_sql_template)
                    for constraint in where_constraints
                ]
            )
        if where_constraint_strs is not None:
            where_filters.extend(
                [
                    PydanticWhereFilter(where_sql_template=where_constraint_str)
                    for where_constraint_str in where_constraint_strs
                ]
            )

        resolver_input_for_filter = ResolverInputForQueryLevelWhereFilterIntersection(
            where_filter_intersection=PydanticWhereFilterIntersection(where_filters=where_filters)
        )

        query_resolver = EhatQueryResolver(
            manifest_lookup=self._manifest_lookup, where_filter_pattern_factory=self._where_filter_pattern_factory
        )

        group_by_each_calls = tuple(
            group_by_input.each_call
            for group_by_input in resolver_inputs_for_group_by_items
            if group_by_input.each_call is not None
        )
        resolver_inputs_for_order_by: List[ResolverInputForOrderByItem] = []
        resolver_inputs_for_order_by.extend(
            self._parse_order_by_names(order_by_names=order_by_names, group_by_each_calls=group_by_each_calls)
        )
        resolver_inputs_for_order_by.extend(self._parse_order_by(order_by=order_by))

        resolver_input_for_limit = ResolverInputForLimit(limit=limit)
        resolver_input_for_min_max_only = ResolverInputForMinMaxOnly(min_max_only=min_max_only)
        resolver_input_for_apply_group_by = ResolverInputForApplyGroupBy(apply_group_by=apply_group_by)

        resolver_input_for_query = ResolverInputForQuery(
            metric_inputs=tuple(resolver_inputs_for_metrics),
            group_by_item_inputs=tuple(resolver_inputs_for_group_by_items),
            order_by_item_inputs=tuple(resolver_inputs_for_order_by),
            limit_input=resolver_input_for_limit,
            filter_input=resolver_input_for_filter,
            min_max_only=resolver_input_for_min_max_only,
            apply_group_by=resolver_input_for_apply_group_by,
        )

        # We emit aliases unquoted, so SQL treats 'bookings ' and 'bookings' as the
        # same name. Reject invalid aliases before checking uniqueness or binding ORDER BY.
        for output in resolver_input_for_query.metric_inputs + resolver_input_for_query.group_by_item_inputs:
            alias = output.alias
            # Allow dollar signs after the first character (e.g. bookings$total).
            if alias is not None and (alias.startswith("$") or not alias.replace("$", "_").isidentifier()):
                raise InvalidQueryException(f"Output alias {alias!r} must be an unquoted identifier.")

        logger.debug(
            LazyFormat(lambda: "Resolver input for query is:\n" + ehat_indent(ehat_pformat(resolver_input_for_query)))
        )

        query_resolution = query_resolver.resolve_query(resolver_input_for_query)

        logger.debug(LazyFormat("Resolved query", query_resolution=query_resolution))

        self._raise_exception_if_there_are_errors(
            input_to_issue_set=query_resolution.input_to_issue_set.merge(
                InputToIssueSetMapping(tuple(input_to_issue_set_mapping_item))
            ),
        )

        query_spec = query_resolution.checked_query_spec
        assert query_resolution.resolution_dag is not None
        if time_constraint_start is not None or time_constraint_end is not None:
            start = self._as_naive_utc(time_constraint_start) or TimeRangeConstraint.ALL_TIME_BEGIN()
            end = self._as_naive_utc(time_constraint_end) or TimeRangeConstraint.ALL_TIME_END()
            if end < start:
                start_label = "default start" if time_constraint_start is None else "start"
                raise UnableToSatisfyQueryError(
                    f"The end time {end} precedes the {start_label} time {start}. Specify an earlier start time."
                )

            time_constraint = TimeRangeConstraint(start_time=start, end_time=end)
            time_constraint = self._adjust_time_constraint(
                resolution_dag=query_resolution.resolution_dag,
                query_spec=query_spec,
                time_constraint=time_constraint,
            )
            # Only an explicit start can expand into an earlier period, e.g. the week of 2000-01-01.
            if time_constraint_start is None and time_constraint.start_time < start:
                time_constraint = TimeRangeConstraint(start_time=start, end_time=time_constraint.end_time)
            logger.debug(LazyFormat(lambda: f"Time constraint after adjustment is: {time_constraint}"))

            return ParseQueryResult(
                query_spec=query_spec.with_time_range_constraint(time_constraint),
                queried_semantic_models=self._find_queried_models(query_resolution),
                other_paths=query_resolution.other_paths,
            )

        return ParseQueryResult(
            query_spec=query_spec,
            queried_semantic_models=self._find_queried_models(query_resolution),
            other_paths=query_resolution.other_paths,
        )

    def _find_queried_models(self, query_resolution: EhatQueryResolution) -> Tuple[SemanticModelReference, ...]:
        """Return the models that the query reads, including the ones for the metrics of its top-level dimensions."""
        query_spec = query_resolution.checked_query_spec
        filter_specs = (
            resolution.resolved_spec.spec
            for resolution in query_spec.filter_spec_resolution_lookup.spec_resolutions
            if resolution.resolved_spec is not None
        )
        entity_and_metric_names = dict.fromkeys(
            (dimension.entity, metric_name)
            for spec in (*query_spec.linkable_specs.as_tuple, *filter_specs)
            if (dimension := self._manifest_lookup.top_level_dimension_lookup.find_for_spec(spec)) is not None
            for metric_name in dimension.metrics
        )
        models = set(query_resolution.queried_semantic_models)
        for entity_name, metric_name in entity_and_metric_names:
            # A filter in the definition of the metric can have such a dimension as well.
            models.update(
                self.parse_and_validate_query(
                    metrics=(MetricParameter(metric_name),), group_by=(DimensionOrEntityParameter(entity_name),)
                ).queried_semantic_models
            )
        return tuple(sorted(models))

    def build_query_spec_for_group_by_metric_source_node(
        self, group_by_metric_spec: GroupByMetricSpec
    ) -> EhatQuerySpec:
        """Query spec that can be used to build a source node for this spec in the DataflowPlanBuilder."""
        return self.parse_and_validate_query(
            metrics=(MetricParameter(group_by_metric_spec.reference.element_name),),
            group_by=(DimensionOrEntityParameter(group_by_metric_spec.metric_subquery_entity_spec.dunder_name),),
        ).query_spec


@dataclass(frozen=True)
class ParseQueryResult:
    """Result of parsing a ehat query."""

    query_spec: EhatQuerySpec
    queried_semantic_models: Tuple[SemanticModelReference, ...]
    # For the names in the query that have multiple paths.
    other_paths: Tuple[OtherPaths, ...]
