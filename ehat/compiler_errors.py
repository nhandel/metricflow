"""Translate the exceptions and issues of the query parser into `EhatQueryError`, without the text that they quote."""

from __future__ import annotations

import functools
import logging
import re
from collections.abc import Callable, Iterable, Iterator, Set
from typing import Optional

from ehat_semantics.errors.error_classes import (
    InformativeUserError,
    InvalidQuerySyntax,
    MissingMetricError,
    RenderSqlTemplateException,
    SemanticManifestConfigurationError,
    UnsupportedEngineFeatureError,
)
from ehat_semantics.query.issues.filter_spec_resolver.invalid_where import WhereFilterParsingIssue
from ehat_semantics.query.issues.group_by_item_resolver.ambiguous_group_by_item import AmbiguousGroupByItemIssue
from ehat_semantics.query.issues.group_by_item_resolver.invalid_use_of_date_part import MetricExcludesDatePartIssue
from ehat_semantics.query.issues.group_by_item_resolver.no_common_items import NoCommonItemsInParents
from ehat_semantics.query.issues.group_by_item_resolver.no_matching_items_for_no_metrics_query import (
    NoMatchingItemsForNoMetricsQuery,
)
from ehat_semantics.query.issues.group_by_item_resolver.no_matching_items_for_simple_metric import (
    NoMatchingItemsForSimpleMetric,
)
from ehat_semantics.query.issues.issues_base import EhatQueryResolutionIssue
from ehat_semantics.query.issues.parsing.cumulative_metric_requires_metric_time import (
    CumulativeMetricRequiresMetricTimeIssue,
)
from ehat_semantics.query.issues.parsing.invalid_metric import InvalidMetricIssue
from ehat_semantics.query.issues.parsing.offset_metric_requires_metric_time import OffsetMetricRequiresMetricTimeIssue
from ehat_semantics.query.query_resolution import InputToIssueSetMapping
from ehat_semantics.query.resolver_inputs.base_resolver_inputs import EhatQueryResolverInput
from ehat_semantics.query.resolver_inputs.query_resolver_inputs import (
    InvalidStringInput,
    ResolverInputForGroupByItem,
    ResolverInputForMetric,
    ResolverInputForWhereFilterIntersection,
)
from ehat_semantics.specs.instance_spec import InstanceSpec, LinkableInstanceSpec
from ehat_semantics.specs.spec_set import group_specs_by_type
from typing_extensions import ParamSpec, TypeVar

from ehat.compiler_models import EhatQueryError
from ehat_semantic_interfaces.call_parameter_sets import ParseJinjaObjectException
from ehat_semantic_interfaces.naming.keywords import METRIC_TIME_ELEMENT_NAME

logger = logging.getLogger(__name__)

P = ParamSpec("P")
T = TypeVar("T")

# The name in an object-builder item, e.g. `listing__country` in "Dimension('listing__country').grain('day')".
_OBJECT_BUILDER_NAME = re.compile(r"(?:Dimension|TimeDimension|Entity|Metric)\(\s*['\"]([^'\"]*)['\"].*", re.DOTALL)


def literal_free_errors(function: Callable[P, T]) -> Callable[P, T]:
    """Raise `EhatQueryError` for any error that the user can fix.

    Other exceptions are bugs in ehat. They pass through unchanged, and can quote the query.
    """

    @functools.wraps(function)
    def _inner(*args: P.args, **kwargs: P.kwargs) -> T:
        try:
            return function(*args, **kwargs)
        except (InformativeUserError, ParseJinjaObjectException) as exception:
            error = _error_for_exception(exception)
        # Raised after the `except` block so that `__context__` doesn't refer to the exception with the quoted text.
        raise error

    return _inner


def _error_for_exception(exception: Exception) -> EhatQueryError:
    match exception:
        case UnsupportedEngineFeatureError():
            return EhatQueryError("UNSUPPORTED_DIALECT_FEATURE")
        case RenderSqlTemplateException() | InvalidQuerySyntax() | ParseJinjaObjectException():
            return EhatQueryError("INVALID_FILTER_SYNTAX")
        case SemanticManifestConfigurationError():
            return EhatQueryError("INVALID_MANIFEST")
        case MissingMetricError():
            return EhatQueryError("MISSING_METRIC", exception.dimension_name)
        case _:
            return EhatQueryError("INVALID_QUERY")


def error_for_issues(
    input_to_issue_set: InputToIssueSetMapping, private_metric_names: Set[str]
) -> Optional[EhatQueryError]:
    """Return the most specific error for the issues, or None if there are no issues."""
    errors = tuple(
        _error_for_issue(issue, item.resolver_input, private_metric_names)
        for item in input_to_issue_set.items
        for error_issue in item.issue_set.errors
        for issue in _with_parent_issues(error_issue)
    )
    # An unknown metric makes other names unresolvable too, so it's the one to report.
    return next((error for error in errors if error.code == "UNKNOWN_METRIC"), errors[0] if errors else None)


def _with_parent_issues(issue: EhatQueryResolutionIssue) -> Iterator[EhatQueryResolutionIssue]:
    """Return the causes of an issue before the issue itself, as they are more specific."""
    for parent_issue in issue.parent_issues:
        yield from _with_parent_issues(parent_issue)
    yield issue


def _error_for_issue(
    issue: EhatQueryResolutionIssue, resolver_input: EhatQueryResolverInput, private_metric_names: Set[str]
) -> EhatQueryError:
    item = _item_name(resolver_input)

    def _public_names(items: Iterable[str]) -> Iterable[str]:
        return (name for name in map(_unwrapped_name, items) if name.lower() not in private_metric_names)

    match issue:
        case InvalidMetricIssue():
            return EhatQueryError("UNKNOWN_METRIC", item, candidates=_public_names(issue.metric_suggestions))
        case WhereFilterParsingIssue():
            return EhatQueryError("INVALID_FILTER_SYNTAX")
        case AmbiguousGroupByItemIssue():
            paths = join_path_names(issue.candidate_set.specs)
            # The candidates can also be parts or grains of the same date.
            if len(paths) > 1:
                return EhatQueryError("AMBIGUOUS_JOIN_PATH", item, competing_paths=paths)
            return EhatQueryError("INVALID_DIMENSION", item, candidates=_dunder_names(issue.candidate_set.specs))
        case NoMatchingItemsForSimpleMetric() if issue.candidate_specs:
            # The name is short for several paths without a default.
            return EhatQueryError("AMBIGUOUS_JOIN_PATH", item, competing_paths=join_path_names(issue.candidate_specs))
        case NoMatchingItemsForSimpleMetric():
            return EhatQueryError("INVALID_DIMENSION", item, candidates=_public_names(issue.suggestions))
        case NoCommonItemsInParents():
            specs = (spec for candidate_set in issue.parent_candidate_sets for spec in candidate_set.specs)
            return EhatQueryError("INVALID_DIMENSION", item, candidates=_dunder_names(specs))
        case MetricExcludesDatePartIssue():
            return EhatQueryError("INVALID_DIMENSION", item, candidates=_dunder_names(issue.candidate_specs))
        case NoMatchingItemsForNoMetricsQuery():
            return EhatQueryError("INVALID_DIMENSION", item)
        case CumulativeMetricRequiresMetricTimeIssue() | OffsetMetricRequiresMetricTimeIssue():
            return EhatQueryError("INVALID_QUERY", issue.metric_reference.element_name, (METRIC_TIME_ELEMENT_NAME,))
        case _:
            return EhatQueryError("INVALID_QUERY", item)


def _item_name(resolver_input: EhatQueryResolverInput) -> Optional[str]:
    """Return the name in an input, or None if it's not certain that it only has a name.

    Don't use `ui_description` here, since that has the text of the filter.
    """
    match resolver_input:
        case (
            ResolverInputForMetric(input_obj=str(text))
            | ResolverInputForGroupByItem(input_obj=str(text))
            | InvalidStringInput(input_obj=text)
            | ResolverInputForWhereFilterIntersection(object_builder_str=str(text))
        ):
            return _unwrapped_name(text)
        case _:
            return None


def _unwrapped_name(item: str) -> str:
    """Return the name in the object-builder syntax. e.g. "Entity('listing')" -> "listing"."""
    match_result = _OBJECT_BUILDER_NAME.fullmatch(item)
    return match_result.group(1) if match_result else item


def join_path_names(specs: Iterable[InstanceSpec]) -> tuple[str, ...]:
    """Return the distinct names without grains or date parts, e.g. `buyer__home_state`.

    For a metric in a filter, that's the name to use in its `group_by`.
    """
    spec_set = group_specs_by_type(specs)
    metric_entities = tuple(spec.metric_subquery_entity_spec for spec in spec_set.group_by_metric_specs)
    items: tuple[LinkableInstanceSpec, ...] = (
        *spec_set.dimension_specs,
        *spec_set.time_dimension_specs,
        *spec_set.entity_specs,
        *metric_entities,
    )
    return tuple(
        sorted({"__".join((*(link.element_name for link in spec.entity_links), spec.element_name)) for spec in items})
    )


def _dunder_names(specs: Iterable[LinkableInstanceSpec]) -> tuple[str, ...]:
    return tuple(sorted({spec.dunder_name for spec in specs}))
