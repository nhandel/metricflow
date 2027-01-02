"""Typed inputs, results and errors of `EhatCompiler`."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, NamedTuple, Optional

from ehat_semantics.query.other_paths import OtherPaths

logger = logging.getLogger(__name__)

QueryErrorCode = Literal[
    "UNKNOWN_METRIC",
    "INVALID_DIMENSION",
    "AMBIGUOUS_JOIN_PATH",
    "UNSUPPORTED_DIALECT_FEATURE",
    "INVALID_FILTER_SYNTAX",
    "INVALID_QUERY",
    "MISSING_METRIC",
    "INVALID_MANIFEST",
    "PRIVATE_METRIC",
]

ItemKind = Literal["dimension", "time_dimension", "entity", "metric"]

_ERROR_SUMMARIES: dict[QueryErrorCode, str] = {
    "UNKNOWN_METRIC": "The metric does not exist",
    "INVALID_DIMENSION": "The dimension or entity is not available for this query",
    "AMBIGUOUS_JOIN_PATH": "It is not clear which join path the name means",
    "UNSUPPORTED_DIALECT_FEATURE": "The SQL dialect does not support this query",
    "INVALID_FILTER_SYNTAX": "A filter could not be parsed",
    "INVALID_QUERY": "The query is not valid",
    "MISSING_METRIC": "The dimension needs a metric in the query",
    "INVALID_MANIFEST": "The semantic manifest is not valid",
    "PRIVATE_METRIC": "The metric is private and can only be used as an input of other metrics",
}

# Names in a manifest, e.g. `listing__country`. Filter values such as `'US'` or `a@b.com` don't match.
_SAFE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EhatQueryError(Exception):
    """A problem with a query or a manifest that the caller can fix.

    The message is built from the code and names of semantic objects. It never contains text of another exception, since
    those can quote the values in a filter. Anything that does not look like a name is left out.
    """

    def __init__(
        self,
        code: QueryErrorCode,
        offending_item: Optional[str] = None,
        candidates: Iterable[str] = (),
        competing_paths: Iterable[str] = (),
    ) -> None:
        """Initializer.

        Args:
            code: The kind of problem.
            offending_item: Name of the metric, dimension, entity or saved query that caused it.
            candidates: Names that could have been meant.
            competing_paths: The names that can be used for a name without a default path, e.g. `buyer__country` and
                `seller__country`.
        """
        self.code = code
        self.offending_item = next(iter(_safe_names((offending_item or "",))), None)
        self.candidates = _safe_names(candidates)
        self.competing_paths = _safe_names(competing_paths)
        self.message = _ERROR_SUMMARIES[code]
        if self.offending_item is not None:
            self.message += f": {self.offending_item}"
        if self.competing_paths:
            self.message += f". Matching paths: {', '.join(self.competing_paths)}"
        elif self.candidates:
            self.message += f". Similar names: {', '.join(self.candidates)}"
        super().__init__(self.message)


def _safe_names(names: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(name for name in names if _SAFE_NAME.fullmatch(name)))


@dataclass(frozen=True)
class ValidationIssue:
    """One finding of the manifest validator. This is for the manifest's author, so it can quote the manifest."""

    # `ERROR` blocks queries. `FUTURE_ERROR` and `WARNING` do not.
    level: str
    message: str
    # The object with the issue, e.g. "with metric `bookings`".
    context: str
    detail: Optional[str]


@dataclass(frozen=True)
class ValidationResult:
    """All findings of the manifest validator."""

    issues: tuple[ValidationIssue, ...]

    @property
    def has_errors(self) -> bool:
        """Whether the manifest can't be queried."""
        return any(issue.level == "ERROR" for issue in self.issues)


class NameAndGrain(NamedTuple):
    """A time dimension and a grain, e.g. `listing__created_at` and `day`."""

    name: str
    grain: str


@dataclass(frozen=True)
class QueryableNames:
    """Names that can be used in queries, qualified with the last entity or role on the way to them."""

    # e.g. `listing__country`. Does not include time dimensions.
    dimension_names: frozenset[str]
    entity_names: frozenset[str]
    # Each time dimension, including `metric_time`, with the grain that's used when the query doesn't specify one.
    time_dimension_grains: tuple[NameAndGrain, ...]


@dataclass(frozen=True)
class SavedQueryGroupBy:
    """An item that a saved query groups by."""

    kind: ItemKind
    # Qualified name without the grain.
    name: str
    # Only set for time dimensions without a date part. Can be a custom grain.
    grain: Optional[str]
    # e.g. `month` for the month number.
    date_part: Optional[str]
    output_column: str


@dataclass(frozen=True)
class SavedQueryFilterItem:
    """An item that the filters of a saved query use."""

    kind: ItemKind
    name: str


@dataclass(frozen=True)
class SavedQueryOrderBy:
    """An output column that a saved query orders by."""

    column: str
    descending: bool


@dataclass(frozen=True)
class SavedQueryExport:
    """A table or view that a saved query is written to."""

    name: str
    export_as: str
    schema_name: Optional[str]
    alias: Optional[str]


@dataclass(frozen=True)
class ResolvedSavedQuery:
    """A saved query with the names, columns and grains that it resolves to."""

    name: str
    description: Optional[str]
    metrics: tuple[str, ...]
    group_by: tuple[SavedQueryGroupBy, ...]
    # As written in the manifest, e.g. `{{ Dimension('listing__country') }} = 'US'`.
    where_filters: tuple[str, ...]
    where_filter_items: tuple[SavedQueryFilterItem, ...]
    order_by: tuple[SavedQueryOrderBy, ...]
    limit: Optional[int]
    exports: tuple[SavedQueryExport, ...]
    # Why the query can't be used, or None. If set, the metrics, group-by items, filter items and order are empty.
    unsupported_reason: Optional[str] = None


@dataclass(frozen=True)
class FilterMetricTimeGrain:
    """A filter on `metric_time`, in the query or in the definition of one of its metrics."""

    # The metrics that the filter applies to.
    metric_names: tuple[str, ...]
    grain: str
    # Grains of the aggregation time dimensions of those metrics.
    base_grains: tuple[str, ...]


@dataclass(frozen=True)
class ResolvedQuerySpec:
    """What the names in a query refer to."""

    # The simple metrics that the queried metrics are computed from, including private ones.
    base_metric_names: tuple[str, ...]
    # Grains of the aggregation time dimensions of the base metrics.
    base_grains: tuple[str, ...]
    # The queried time dimensions. Date parts have no grain and are left out.
    group_by_grains: tuple[NameAndGrain, ...]
    filter_metric_time_grains: tuple[FilterMetricTimeGrain, ...]


@dataclass(frozen=True)
class ReferencedRelation:
    """A table or view that the SQL reads."""

    relation: str
    # `fact` if metrics are aggregated from it, even if it's also joined as a dimension.
    kind: Literal["fact", "dimension", "time_spine"]
    # Column names or expressions of all time dimensions that the manifest defines on the relation.
    time_columns: tuple[str, ...]


@dataclass(frozen=True)
class EmptySetBehavior:
    """What a metric returns in a query without grouping when no rows match."""

    output_column: str
    # `NULL`, `ZERO`, `FILL:<n>`, or `COMPUTED` if it depends on the inputs of the metric.
    on_empty: str


@dataclass(frozen=True)
class CompileResult:
    """The SQL for a query and facts about it."""

    sql: str
    output_columns: tuple[str, ...]
    referenced_relations: tuple[ReferencedRelation, ...]
    empty_set_behaviors: tuple[EmptySetBehavior, ...]
    # Whether a change to some dates of a fact table only affects some dates of the result.
    partition_composable: bool
    # Why the result is not partition composable.
    warnings: tuple[str, ...]
    # The names in the query that could have been used with another join path, e.g. for an agent to check the choice.
    other_paths: tuple[OtherPaths, ...]


@dataclass(frozen=True)
class ReachableDimension:
    """A dimension or entity that the metrics can be grouped by."""

    dim_name: str
    # Entities on the way to the dimension, from the first metric.
    entity_path: tuple[str, ...]
    # Grains that the time dimension can be grouped by, without the finer ones.
    time_grains: tuple[str, ...]


@dataclass(frozen=True)
class UnreachableDimension:
    """A dimension or entity that the metrics can't be grouped by."""

    dim_name: str
    # Code of the `EhatQueryError` for a query with this dimension.
    reason: QueryErrorCode
    competing_paths: tuple[str, ...]


@dataclass(frozen=True)
class GraphInspectionResult:
    """Which of the candidate dimensions the metrics can be grouped by."""

    reachable: tuple[ReachableDimension, ...]
    unreachable: tuple[UnreachableDimension, ...]


@dataclass(frozen=True)
class ChangedDates:
    """Dates of a fact table whose rows changed."""

    # Can have the dialect as a prefix, e.g. `duckdb:analytics.fct_bookings`.
    relation: str
    time_column: str
    # ISO dates or times, e.g. `2024-01-31`.
    dates: tuple[str, ...]


class DateRange(NamedTuple):
    """ISO dates of a range that includes the start and excludes the end."""

    start: str
    end: str


@dataclass(frozen=True)
class AffectedBucketsResult:
    """The `metric_time` periods of a saved query to recompute."""

    full_rebuild_required: bool
    # Sorted and disjoint. Empty if a full rebuild is required.
    ranges: tuple[DateRange, ...] = ()
    # Why a full rebuild is required.
    reason: Optional[str] = None
