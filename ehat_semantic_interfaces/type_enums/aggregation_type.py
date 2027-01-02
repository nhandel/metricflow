from __future__ import annotations

from ehat_semantic_interfaces.enum_extension import ExtendedEnum


class AggregationType(ExtendedEnum):
    """Aggregation methods for measures."""

    SUM = "sum"
    MIN = "min"
    MAX = "max"
    COUNT_DISTINCT = "count_distinct"
    AVERAGE = "average"
    PERCENTILE = "percentile"
    MEDIAN = "median"
    COUNT = "count"
    # The sample standard deviation, which divides by the number of values minus one. NULL for fewer than two values.
    STDDEV = "stddev"
    # Whether the `expr` is true for at least one row.
    ANY = "any"
    # The `expr` in the row with the lowest or highest `order_by`. In a metric, that's one row for each group of the query, and
    # not a balance, which is the sum of e.g. the last row of each account. `non_additive_dimension` is for balances.
    # If the `expr` is true or false, a metric needs e.g. `CASE WHEN is_paid THEN 1 ELSE 0 END`, as PostgreSQL has no `MAX` for
    # that. BigQuery can't group by floating-point numbers, so cast such a dimension in its `expr`.
    MIN_BY = "min_by"
    MAX_BY = "max_by"

    @property
    def uses_one_row(self) -> bool:
        """Whether the value is from one of the rows, which `order_by` chooses."""
        return self in (AggregationType.MIN_BY, AggregationType.MAX_BY)
