from __future__ import annotations

from ehat_semantic_interfaces.enum_extension import ExtendedEnum


class AggregationType(ExtendedEnum):
    """Aggregation methods for measures."""

    SUM = "sum"
    MIN = "min"
    MAX = "max"
    COUNT_DISTINCT = "count_distinct"
    SUM_BOOLEAN = "sum_boolean"
    AVERAGE = "average"
    PERCENTILE = "percentile"
    MEDIAN = "median"
    COUNT = "count"
    # Whether the `expr` is true for at least one row.
    ANY = "any"
    # The `expr` in the row with the lowest or highest `order_by`.
    MIN_BY = "min_by"
    MAX_BY = "max_by"

    @property
    def uses_one_row(self) -> bool:
        """Whether the value is from one of the rows, which `order_by` chooses."""
        return self in (AggregationType.MIN_BY, AggregationType.MAX_BY)
