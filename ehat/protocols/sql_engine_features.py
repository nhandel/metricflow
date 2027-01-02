from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SqlEngineFeatures:
    """What ehat needs to know about a SQL engine before it renders the SQL, mostly for the optimizers.

    An optimizer that only works on some engines should check a field here instead of the name of the engine.
    """

    # Whether queries returned the same rows with and without ehat's optimizers on the real engine. Without this test,
    # only the optimizers that were already in MetricFlow are used.
    has_tested_optimizers: bool = False

    # Whether GROUP BY has to use the column aliases in the SELECT instead of repeating the expressions.
    use_column_alias_in_group_by: bool = False

    # Whether a column name in WHERE can mean an alias in the same SELECT, which is not standard SQL. This can cause
    # errors or wrong results: https://github.com/ClickHouse/ClickHouse/issues/23194
    has_ambiguous_alias_resolution: bool = False

    # Whether window functions can partition by every type of column. The types of the columns aren't known.
    can_partition_by_any_type: bool = True

    # Whether `DATE_TRUNC` uses the same time zone for every column. If not, the start of a month can be different for two
    # columns with the same time.
    truncates_in_one_time_zone: bool = False

    # Whether `k` is `COALESCE(a.k, b.k)` after `a FULL OUTER JOIN b USING (k)`.
    can_merge_join_keys: bool = False

    # Whether the exact percentile works with GROUP BY. If not, it's only a window function.
    has_percentile_for_group_by: bool = True

    # Whether a SELECT can have percentiles of different values, e.g. the medians of `amount` and `tax`.
    can_mix_percentile_values: bool = True
