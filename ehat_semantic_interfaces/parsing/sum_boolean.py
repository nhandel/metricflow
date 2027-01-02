from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable
from typing import Optional

import yaml

logger = logging.getLogger(__name__)


def check_for_sum_boolean(definition: object) -> None:
    """Raise a `ValueError` with the replacement if a semantic model or a metric uses `sum_boolean`, which doesn't exist.

    `definition` is from YAML or JSON, and nothing else is checked yet. After that, the `expr` for the replacement is lost.
    """
    problems = tuple(_find_problems(definition))
    if problems:
        raise ValueError("\n".join(problems))


def _find_problems(definition: object) -> Iterable[str]:
    match definition:
        case {"measures": [*measures], **model}:
            for position, measure in enumerate(measures, start=1):
                match measure:
                    case {"agg": str(agg), **settings} if _is_sum_boolean(agg):
                        name = settings.get("name")
                        condition = _get_condition(settings.get("expr"), name)
                        where = settings.get("where")
                        combined_where = f"({where}) AND ({condition})" if where else condition
                        yield _describe_problem(
                            subject=f"Measure {f'`{name}`' if name else position} in semantic model `{model.get('name')}`",
                            condition=condition,
                            non_additive_dimension=settings.get("non_additive_dimension"),
                            count=f"`agg: count` without an `expr` and with `{_to_yaml('where', combined_where)}`",
                        )
        case {
            "type_params": {"metric_aggregation_params": {"agg": str(agg), **aggregation}, **type_params},
            **metric,
        } if _is_sum_boolean(agg):
            condition = _get_condition(type_params.get("expr"), metric.get("name"))
            yield _describe_problem(
                subject=f"Metric `{metric.get('name')}`",
                condition=condition,
                non_additive_dimension=aggregation.get("non_additive_dimension"),
                count=f'`agg: count` with `expr: "1"`, and a `filter` on dimensions that says the same as `{condition}`',
            )


def _is_sum_boolean(agg: str) -> bool:
    return agg.lower() == "sum_boolean"


def _get_condition(expr: Optional[object], name: Optional[object]) -> str:
    """Without an `expr`, it's the column with the name of the measure or metric.

    This keeps the line break at the end, as the last line can have a comment, e.g. `is_paid -- or free`.
    """
    return str(name or "<condition>") if expr is None or expr == "" else str(expr)


def _describe_problem(subject: str, condition: str, non_additive_dimension: Optional[object], count: str) -> str:
    """Describe the replacements. `count` is the one that leaves out groups without a match.

    There is no such replacement with a `non_additive_dimension`. The condition would come before the choice of the day, so the
    result would be the count of the first or last day that has a match, and not of the first or last day.
    """
    replacement = _to_yaml("expr", f"CASE WHEN {condition} THEN 1 ELSE 0 END")
    return (
        f"{subject} has `agg: sum_boolean`, which doesn't exist anymore. For the same numbers, use `agg: sum` with "
        f"`{replacement}`." + ("" if non_additive_dimension else f" To leave out groups without a match, use {count}.")
    )


def _to_yaml(key: str, sql: str) -> str:
    """Return YAML in one line with quotes if the SQL needs them, e.g. for `'a' = tag_name`.

    It can be copied to its own line, and between the braces of `{name: gifts, ...}`, where `tag_name IN ('a', 'b')` needs quotes.
    """
    if "\n" in sql:
        return f"{key}: {json.dumps(sql, ensure_ascii=False)}"
    # Without the braces
    return yaml.safe_dump({key: sql}, default_flow_style=True, width=math.inf, allow_unicode=True).strip()[1:-1]
