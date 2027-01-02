from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from typing import Optional

logger = logging.getLogger(__name__)


def check_for_sum_boolean(definition: Mapping[str, object]) -> None:
    """Raise a `ValueError` with the replacement if a semantic model or a metric uses `sum_boolean`, which doesn't exist.

    `definition` is from YAML or JSON, and nothing else is checked yet. After that, the `expr` for the replacement is lost.
    """
    problems = tuple(_find_problems(definition))
    if problems:
        raise ValueError("\n".join(problems))


def _find_problems(definition: Mapping[str, object]) -> Iterable[str]:
    name = definition.get("name")
    match definition:
        case {"measures": [*measures]}:
            for measure in measures:
                match measure:
                    case {"name": measure_name, "agg": str(agg), **settings} if _is_sum_boolean(agg):
                        condition = _get_condition(settings.get("expr"), measure_name)
                        where = settings.get("where")
                        yield (
                            _describe_sum(f"Measure `{measure_name}` in semantic model `{name}`", condition)
                            + "`agg: count` without an `expr` and with "
                            + f"`where: {f'({where}) AND ({condition})' if where else condition}`."
                        )
        case {"type_params": {"metric_aggregation_params": {"agg": str(agg)}, **type_params}} if _is_sum_boolean(agg):
            condition = _get_condition(type_params.get("expr"), name)
            yield (
                _describe_sum(f"Metric `{name}`", condition)
                + f"`agg: count` with `expr: 1`, and a `filter` on dimensions that says the same as `{condition}`."
            )


def _is_sum_boolean(agg: str) -> bool:
    return agg.lower() == "sum_boolean"


def _get_condition(expr: Optional[object], name: object) -> str:
    """Without an `expr`, it's the column with the name of the measure or metric."""
    return str(name if expr is None else expr).strip()


def _describe_sum(subject: str, condition: str) -> str:
    return (
        f"{subject} has `agg: sum_boolean`, which doesn't exist anymore. For the same numbers, use `agg: sum` with "
        f"`expr: CASE WHEN {condition} THEN 1 ELSE 0 END`. To leave out groups without a match, use "
    )
