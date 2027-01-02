"""What the scripts for the questions in `questions/` share: the questions, the warehouse, ehat queries and answers.

Run those scripts from the root of the repository, e.g. `hatch run dev-env:python examples/sf_civic/scripts/check_questions.py`.
"""

from __future__ import annotations

import datetime
import json
import logging
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import duckdb
import yaml

from ehat import EhatCompiler
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.transformations.semantic_manifest_transformer import PydanticSemanticManifestTransformer

logger = logging.getLogger(__name__)

EXAMPLE_DIR = Path(__file__).resolve().parent.parent
QUESTIONS_DIR = EXAMPLE_DIR / "questions"
MODELS_DIR = EXAMPLE_DIR / "dbt_project" / "models"
MANIFEST = EXAMPLE_DIR.parent.parent / "tests_ehat" / "sf_civic" / "semantic_manifest.json"
DATABASE = EXAMPLE_DIR / "data" / "sf_civic.duckdb"

Rows = Sequence[Sequence[Any]]


def load_questions(name: str) -> dict[str, Any]:
    """Read a file in `questions/`, e.g. `questions.yaml`."""
    return yaml.safe_load((QUESTIONS_DIR / name).read_text())


def load_manifest() -> dict[str, Any]:
    """The compact manifest that the tests use."""
    return json.loads(MANIFEST.read_text())


def transformed_manifest() -> PydanticSemanticManifest:
    """The manifest as ehat reads it: each simple metric has its own aggregation."""
    return PydanticSemanticManifestTransformer.transform(PydanticSemanticManifest.parse_raw(MANIFEST.read_text()))


def column_docs() -> dict[str, tuple[str, dict[str, str]]]:
    """For each dbt model, its description and the descriptions of its columns, with `doc()` blocks filled in."""
    blocks = {
        name: " ".join(text.split())
        for path in MODELS_DIR.rglob("*.md")
        for name, text in re.findall(r"{% docs (\w+) %}(.*?){% enddocs %}", path.read_text(), re.S)
    }

    def text(description: Optional[str]) -> str:
        # e.g. `{{ doc("geo_id") }} Foreign key.`
        filled = re.sub(r"{{\s*doc\(['\"](\w+)['\"]\)\s*}}", lambda m: blocks.get(m[1], ""), description or "")
        return " ".join(filled.split())

    docs: dict[str, tuple[str, dict[str, str]]] = {}
    for path in sorted(MODELS_DIR.rglob("*.yml")):
        for model in (yaml.safe_load(path.read_text()) or {}).get("models") or []:
            columns = {column["name"]: text(column.get("description")) for column in model.get("columns") or []}
            docs.setdefault(model["name"], (text(model.get("description")), columns))
    return docs


def connect(database: Path) -> duckdb.DuckDBPyConnection:
    """Open the warehouse read-only, without access to other files or the network."""
    return duckdb.connect(str(database), read_only=True, config={"enable_external_access": False})


def fetch(connection: duckdb.DuckDBPyConnection, sql: str) -> tuple[list[str], list[tuple[Any, ...]]]:
    """Run a query and return the column names and the rows."""
    cursor = connection.execute(sql)
    return [column[0] for column in cursor.description], cursor.fetchall()


def _where_filters(filter_sql: Optional[str]) -> Optional[dict[str, Any]]:
    return {"where_filters": [{"where_sql_template": filter_sql}]} if filter_sql else None


def _window(text: str) -> dict[str, Any]:
    # e.g. "3 months"
    count, granularity = text.split()
    return {"count": int(count), "granularity": granularity.rstrip("s")}


def _metric_input(item: Any) -> dict[str, Any]:
    item = {"name": item} if type(item) is str else item
    offset = item.get("offset_window")
    fields = dict(
        name=item["name"],
        alias=item.get("alias"),
        filter=_where_filters(item.get("filter")),
        offset_window=_window(offset) if offset else None,
    )
    return {key: value for key, value in fields.items() if value is not None}


def defined_metrics(definitions: Mapping[str, Any], manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Metrics that come with one query, in the short form that `ehat_cli.py query --define` takes.

    e.g. `{"big_share": {"numerator": "big_orders", "denominator": "orders"}}`
    """
    existing = {metric["name"] for metric in manifest["metrics"]}
    models = {model["name"]: model for model in manifest["semantic_models"]}
    metrics = []
    for name, definition in definitions.items():
        if name in existing:
            raise ValueError(f"{name} is already a metric. Use another name.")
        if "agg" in definition:
            model = models.get(definition.get("model"))
            if model is None:
                raise ValueError(f"{name}: `model` has to be one of the models.")
            date = definition.get("date") or (model.get("defaults") or {}).get("agg_time_dimension")
            percentile = {"percentile": definition["percentile"]} if "percentile" in definition else None
            metric_type = "simple"
            type_params: dict[str, Any] = dict(
                expr=str(definition.get("expr", "1")),
                metric_aggregation_params=dict(
                    semantic_model=model["name"],
                    agg=definition["agg"],
                    agg_time_dimension=date,
                    agg_params=percentile,
                ),
            )
        elif "numerator" in definition:
            metric_type = "ratio"
            type_params = {side: _metric_input(definition[side]) for side in ("numerator", "denominator")}
        elif "metrics" in definition:
            metric_type = "derived"
            type_params = dict(expr=definition["expr"], metrics=[_metric_input(x) for x in definition["metrics"]])
        elif "running" in definition:
            metric_type = "cumulative"
            window = definition.get("window")
            cumulative = dict(
                metric={"name": definition["running"]},
                window=_window(window) if window else None,
                grain_to_date=definition.get("grain_to_date"),
                period_agg=definition.get("period_agg", "last"),
            )
            type_params = dict(cumulative_type_params={k: v for k, v in cumulative.items() if v is not None})
        else:
            raise ValueError(f"{name}: needs agg, numerator, metrics or running.")
        fields = dict(
            name=name, type=metric_type, type_params=type_params, filter=_where_filters(definition.get("filter"))
        )
        metrics.append({key: value for key, value in fields.items() if value is not None})
    return metrics


def compiler(definitions: Optional[Mapping[str, Any]] = None) -> EhatCompiler:
    """A compiler for the manifest, with the metrics that a query defines."""
    manifest = load_manifest()
    manifest["metrics"] += defined_metrics(definitions or {}, manifest)
    result = EhatCompiler.from_manifest_json(json.dumps(manifest), "duckdb")
    errors = [f"{issue.message} {issue.detail or ''}" for issue in result.validate().issues if issue.level == "ERROR"]
    if errors:
        raise ValueError(" ".join(errors))
    return result


def ehat_sql(query: Mapping[str, Any], shared_compiler: Optional[EhatCompiler] = None) -> str:
    """The SQL for the `ehat` part of a question. The order and limit are put around it."""
    used = shared_compiler if shared_compiler and not query.get("define") else compiler(query.get("define"))
    start, end = query.get("time_range") or (None, None)
    sql = used.compile(
        metrics=query.get("metrics", ()),
        group_by=query.get("group_by", ()),
        where=query.get("where", ()),
        time_constraint_start=datetime.datetime.fromisoformat(str(start)) if start else None,
        time_constraint_end=datetime.datetime.fromisoformat(str(end)) if end else None,
    ).sql
    # e.g. "-revenue" for the highest first
    order = [(item.lstrip("-"), item.startswith("-")) for item in query.get("order_by", ())]
    limit = query.get("limit")
    if order or limit:
        sql = f"SELECT * FROM (\n{sql}\n) AS result"
        if order:
            sql += " ORDER BY " + ", ".join(f'"{name}"' + (" DESC NULLS LAST" if desc else "") for name, desc in order)
        if limit:
            sql += f" LIMIT {int(limit)}"
    return sql


def answer_columns(query: Mapping[str, Any], names: Sequence[str], rows: Rows) -> list[list[Any]]:
    """The columns of an ehat result that are the answer.

    `name:last_day` turns the first day of a month into its last day.
    """
    picked = []
    for column in query.get("columns") or names:
        name, _, change = column.partition(":")
        index = names.index(name)
        values = [row[index] for row in rows]
        if change == "last_day":
            values = [
                (value.replace(day=28) + datetime.timedelta(days=4)).replace(day=1) - datetime.timedelta(days=1)
                for value in values
            ]
        picked.append(values)
    return [list(row) for row in zip(*picked)]


def _number(value: Any) -> Optional[float]:
    if value is None or type(value) is bool:
        return None
    try:
        return float(str(value).strip().replace(",", "").replace("$", "").rstrip("%"))
    except ValueError:
        return None


def _text(value: Any) -> str:
    # A date or a timestamp at midnight, and a department with or without its code, e.g. `MYR Mayor` or `Mayor`.
    text = re.sub(r"[ T]00:00:00$", "", str(value))
    text = re.sub(r"^[A-Z]{3} (?=[A-Z])", "", text)
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def same_value(expected: Any, actual: Any) -> bool:
    """Numbers can differ by the rounding that the expected one shows, e.g. 49.5 and 49.53."""
    expected_number, actual_number = _number(expected), _number(actual)
    if expected_number is None or actual_number is None:
        return _text(expected) == _text(actual)
    _, _, decimals = str(expected).partition(".")
    step = 10.0 ** -len(decimals)
    # Sums of floating-point numbers can differ in their last digits.
    tolerance = max(step * 0.51, abs(expected_number) * 1e-9)
    return abs(expected_number - actual_number) <= tolerance + 1e-9


def answer_key(connection: duckdb.DuckDBPyConnection, question: Mapping[str, Any]) -> Rows:
    """The answer on this warehouse: what the SQL returns.

    If that matches the recorded answer, the recorded one is the key, which shows how it's rounded, e.g. 682 and not 682.0.
    """
    _, rows = fetch(connection, question["sql"])
    return question["answer"] if same_rows(question["answer"], rows, question["ordered"]) else rows


def same_rows(expected: Rows, actual: Rows, ordered: bool) -> bool:
    """Whether the rows are the same, in the same order if that's asked for."""
    if len(expected) != len(actual):
        return False

    def same_row(first: Sequence[Any], second: Sequence[Any]) -> bool:
        return len(first) == len(second) and all(map(same_value, first, second))

    if ordered:
        return all(map(same_row, expected, actual))
    left = list(actual)
    for row in expected:
        match = next((other for other in left if same_row(row, other)), None)
        if match is None:
            return False
        left.remove(match)
    return True


def answer_of(text: str) -> Optional[list[list[Any]]]:
    """The rows in the agent's last line of JSON, or nothing if it didn't answer."""
    parsed: dict[str, Any] = {}
    # The last object with an `answer`, whatever the order of its keys.
    end = 0
    for start in (match.start() for match in re.finditer(r"\{", text)):
        if start < end:
            continue
        try:
            value, end = json.JSONDecoder().raw_decode(text, start)
        except ValueError:
            continue
        if "answer" in value:
            parsed = value
    answer = parsed.get("answer")
    if not parsed.get("answered") or answer is None:
        return None
    # A single value or a single row can come without the outer lists.
    rows = answer if type(answer) is list else [[answer]]
    return [row if type(row) is list else [row] for row in rows]


def as_one_row(answer: list[list[Any]], key: list[list[Any]]) -> list[list[Any]]:
    """A flat list is one row if the key is one row of that many columns, e.g. `["Mission", 200]`."""
    flat = all(len(row) == 1 for row in answer)
    if flat and len(key) == 1 and len(key[0]) == len(answer) > 1:
        return [[row[0] for row in answer]]
    return answer


def grade(question: dict[str, Any], answer: Optional[list[list[Any]]]) -> str:
    """`right`, `wrong` or `none`, or `?` if the question has no key."""
    if answer is None:
        return "none"
    if "answer" not in question:
        return "?"
    rows = as_one_row(answer, question["answer"])
    return "right" if same_rows(question["answer"], rows, question["ordered"]) else "wrong"
