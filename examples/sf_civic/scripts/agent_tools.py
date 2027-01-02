#!/usr/bin/env python3
"""The commands that an agent asks with: `sql` runs SQL on the warehouse, and the others ask ehat.

`ask_agent.py` puts them into the folder that the agent works in, as `./sql` and `./ehat`. By hand:

    hatch run dev-env:python examples/sf_civic/scripts/agent_tools.py search permits filed
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
from pathlib import Path
from typing import Any, Sequence

import yaml

import questions_lib as lib

logger = logging.getLogger(__name__)

MAX_ROWS = 100


def show(names: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    """Print rows with aligned columns, at most `MAX_ROWS` of them."""

    def text(value: Any) -> str:
        if value is None:
            return "NULL"
        if type(value) is float:
            return f"{value:.6g}" if abs(value) < 1e6 else f"{value:.2f}"
        return str(value)

    table = [list(names), *([text(value) for value in row] for row in rows[:MAX_ROWS])]
    widths = [max(len(row[index]) for row in table) for index in range(len(names))]
    for row in table:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip())
    print(f"({len(table) - 1} rows" + (", and more that are not shown)" if len(rows) > MAX_ROWS else ")"))


def search(words: str, documents: dict[str, str], limit: int = 15) -> list[str]:
    """The names whose text has the words, with rare words counting more. Plurals match, e.g. `rides` and `ride`."""

    def stems(text: str) -> list[str]:
        return [word.rstrip("s") for word in re.findall(r"[a-z0-9]+", text.lower())]

    stemmed = {name: stems(text) for name, text in documents.items()}
    scores: dict[str, float] = {}
    for word in set(stems(words)):
        matches = [name for name, text in stemmed.items() if word in text]
        weight = math.log(1 + len(stemmed) / (1 + len(matches)))
        for name in matches:
            count = stemmed[name].count(word)
            scores[name] = scores.get(name, 0) + weight * count / (count + 0.5 + len(stemmed[name]) / 60)
    return sorted(scores, key=lambda name: -scores[name])[:limit]


def metric_documents(manifest: dict[str, Any]) -> dict[str, str]:
    """The text that `search` looks at for each metric."""
    return {
        metric["name"]: " ".join(
            (metric["name"].replace("_", " "), metric.get("label") or "", metric.get("description") or "")
        )
        for metric in manifest["metrics"]
    }


def main() -> None:
    """Run one command."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--database", type=Path, default=lib.DATABASE)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sql").add_argument("query", nargs="?", help="Read from standard input if it's left out.")
    commands.add_parser("search").add_argument("words", nargs="+")
    commands.add_parser("metric").add_argument("name")
    dimensions = commands.add_parser("dimensions")
    dimensions.add_argument("metrics")
    dimensions.add_argument("--like", default="")
    commands.add_parser("values").add_argument("dimension")
    commands.add_parser("models")
    commands.add_parser("model").add_argument("name")
    query = commands.add_parser("query")
    for name in ("metrics", "group-by", "start", "end", "order-by", "define"):
        query.add_argument(f"--{name}", default="")
    query.add_argument("--where", action="append", default=[])
    query.add_argument("--limit", type=int, default=0)
    query.add_argument("--sql", action="store_true", help="Also print the SQL.")
    arguments = parser.parse_args()

    def names_of(text: str) -> list[str]:
        return [item.strip() for item in text.split(",") if item.strip()]

    command = arguments.command
    if command == "sql":
        show(*lib.fetch(lib.connect(arguments.database), arguments.query or sys.stdin.read()))
        return
    manifest = lib.load_manifest()
    models = {model["name"]: model for model in manifest["semantic_models"]}
    if command == "search":
        documents = metric_documents(manifest)
        descriptions = {metric["name"]: metric.get("description") or "" for metric in manifest["metrics"]}
        for name in search(" ".join(arguments.words), documents):
            print(f"- {name}: {descriptions[name]}")
    elif command == "metric":
        metrics = {metric.name: metric for metric in lib.transformed_manifest().metrics}
        if arguments.name not in metrics:
            similar = search(arguments.name.replace("_", " "), metric_documents(manifest), 5)
            sys.exit(f"ERROR no metric with this name. Similar: {', '.join(similar)}")
        definition = json.loads(
            metrics[arguments.name].json(exclude_none=True, exclude={"config", "default_paths", "metadata"})
        )
        definition["type_params"].pop("input_measures", None)
        model_name = definition["type_params"].get("metric_aggregation_params", {}).get("semantic_model")
        if model_name:
            definition["model_description"] = models[model_name].get("description")
        print(yaml.safe_dump(definition, sort_keys=False, width=120))
    elif command == "dimensions":
        compiler = lib.compiler()
        queryable = compiler.queryable_names()
        candidates = [*queryable.dimension_names, *queryable.entity_names]
        candidates += [item.name for item in queryable.time_dimension_grains]
        candidates = sorted(name for name in candidates if arguments.like.lower() in name.lower())
        reachable = compiler.inspect_graph(names_of(arguments.metrics), candidates).reachable
        descriptions = {d["name"]: d.get("description") or "" for m in models.values() for d in m["dimensions"]}
        for item in reachable:
            description = descriptions.get(item.dim_name.split("__")[-1], "")
            print(f"- {item.dim_name}" + (f": {description}" if description else ""))
        print(f"({len(reachable)} names. Dates can have a grain, as in metric_time__month.)")
    elif command == "values":
        sql = lib.compiler().compile(group_by=[arguments.dimension]).sql
        show(*lib.fetch(lib.connect(arguments.database), sql))
    elif command == "models":
        for model in models.values():
            print(f"- {model['name']}: {model.get('description') or ''}")
    elif command == "model":
        model = models.get(arguments.name)
        if model is None:
            sys.exit("ERROR no model with this name. See `models`.")
        table = model["node_relation"]["alias"]
        documentation = lib.column_docs().get(table, ("", {}))[1]
        print(f"{model['name']}: {model.get('description') or ''}")
        print(f"date: {(model.get('defaults') or {}).get('agg_time_dimension')}")
        print("entities: " + ", ".join(f"{entity['name']} ({entity['type']})" for entity in model["entities"]))
        print("dimensions: " + ", ".join(dimension["name"] for dimension in model["dimensions"]))
        print("columns for expr:")
        _, columns = lib.fetch(
            lib.connect(arguments.database),
            "SELECT column_name, data_type FROM information_schema.columns "
            f"WHERE table_name = '{table}' ORDER BY ordinal_position",
        )
        for column, data_type in columns:
            print(f"- {column} {data_type}" + (f": {documentation[column]}" if documentation.get(column) else ""))
    else:
        request = dict(
            metrics=names_of(arguments.metrics),
            group_by=names_of(arguments.group_by),
            where=arguments.where,
            time_range=(arguments.start or None, arguments.end or None),
            order_by=names_of(arguments.order_by),
            limit=arguments.limit,
            define=yaml.safe_load(arguments.define) if arguments.define else None,
        )
        sql = lib.ehat_sql(request)
        if arguments.sql:
            print(sql)
        show(*lib.fetch(lib.connect(arguments.database), sql))


if __name__ == "__main__":
    try:
        main()
    # The agent reads the message and tries again.
    except Exception as error:
        competing = getattr(error, "competing_paths", None)
        print(f"ERROR {type(error).__name__}: {str(error)[:1500]}")
        if competing:
            print(f"Use one of: {', '.join(map(str, competing))}")
        sys.exit(1)
