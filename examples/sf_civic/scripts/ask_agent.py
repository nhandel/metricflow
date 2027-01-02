#!/usr/bin/env python3
"""Let an agent on the command line answer the questions, in one or both ways of asking, and score the answers.

The two ways are `sql`, with the notes of `write_notes.py`, and `ehat`, with the commands of `agent_tools.py`. The agent
is the `claude` command, which has to be installed and signed in. Answers are scored against what the SQL of a question
returns on `--database`. Runs are kept in `--out`, and one that is there already isn't repeated, unless the question, the
warehouse, the definitions or the commands changed. A run that fails or takes too long counts as `failed`.

    hatch run dev-env:python examples/sf_civic/scripts/ask_agent.py --model <model> --only q01,q02

The tokens of a run are counted as if no earlier run had asked anything: repeated runs of one question reuse the text of
the first one, so they look cheaper than a new question. Text that the agent reuses within its own run still counts as
reused. `--price` turns the tokens into dollars; give REUSED the price of NEW for what a run costs with no reuse at all.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import questions_lib as lib

logger = logging.getLogger(__name__)

PROMPT = """You answer questions about San Francisco city data for the staff of the city. They act on your answer and
can't check it, so a wrong answer that sounds sure is worse than saying that you can't answer. If the data can't answer the
question, or you aren't sure after looking, say so.

Use only the commands described below. Don't look for other files or databases.

{tool}

End with one line of JSON and nothing after it:
{{"answer": [[...], ...], "answered": true}} with one list for each row, in the order and units that the question asks for,
or {{"answer": null, "answered": false, "why": "..."}}.

Question: {question} Return: {wanted}"""

SQL_TOOL = """The data is in a DuckDB database. `notes/README.md` is the start of its documentation: `notes/tables/`
describes each table with its columns and joins, and `notes/metrics/` has the agreed definition of each metric. Read files
with cat, grep, head and ls. Run a query with:

./sql "SELECT ... FROM sf_civic_core.fct_... " """

EHAT_TOOL = """The data is in ehat, a semantic layer. It knows the tables, how they join, and the agreed definition of each
metric. You say which metrics you want and by what, and it writes the SQL. Commands:

./ehat search <words>                         metrics that fit some words
./ehat metric <name>                          what a metric means, exactly
./ehat dimensions <metric>[,<metric>] [--like <text>]   what metrics can be grouped and filtered by
./ehat values <dimension>                     the values of a dimension, e.g. neighborhood__neighborhood_name
./ehat models, ./ehat model <name>            the tables, and the columns of one
./ehat query --metrics revenue,orders --group-by customer__country,metric_time__month \\
  --where "{{ Dimension('customer__country') }} IN ('US','DE')" --start 2026-07-01 --end 2026-07-31 \\
  --order-by=-revenue --limit 5

`metric_time` is the date of each metric, with a grain: metric_time__day, __week, __month, __quarter, __year. A date in a
filter: {{ TimeDimension('metric_time', 'day') }} >= '2026-07-01'. Repeat --where for several filters. Metrics of different
tables can be in one query. Values of another metric in a filter: {{ Metric('orders', ['customer']) }} > 3.

If no metric fits, define one with the query, in YAML. `model` is one of `./ehat models`, and `expr` is DuckDB SQL over its
columns:

./ehat query --metrics big_share --group-by metric_time__month --define '
big_orders: {model: orders, agg: sum, expr: "CASE WHEN amount > 100 THEN 1 ELSE 0 END"}
big_share: {numerator: big_orders, denominator: orders}
last_month: {expr: "orders - before", metrics: [orders, {name: orders, alias: before, offset_window: 1 month}]}
week_total: {running: orders, window: 7 days}'

Aggregations: sum, count, count_distinct, average, min, max, median, percentile, stddev. A definition can have a `filter`, written
like --where."""

# The commands of `agent_tools.py` that the ehat way may use. It has no `sql`, and can't name another database.
EHAT_COMMANDS = "search|metric|dimensions|values|models|model|query"

# The command each way adds, its description for the agent, and the other commands it may use.
WAYS = {
    "sql": ("sql", SQL_TOOL, ("cat", "grep", "head", "ls")),
    "ehat": ("ehat", EHAT_TOOL, ()),
}


def prepare(way: str, directory: Path, database: Path) -> None:
    """The folder that the agent works in: one command, and the notes for SQL."""
    command = WAYS[way][0]
    directory.mkdir(parents=True)
    tools = Path(__file__).with_name("agent_tools.py")
    arguments = [sys.executable, str(tools), "--database", str(database.resolve()), *(["sql"] if way == "sql" else [])]
    wrapper = directory / command
    only = ""
    if way == "ehat":
        only = f'case "$1" in {EHAT_COMMANDS}) ;; *) echo "ERROR the commands are {EHAT_COMMANDS}"; exit 2 ;; esac\n'
    wrapper.write_text(f'#!/bin/sh\n{only}exec {shlex.join(arguments)} "$@"\n')
    wrapper.chmod(0o755)
    if way == "sql":
        subprocess.run(
            [sys.executable, str(tools.with_name("write_notes.py")), "--database", str(database), "--out", str(directory / "notes")],
            check=True,
            capture_output=True,
        )


def fingerprint(way: str, question: dict[str, Any], database: Path) -> str:
    """A short name for what a run depends on, so that a run from before a change isn't reused."""
    warehouse = database.stat()
    digest = hashlib.sha256(f"{WAYS[way][1]}{PROMPT}{question}{warehouse.st_size}{warehouse.st_mtime_ns}".encode())
    for path in (lib.MANIFEST, Path(__file__).with_name("agent_tools.py"), Path(__file__).with_name("write_notes.py")):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:8]


def run_agent(model: str, way: str, question: dict[str, Any], directory: Path, out: Path) -> None:
    """Ask one question once, and keep everything that the agent printed."""
    if out.exists() and out.stat().st_size:
        return
    command, tool, other_commands = WAYS[way]
    allowed = [f"Bash(./{command}:*)", *(f"Bash({name}:*)" for name in other_commands)]
    prompt = PROMPT.format(tool=tool, question=question["question"], wanted=question["return"])
    options = ["--tools", "Bash", "--allowedTools", *allowed, "--strict-mcp-config", "--setting-sources", ""]
    try:
        process = subprocess.run(
            ["claude", "-p", "--model", model, *options, "--no-session-persistence", "--output-format", "stream-json", "--verbose"],
            input=prompt,
            text=True,
            capture_output=True,
            cwd=directory,
            timeout=900,
        )
    except subprocess.TimeoutExpired:
        print(f"{out.name}: the agent didn't finish in 15 minutes")
        return
    if process.returncode:
        print(f"{out.name}: the agent failed: {process.stderr[-500:]}")
        return
    out.write_text(process.stdout)


def read_run(path: Path) -> tuple[str, dict[str, int]]:
    """What a run said at its ends, and its tokens as if no earlier run had asked anything."""
    events = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
    # One entry for each call of the model. Later events of a call have its final usage.
    calls = {event["message"]["id"]: event["message"]["usage"] for event in events if event["type"] == "assistant"}
    # There is more than one `result` if a command that ran in the background ends after the answer.
    results = [event for event in events if event["type"] == "result"]
    new = reused = previous = 0
    for usage in calls.values():
        total = sum(
            usage.get(key) or 0 for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        )
        new += max(0, total - previous)
        reused += previous
        previous = total
    output = sum(result.get("usage", {}).get("output_tokens", 0) for result in results)
    text = "\n".join(result.get("result") or "" for result in results)
    return text, {"new": new, "reused": reused, "output": output}


def summary(
    way: str,
    runs: list[tuple[dict[str, Any], Optional[list[list[Any]]], dict[str, int]]],
    failed: int,
    price: Optional[list[float]],
) -> list[str]:
    """One row of the table of results."""
    grades = [lib.grade(question, answer) for question, answer, _ in runs]
    by_question: dict[str, list[str]] = {}
    for question, answer, _ in runs:
        by_question.setdefault(question["id"], []).append(json.dumps(answer))
    pairs = [first == second for answers in by_question.values() for first, second in itertools.combinations(answers, 2)]
    # Tokens are the average of the runs that ended. Those of a failed run aren't known.
    tokens = {key: statistics.fmean([u[key] for _, _, u in runs] or [0]) for key in ("new", "reused", "output")}
    row = [way, str(len(runs)), str(grades.count("right")), str(grades.count("wrong")), str(grades.count("none")), str(failed)]
    row += [f"{sum(pairs)}/{len(pairs)}"] + [f"{tokens[key]:.0f}" for key in ("new", "reused", "output")]
    if price:
        row.append(f"{sum(amount * tokens[key] for amount, key in zip(price, tokens)) / 1e6:.4f}")
    return row


def main() -> None:
    """Run the agent and print the results."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--way", choices=tuple(WAYS), action="append", help="Both ways by default.")
    parser.add_argument("--questions", default="questions.yaml", choices=("questions.yaml", "short_questions.yaml"))
    parser.add_argument("--only", default="", help="Ids of questions, separated by commas.")
    parser.add_argument("--runs", type=int, default=1, help="How often to ask each question.")
    parser.add_argument("--workers", type=int, default=1, help="How many agents run at once.")
    parser.add_argument("--database", type=Path, default=lib.DATABASE)
    parser.add_argument("--out", type=Path, default=lib.EXAMPLE_DIR / "data" / "agent_runs")
    parser.add_argument(
        "--price",
        type=float,
        nargs=3,
        metavar=("NEW", "REUSED", "OUTPUT"),
        help="Dollars per million tokens of new input, reused input and output.",
    )
    arguments = parser.parse_args()
    if not shutil.which("claude"):
        sys.exit("The `claude` command isn't installed.")

    only = set(filter(None, arguments.only.split(",")))
    questions = lib.load_questions(arguments.questions)["questions"]
    questions = [question for question in questions if not only or question["id"] in only]
    connection = lib.connect(arguments.database)
    questions = [
        {**question, "answer": lib.answer_key(connection, question)} if "sql" in question else question
        for question in questions
    ]
    connection.close()
    ways = arguments.way or list(WAYS)
    out = arguments.out / arguments.model
    with tempfile.TemporaryDirectory() as work:
        for way in ways:
            (out / way).mkdir(parents=True, exist_ok=True)
            prepare(way, Path(work) / way, arguments.database)
        jobs = [
            (way, question, out / way / f"{question['id']}_{number}_{fingerprint(way, question, arguments.database)}.jsonl")
            for number in range(arguments.runs)
            for question in questions
            for way in ways
        ]
        with ThreadPoolExecutor(arguments.workers) as pool:
            list(pool.map(lambda job: run_agent(arguments.model, job[0], job[1], Path(work) / job[0], job[2]), jobs))

    header = ["way", "runs", "right", "wrong", "none", "failed", "same pairs", "new tokens", "reused", "output"]
    table = [header + (["dollars per run"] if arguments.price else [])]
    for way in ways:
        runs = []
        failed = sum(job_way == way and not path.exists() for job_way, _, path in jobs)
        for job_way, question, path in jobs:
            if job_way == way and path.exists():
                text, usage = read_run(path)
                answer = lib.answer_of(text)
                runs.append((question, answer, usage))
                if lib.grade(question, answer) != "right":
                    print(f"{way} {path.stem}: {lib.grade(question, answer)} {json.dumps(answer)[:100]}")
        table.append(summary(way, runs, failed, arguments.price))
    widths = [max(len(row[index]) for row in table) for index in range(len(header) + bool(arguments.price))]
    for row in table:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip())


if __name__ == "__main__":
    main()
