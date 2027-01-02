#!/usr/bin/env python3
"""Check the questions in `questions/questions.yaml` against a built warehouse. No agent is needed.

Runs the SQL of each question and, if metrics can answer it, its ehat query. Both must return the same rows. It also says
which answers differ from the recorded ones: agencies revise their data, so that happens with a new download.

    hatch run dev-env:python examples/sf_civic/scripts/check_questions.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import questions_lib as lib

logger = logging.getLogger(__name__)


def main() -> None:
    """Check the questions and exit with an error if an ehat query and its SQL disagree."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--database", type=Path, default=lib.DATABASE)
    parser.add_argument("only", nargs="*", help="Ids of the questions to check, e.g. q01. All of them by default.")
    arguments = parser.parse_args()

    file = lib.load_questions("questions.yaml")
    questions = [item for item in file["questions"] if not arguments.only or item["id"] in arguments.only]
    connection = lib.connect(arguments.database)
    compiler = lib.compiler()
    changed, failed, with_metrics = [], [], 0
    for question in questions:
        try:
            _, rows = lib.fetch(connection, question["sql"])
            if lib.same_rows(question["answer"], rows, question["ordered"]):
                # The recorded answer shows how it's rounded, e.g. 682 and not 682.0.
                rows = question["answer"]
            else:
                changed.append(question["id"])
                print(f"{question['id']}: the SQL returns {rows}, and {question['answer']} is recorded")
            query = question.get("ehat")
            if query is None:
                continue
            with_metrics += 1
            names, result = lib.fetch(connection, lib.ehat_sql(query, compiler))
            answer = lib.answer_columns(query, names, result)
            if not lib.same_rows(rows, answer, question["ordered"]):
                failed.append(question["id"])
                print(f"{question['id']}: ehat returns {answer}, and the SQL returns {rows}")
        # Report every question that fails, and not only the first.
        except Exception as error:
            failed.append(question["id"])
            print(f"{question['id']}: {type(error).__name__}: {error}")

    print(
        f"{len(questions)} questions, {with_metrics} with an ehat query. "
        f"ehat and SQL disagree or fail: {len(failed)}. Answers that differ from the recorded ones: {len(changed)}."
    )
    if changed:
        print(f"The recorded answers are from the data downloaded on {file['downloaded']}.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
