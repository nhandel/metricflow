"""The ehat queries of the questions in `examples/sf_civic/questions/` still compile.

Their answers are about the real data, which CI doesn't have. `examples/sf_civic/scripts/check_questions.py` runs them on
a built warehouse and compares them with the SQL of each question.
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from types import ModuleType
from typing import Mapping

import duckdb
import pytest
import yaml

from ehat import EhatCompiler

logger = logging.getLogger(__name__)

EXAMPLE_DIR = Path(__file__).parents[2] / "examples" / "sf_civic"
QUESTIONS = yaml.safe_load((EXAMPLE_DIR / "questions" / "questions.yaml").read_text())["questions"]


def _load_script(name: str) -> ModuleType:
    # The scripts of the example aren't a package.
    spec = importlib.util.spec_from_file_location(name, EXAMPLE_DIR / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def library() -> ModuleType:  # noqa: D103
    return _load_script("questions_lib")


@pytest.fixture(scope="module")
def compiler(library: ModuleType) -> EhatCompiler:  # noqa: D103
    return library.compiler()


@pytest.mark.parametrize("question", [q for q in QUESTIONS if "ehat" in q], ids=lambda question: question["id"])
def test_ehat_query_compiles(library: ModuleType, compiler: EhatCompiler, question: Mapping[str, object]) -> None:
    """A metric or dimension of the query can't be renamed or removed without the question."""
    assert library.ehat_sql(question["ehat"], compiler)


def test_questions_have_keys() -> None:
    """All questions have the fields that the scripts read, and their own id."""
    ids = [question["id"] for question in QUESTIONS]
    assert len(set(ids)) == len(ids)
    for question in QUESTIONS:
        assert {"question", "return", "sql", "answer", "ordered", "trap"} <= set(question), question["id"]


@pytest.mark.parametrize(
    ("key", "reply", "grade"),
    (
        ([["Mission", 200]], '{"answer": [["Mission", 200]], "answered": true}', "right"),
        # One row can come without the outer list, and the keys in either order.
        ([["Mission", 200]], 'So: {"answered": true, "answer": ["Mission", 200]}', "right"),
        ([[370.48]], '{"answer": 370.48, "answered": true}', "right"),
        # A number has to round to the key.
        ([[370.48]], '{"answer": 370.49, "answered": true}', "wrong"),
        ([[49.5]], '{"answer": 49.53, "answered": true}', "right"),
        ([[49.5]], '{"answer": 49.6, "answered": true}', "wrong"),
        ([[636]], '{"answer": null, "answered": false, "why": "no data"}', "none"),
    ),
)
def test_grade(library: ModuleType, key: list[list[object]], reply: str, grade: str) -> None:
    """An agent's last line is scored against the key."""
    question = {"answer": key, "ordered": False}
    assert library.grade(question, library.answer_of(reply)) == grade


def test_notes_define_every_metric(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The notes for SQL can write every metric of the manifest, with no template text left in it."""
    # `write_notes` imports `questions_lib` from its own folder.
    monkeypatch.syspath_prepend(str(EXAMPLE_DIR / "scripts"))
    database = tmp_path / "empty.duckdb"
    duckdb.connect(str(database)).close()
    writer = _load_script("write_notes").NotesWriter(database)
    for metric in writer.metrics.values():
        assert "{{" not in writer.definition(metric), metric.name
