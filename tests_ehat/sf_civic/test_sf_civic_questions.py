"""The ehat queries of the questions in `examples/sf_civic/questions/` still compile.

Their answers are about the real data, which CI doesn't have. `examples/sf_civic/scripts/check_questions.py` runs them on
a built warehouse and compares them with the SQL of each question.
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping

import pytest
import yaml

from ehat import EhatCompiler

logger = logging.getLogger(__name__)

EXAMPLE_DIR = Path(__file__).parents[2] / "examples" / "sf_civic"
QUESTIONS = yaml.safe_load((EXAMPLE_DIR / "questions" / "questions.yaml").read_text())["questions"]


def _load_library() -> ModuleType:
    # The scripts of the example aren't a package.
    spec = importlib.util.spec_from_file_location("questions_lib", EXAMPLE_DIR / "scripts" / "questions_lib.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def library() -> ModuleType:  # noqa: D103
    return _load_library()


@pytest.fixture(scope="module")
def compiler(library: ModuleType) -> EhatCompiler:  # noqa: D103
    return library.compiler()


@pytest.mark.parametrize("question", [q for q in QUESTIONS if "ehat" in q], ids=lambda question: question["id"])
def test_ehat_query_compiles(library: ModuleType, compiler: EhatCompiler, question: Mapping[str, Any]) -> None:
    """A metric or dimension of the query can't be renamed or removed without the question."""
    assert library.ehat_sql(question["ehat"], compiler)


def test_questions_have_keys() -> None:
    """All questions have the fields that the scripts read, and their own id."""
    ids = [question["id"] for question in QUESTIONS]
    assert len(set(ids)) == len(ids)
    for question in QUESTIONS:
        assert {"question", "return", "sql", "answer", "ordered", "trap"} <= set(question), question["id"]
