from __future__ import annotations

import difflib
import logging
from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Sequence, Type, Union

from ehat_pydantic_shim import BaseModel, ValidationError
from ehat_semantic_interfaces.parsing.yaml_loader import PARSING_CONTEXT_KEY, ParsingContext

logger = logging.getLogger(__name__)

# The type that Pydantic gives to an error for a field that the class doesn't have.
_UNKNOWN_FIELD_ERROR_TYPE = "value_error.extra"


@dataclass(frozen=True)
class ParseProblem:
    """A part of a manifest that can't be parsed.

    Attributes:
        message: What is wrong and where, e.g. "metric `running`, input `orders`: unknown field `fliter`. [...]"
        file_name: The file that has the definition, if it's known.
        line_number: The line with the field, or with the start of the definition, if it's known.
    """

    message: str
    file_name: Optional[str]
    line_number: Optional[int]

    def __str__(self) -> str:
        """Includes the file and the line, e.g. "metrics.yml:12: metric `running`: [...]"."""
        if self.file_name is None:
            return self.message
        return f"{self.file_name}:{self.line_number}: {self.message}"


def describe_unknown_field(name: str, known_names: Iterable[str]) -> str:
    """Say which field was meant, or which ones there are if none is similar."""
    return f"unknown field `{name}`. {suggest_name(name, known_names)}"


def suggest_name(name: str, known_names: Iterable[str]) -> str:
    """Return the most similar name as a question, or all names if none is similar."""
    sorted_names = sorted(known_names)
    similar_names = difflib.get_close_matches(name, sorted_names, n=1)
    if similar_names:
        return f"Did you mean `{similar_names[0]}`?"
    return f"Use one of: {', '.join(f'`{known_name}`' for known_name in sorted_names)}."


def find_parse_problems(
    error: ValidationError, document: object, path_in_document: Sequence[Union[int, str]] = ()
) -> Sequence[ParseProblem]:
    """Describe each problem that Pydantic found in a part of the document, which is a manifest or a file."""
    problems: List[ParseProblem] = []
    for details in error.errors():
        path = tuple(part for part in details["loc"] if part != "__root__")
        message = details["msg"]
        is_unknown_field = details["type"] == _UNKNOWN_FIELD_ERROR_TYPE
        if is_unknown_field:
            message = describe_unknown_field(str(path[-1]), _get_field_names(error.model, path[:-1]))
        problems.append(describe_problem((*path_in_document, *path), message, document, is_unknown_field))
    return tuple(problems)


def describe_problem(
    path: Sequence[Union[int, str]], message: str, document: object, is_unknown_field: bool
) -> ParseProblem:
    """Add the names of the definitions on the path to the message, and find the line.

    e.g. the path ("metrics", 0, "type_params", "window") gives "metric `revenue`, `type_params.window`: [...]". The message
    for an unknown field has its name already.
    """
    file_name: Optional[str] = None
    line_number: Optional[int] = None
    descriptions: List[str] = []
    # The fields after the last definition with a name.
    fields: List[str] = []
    value: Any = document  # type: ignore[misc]
    for index in range(len(path) + 1):
        match value:
            case {"name": str(name)} if index > 0:
                field_name = next((part for part in reversed(path[:index]) if not isinstance(part, int)), "")
                descriptions.append(f"{_describe_type(str(field_name), is_nested=len(descriptions) > 0)} `{name}`")
                fields = []
        match value:
            case dict():
                context = value.get(PARSING_CONTEXT_KEY)
                if isinstance(context, ParsingContext):
                    file_name = context.filename
                    line_number = context.get_line_number(str(path[index])) if index < len(path) else context.start_line
        match value:
            # In JSON, only a manifest that was written from YAML has this.
            case {"metadata": {"file_slice": {"filename": str(file_name), "start_line_number": int(line_number)}}}:
                pass
        if index == len(path):
            break
        part = path[index]
        if index < len(path) - 1 or not is_unknown_field:
            fields.append(str(part))
        try:
            value = value[part]
        except (KeyError, IndexError, TypeError):
            # e.g. a field that's required and missing.
            value = None
    if fields:
        descriptions.append(f"`{'.'.join(fields)}`")
    return ParseProblem(
        message=f"{', '.join(descriptions)}: {message}" if descriptions else message,
        file_name=file_name,
        line_number=line_number,
    )


def _describe_type(field_name: str, is_nested: bool) -> str:
    """Return what the items of a field are, e.g. "saved query" for `saved_queries`, and "input" for the metric of a metric."""
    singular = f"{field_name[:-3]}y" if field_name.endswith("ies") else field_name.removesuffix("s")
    if is_nested and singular == "metric":
        return "input"
    return singular.replace("_", " ")


def _get_field_names(model: Type[BaseModel], path: Sequence[Union[int, str]]) -> Sequence[str]:
    """Return the fields of the class at the path, as they're written in a manifest."""
    for part in path:
        if not isinstance(part, int):
            model = next(field.type_ for field in model.__fields__.values() if part in (field.alias, field.name))
    return tuple(field.alias for field in model.__fields__.values())
