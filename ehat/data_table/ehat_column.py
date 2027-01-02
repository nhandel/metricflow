from __future__ import annotations

from dataclasses import dataclass
from typing import Type

from ehat.data_table.column_types import CellValue


@dataclass(frozen=True)
class ColumnDescription:
    """Describes a single column in a data table."""

    column_name: str
    column_type: Type[CellValue]

    def with_lower_case_column_name(self) -> ColumnDescription:  # noqa: D102
        return ColumnDescription(
            column_name=self.column_name.lower(),
            column_type=self.column_type,
        )
