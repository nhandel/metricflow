from __future__ import annotations

from ehat_semantic_interfaces.enum_extension import ExtendedEnum


class DimensionType(ExtendedEnum):
    """Determines types of values expected of dimensions."""

    CATEGORICAL = "categorical"
    TIME = "time"
