from __future__ import annotations

from ehat_semantic_interfaces.enum_extension import ExtendedEnum


class SemanticManifestNodeType(ExtendedEnum):
    """Currently supported node types."""

    DIMENSION = "dimension"
    METRIC = "metric"
    SAVED_QUERY = "saved_query"
    SEMANTIC_MODEL = "semantic_model"
    TIME_SPINE = "time_spine"
