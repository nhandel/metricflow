from __future__ import annotations

from typing import List, Optional

from typing_extensions import override

from ehat_semantic_interfaces.implementations.base import (
    HashableBaseModel,
    ModelWithMetadataParsing,
)
from ehat_semantic_interfaces.implementations.element_config import (
    PydanticSemanticLayerElementConfig,
)
from ehat_semantic_interfaces.implementations.metadata import PydanticMetadata
from ehat_semantic_interfaces.protocols import ProtocolHint, TopLevelDimension
from ehat_semantic_interfaces.type_enums import DimensionType


class PydanticTopLevelDimension(HashableBaseModel, ModelWithMetadataParsing, ProtocolHint[TopLevelDimension]):
    """A dimension of an entity that is calculated from other dimensions and metrics. See `TopLevelDimension`."""

    @override
    def _implements_protocol(self) -> TopLevelDimension:
        return self

    name: str
    entity: str
    type: DimensionType
    dimensions: List[str] = []
    metrics: List[str] = []
    expr: str
    description: Optional[str] = None
    label: Optional[str] = None
    config: Optional[PydanticSemanticLayerElementConfig] = None
    metadata: Optional[PydanticMetadata] = None
