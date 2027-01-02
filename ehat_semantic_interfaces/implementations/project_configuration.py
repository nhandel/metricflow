from __future__ import annotations

from importlib.metadata import version
from typing import List, Optional

from typing_extensions import override

from ehat_pydantic_shim import Field, validator
from ehat_semantic_interfaces.implementations.base import (
    HashableBaseModel,
    ModelWithMetadataParsing,
)
from ehat_semantic_interfaces.implementations.metadata import PydanticMetadata
from ehat_semantic_interfaces.implementations.semantic_version import (
    UNKNOWN_VERSION_SENTINEL,
    PydanticSemanticVersion,
)
from ehat_semantic_interfaces.implementations.time_spine import PydanticTimeSpine
from ehat_semantic_interfaces.implementations.time_spine_table_configuration import (
    PydanticTimeSpineTableConfiguration,
)
from ehat_semantic_interfaces.protocols import ProtocolHint
from ehat_semantic_interfaces.protocols.project_configuration import ProjectConfiguration


class PydanticProjectConfiguration(HashableBaseModel, ModelWithMetadataParsing, ProtocolHint[ProjectConfiguration]):
    """Pydantic implementation of ProjectConfiguration."""

    @override
    def _implements_protocol(self) -> ProjectConfiguration:
        return self

    time_spine_table_configurations: List[PydanticTimeSpineTableConfiguration] = Field(default_factory=list)
    metadata: Optional[PydanticMetadata] = None
    dsi_package_version: PydanticSemanticVersion = UNKNOWN_VERSION_SENTINEL
    time_spines: List[PydanticTimeSpine] = Field(default_factory=list)

    @validator("dsi_package_version", always=True)
    @classmethod
    def __create_default_dsi_package_version(cls, value: Optional[PydanticSemanticVersion]) -> PydanticSemanticVersion:
        """Keep the version that the manifest names, or else use the version of ehat."""
        if value is not None and value != UNKNOWN_VERSION_SENTINEL:
            return value
        return PydanticSemanticVersion.create_from_string(version("ehat"))
