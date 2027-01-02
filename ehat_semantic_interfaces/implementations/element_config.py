from __future__ import annotations

from typing import Any, Dict

from typing_extensions import override

from ehat_pydantic_shim import Field, validator
from ehat_semantic_interfaces.implementations.base import HashableBaseModel
from ehat_semantic_interfaces.parsing.yaml_loader import without_parsing_context
from ehat_semantic_interfaces.protocols.meta import SemanticLayerElementConfig
from ehat_semantic_interfaces.protocols.protocol_hint import ProtocolHint


class PydanticSemanticLayerElementConfig(HashableBaseModel, ProtocolHint[SemanticLayerElementConfig]):
    """PydanticDimension config."""

    @override
    def _implements_protocol(self) -> SemanticLayerElementConfig:  # noqa: D102
        return self

    # The only place for keys that ehat doesn't know.
    meta: Dict[str, Any] = Field(default_factory=dict)  # type: ignore[misc]

    @validator("meta", pre=True)
    @classmethod
    def _remove_parsing_context(cls, value: Any) -> Any:  # type: ignore[misc]
        return without_parsing_context(value)
