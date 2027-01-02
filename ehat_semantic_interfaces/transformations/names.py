from __future__ import annotations

import logging

from typing_extensions import override

from ehat_semantic_interfaces.implementations.semantic_manifest import (
    PydanticSemanticManifest,
)
from ehat_semantic_interfaces.implementations.semantic_model import PydanticSemanticModel
from ehat_semantic_interfaces.protocols import ProtocolHint
from ehat_semantic_interfaces.transformations.transform_rule import (
    SemanticManifestTransformRule,
)

logger = logging.getLogger(__name__)


class LowerCaseNamesRule(ProtocolHint[SemanticManifestTransformRule[PydanticSemanticManifest]]):
    """Lowercases the names of both top level objects and semantic model elements in a model."""

    @override
    def _implements_protocol(self) -> SemanticManifestTransformRule[PydanticSemanticManifest]:  # noqa: D102
        return self

    @staticmethod
    def transform_model(semantic_manifest: PydanticSemanticManifest) -> PydanticSemanticManifest:  # noqa: D102
        LowerCaseNamesRule._lowercase_top_level_objects(semantic_manifest)
        for semantic_model in semantic_manifest.semantic_models:
            LowerCaseNamesRule._lowercase_semantic_model_elements(semantic_model)

        return semantic_manifest

    @staticmethod
    def _lowercase_semantic_model_elements(semantic_model: PydanticSemanticModel) -> None:
        """Lowercases the names of semantic model elements."""
        if semantic_model.measures:
            for measure in semantic_model.measures:
                measure.name = measure.name.lower()
        if semantic_model.entities:
            for entity in semantic_model.entities:
                entity.name = entity.name.lower()
                if entity.role is not None:
                    entity.role = entity.role.lower()
                if entity.related_name is not None:
                    entity.related_name = entity.related_name.lower()
                entity.default_path_to = [name.lower() for name in entity.default_path_to]
        semantic_model.no_default_path_to = [name.lower() for name in semantic_model.no_default_path_to]
        if semantic_model.dimensions:
            for dimension in semantic_model.dimensions:
                dimension.name = dimension.name.lower()
                if dimension.measure is not None:
                    dimension.measure = dimension.measure.lower()
                if dimension.entity is not None:
                    dimension.entity = dimension.entity.lower()
        if semantic_model.defaults and semantic_model.defaults.agg_time_dimension:
            semantic_model.defaults.agg_time_dimension = semantic_model.defaults.agg_time_dimension.lower()

    @staticmethod
    def _lowercase_top_level_objects(model: PydanticSemanticManifest) -> None:
        """Lowercases the names of model objects."""
        for metric in model.metrics:
            metric.default_paths = {
                name.lower(): entity_name.lower() for name, entity_name in metric.default_paths.items()
            }
        for dimension in model.dimensions:
            dimension.name = dimension.name.lower()
            dimension.entity = dimension.entity.lower()
            dimension.dimensions = [name.lower() for name in dimension.dimensions]
            dimension.metrics = [name.lower() for name in dimension.metrics]
        if model.semantic_models:
            for semantic_model in model.semantic_models:
                semantic_model.name = semantic_model.name.lower()
