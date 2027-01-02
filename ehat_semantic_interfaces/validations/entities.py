from __future__ import annotations

import logging
from typing import Generic, List, Optional, Sequence

from ehat_semantic_interfaces.aggregated_dimensions import find_entities_without_need_for_model
from ehat_semantic_interfaces.protocols import Entity, SemanticManifest, SemanticManifestT, SemanticModel
from ehat_semantic_interfaces.references import SemanticModelElementReference, SemanticModelReference
from ehat_semantic_interfaces.type_enums import EntityType
from ehat_semantic_interfaces.validations.unique_valid_name import UniqueAndValidNameRule
from ehat_semantic_interfaces.validations.validator_helpers import (
    FileContext,
    SemanticManifestValidationRule,
    SemanticModelContext,
    SemanticModelElementContext,
    SemanticModelElementType,
    ValidationError,
    ValidationIssue,
    validate_safely,
)

logger = logging.getLogger(__name__)


class NaturalEntityConfigurationRule(SemanticManifestValidationRule[SemanticManifestT], Generic[SemanticManifestT]):
    """Ensures that entities marked as EntityType.NATURAL are configured correctly."""

    @staticmethod
    @validate_safely(
        whats_being_done=(
            "checking that each semantic model has no more than one natural entity, and that "
            "natural entities are used in the appropriate contexts"
        )
    )
    def _validate_semantic_model_natural_entities(semantic_model: SemanticModel) -> Sequence[ValidationIssue]:
        issues: List[ValidationIssue] = []
        context = SemanticModelContext(
            file_context=FileContext.from_metadata(metadata=semantic_model.metadata),
            semantic_model=SemanticModelReference(semantic_model_name=semantic_model.name),
        )

        natural_entity_names = set(
            [entity.name for entity in semantic_model.entities if entity.type is EntityType.NATURAL]
        )
        if len(natural_entity_names) > 1:
            error = ValidationError(
                context=context,
                message=f"Semantic models can have at most one natural entity, but semantic model "
                f"`{semantic_model.name}` has {len(natural_entity_names)} distinct natural entities set! "
                f"{natural_entity_names}.",
            )
            issues.append(error)
        if natural_entity_names and not [dim for dim in semantic_model.dimensions if dim.validity_params]:
            error = ValidationError(
                context=context,
                message=f"The use of `natural` entities is currently supported only in conjunction with a validity "
                f"window defined in the set of time dimensions associated with the semantic model. Semantic model "
                f"`{semantic_model.name}` uses a natural entity ({natural_entity_names}) but does not define a "
                f"validity window!",
            )
            issues.append(error)

        return issues

    @staticmethod
    @validate_safely(whats_being_done="checking that entities marked as EntityType.NATURAL are properly configured")
    def validate_manifest(semantic_manifest: SemanticManifestT) -> Sequence[ValidationIssue]:
        """Validate entities marked as EntityType.NATURAL."""
        issues: List[ValidationIssue] = []
        for semantic_model in semantic_manifest.semantic_models:
            issues += NaturalEntityConfigurationRule._validate_semantic_model_natural_entities(
                semantic_model=semantic_model
            )

        return issues


class EntityRoleRule(SemanticManifestValidationRule[SemanticManifestT], Generic[SemanticManifestT]):
    """Checks the roles and the related names of entities.

    `UniqueAndValidNameRule` checks that the role is a valid name, and that nothing else in the semantic model has it.
    """

    @staticmethod
    def _find_problem(entity: Entity, semantic_manifest: SemanticManifest) -> Optional[str]:
        semantic_models = semantic_manifest.semantic_models
        if entity.related_name is not None:
            if entity.type is not EntityType.FOREIGN:
                return f"has the type `{entity.type.value}`, but only a foreign entity can have a related name."
            if UniqueAndValidNameRule.check_valid_name(entity.related_name):
                return f"has the related name `{entity.related_name}`, which isn't a valid name."
        if entity.role is None:
            return None
        if entity.type is not EntityType.FOREIGN:
            return f"has the type `{entity.type.value}`, but only a foreign entity can have a role."
        # A `primary_entity` of a semantic model doesn't count since there is no column to join on. A dimension that is calculated
        # for each of the entities doesn't need a semantic model.
        names_to_join_to = {
            other_entity.name
            for other_model in semantic_models
            for other_entity in other_model.entities
            if other_entity.is_linkable_entity_type
        } | find_entities_without_need_for_model(semantic_models, semantic_manifest.dimensions)
        if entity.name not in names_to_join_to:
            problem = "has a role, but no semantic model has a primary, unique or natural entity with that name."
            # e.g. `{name: buyer, role: user}` instead of `{name: user, role: buyer}`.
            if entity.role in names_to_join_to:
                problem += (
                    f" The name and the role look swapped. To join to `{entity.role}`, use `name: {entity.role}` and "
                    f"`role: {entity.name}`."
                )
            return problem

        # Queries only use the role, so values for different things would be combined otherwise. e.g. the orders of a
        # `buyer` that is a user, and the refunds of a `buyer` that is a company.
        for other_model in semantic_models:
            other_names = {
                other_entity.name for other_entity in other_model.entities if other_entity.reference == entity.reference
            }
            # A `primary_entity` doesn't have a column, but it's in the names of the dimensions. e.g. `buyer__country`.
            if other_model.primary_entity_reference == entity.reference:
                other_names.add(entity.role)
            for other_name in other_names - {entity.name}:
                return (
                    f"has the role `{entity.role}`, but in semantic model `{other_model.name}` that is the entity "
                    f"`{other_name}`. The same name in queries has to be the same entity."
                )
        return None

    @staticmethod
    @validate_safely(whats_being_done="checking the roles of entities")
    def validate_manifest(semantic_manifest: SemanticManifestT) -> Sequence[ValidationIssue]:  # noqa: D102
        issues: List[ValidationIssue] = []
        for semantic_model in semantic_manifest.semantic_models:
            for entity in semantic_model.entities:
                problem = EntityRoleRule._find_problem(entity=entity, semantic_manifest=semantic_manifest)
                if problem is not None:
                    issues.append(
                        ValidationError(
                            context=SemanticModelElementContext(
                                file_context=FileContext.from_metadata(metadata=semantic_model.metadata),
                                semantic_model_element=SemanticModelElementReference(
                                    semantic_model_name=semantic_model.name, element_name=entity.reference.element_name
                                ),
                                element_type=SemanticModelElementType.ENTITY,
                            ),
                            message=f"Entity `{entity.name}` in semantic model `{semantic_model.name}` {problem}",
                        )
                    )
        return issues
