from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from functools import cached_property
from typing import Optional, Tuple

from ehat_semantics.errors.error_classes import SemanticManifestConfigurationError
from ehat_semantics.specs.instance_spec import LinkableInstanceSpec

from ehat_semantic_interfaces.aggregated_dimensions import AggregatedDimension, find_aggregated_dimensions
from ehat_semantic_interfaces.call_parameter_sets import InvalidExistsException
from ehat_semantic_interfaces.parsing.where_filter.exists_template import ExistsTemplate
from ehat_semantic_interfaces.protocols import SemanticManifest
from ehat_semantic_interfaces.references import EntityReference, SemanticModelElementReference

logger = logging.getLogger(__name__)


class AggregatedDimensionLookup:
    """Finds the dimensions that are calculated from many rows, e.g. `is_gift` for each `order`.

    Raises a `SemanticManifestConfigurationError` if there's an `EXISTS(order__tags WHERE ...)` in an `expr`, as that only works
    in a filter.
    """

    def __init__(self, semantic_manifest: SemanticManifest) -> None:  # noqa: D107
        for description, expr in self._get_expressions(semantic_manifest):
            self._check_has_no_exists(description, expr)
        self._semantic_models = semantic_manifest.semantic_models

    @cached_property
    def _name_to_dimension(self) -> Mapping[Tuple[str, str], AggregatedDimension]:
        """The key has the name of an entity in queries, which can be a role, and the name of the dimension."""
        # The validation checks that a role is only used for one entity, and that an entity has the dimension only once.
        query_names = {
            (entity.name, entity.reference.element_name) for model in self._semantic_models for entity in model.entities
        }
        return {
            (query_name, aggregated_dimension.dimension.name): aggregated_dimension
            for aggregated_dimension in find_aggregated_dimensions(self._semantic_models)
            for entity_name, query_name in sorted(query_names)
            if entity_name == aggregated_dimension.entity.name
        }

    @cached_property
    def _element_to_dimension(self) -> Mapping[SemanticModelElementReference, AggregatedDimension]:
        return {
            SemanticModelElementReference(
                aggregated_dimension.semantic_model.name, aggregated_dimension.dimension.name
            ): aggregated_dimension
            for aggregated_dimension in self._name_to_dimension.values()
        }

    def find(self, entity_reference: EntityReference, dimension_name: str) -> Optional[AggregatedDimension]:
        """Return the dimension for an entity by its name in queries, e.g. `buyer` and `first_order_at`."""
        return self._name_to_dimension.get((entity_reference.element_name, dimension_name))

    def find_for_spec(self, spec: LinkableInstanceSpec) -> Optional[AggregatedDimension]:
        """Return the definition, e.g. for `item__order__is_gift`. It's `None` if this is a value in the rows of a table."""
        return self.find(spec.entity_links[-1], spec.element_name) if spec.entity_links else None

    def find_for_element(self, element: SemanticModelElementReference) -> Optional[AggregatedDimension]:
        """Similar to `find`, given the semantic model with the rows."""
        return self._element_to_dimension.get(element)

    def get_query_entities(self, element: SemanticModelElementReference) -> Tuple[EntityReference, ...]:
        """Return the entities that have the dimension in queries. These are only names that a semantic model has.

        e.g. `customer` and the role `payer`, or only `payer` if no semantic model has a plain `customer`.
        """
        aggregated_dimension = self._element_to_dimension[element]
        return tuple(
            EntityReference(query_name)
            for (query_name, _), other_dimension in self._name_to_dimension.items()
            if other_dimension is aggregated_dimension
        )

    def get_for_entity(self, entity_name: str) -> Tuple[AggregatedDimension, ...]:
        """Return the dimensions of the entity with this `name`, e.g. `customer` for the role `buyer`."""
        return tuple(
            aggregated_dimension
            for aggregated_dimension in self._element_to_dimension.values()
            if aggregated_dimension.entity.name == entity_name
        )

    @staticmethod
    def _get_expressions(semantic_manifest: SemanticManifest) -> Iterable[Tuple[str, Optional[str]]]:
        for semantic_model in semantic_manifest.semantic_models:
            in_model = f"in semantic model `{semantic_model.name}`"
            for entity in semantic_model.entities:
                yield f"Entity `{entity.reference.element_name}` {in_model}", entity.expr
            for measure in semantic_model.measures:
                for expr in (measure.expr, measure.where, measure.agg_params.order_by if measure.agg_params else None):
                    yield f"Measure `{measure.name}` {in_model}", expr
            for dimension in semantic_model.dimensions:
                yield f"Dimension `{dimension.name}` {in_model}", dimension.expr
        for metric in semantic_manifest.metrics:
            params = metric.type_params.metric_aggregation_params
            order_by = params.agg_params.order_by if params is not None and params.agg_params is not None else None
            for expr in (metric.type_params.expr, order_by):
                yield f"Metric `{metric.name}`", expr

    @staticmethod
    def _check_has_no_exists(description: str, expr: Optional[str]) -> None:
        if expr is None:
            return
        try:
            has_exists = len(ExistsTemplate.parse(expr).calls) > 0
        except InvalidExistsException:
            has_exists = True
        if has_exists:
            raise SemanticManifestConfigurationError(
                f"{description} can't have an EXISTS in its definition. Define a measure and a dimension in the semantic model "
                f"with the rows instead, e.g. in the one with the tags of an order:\n"
                f"  measures:\n"
                f"    - {{name: gift_tags, agg: any, expr: tag_name = 'gift'}}\n"
                f"  dimensions:\n"
                f"    - {{name: is_gift, type: categorical, measure: gift_tags, entity: order}}\n"
                f"Then use `order__is_gift` in a group-by or a filter. The definition has: {expr}"
            )
