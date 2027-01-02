from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Tuple

from ehat_semantics.model.semantics.top_level_dimension_lookup import TopLevelDimensionLookup
from ehat_semantics.specs.dimension_spec import DimensionSpec
from ehat_semantics.specs.entity_spec import EntitySpec
from ehat_semantics.specs.group_by_metric_spec import GroupByMetricSpec
from ehat_semantics.specs.linkable_spec_set import LinkableSpecSet

from ehat.dataflow.builder.source_node_recipe import DimensionCalculationRecipe
from ehat.dataflow.dataflow_plan import DataflowPlanNode
from ehat.dataflow.nodes.calculate_dimension import CalculateDimensionNode, DimensionCalculation
from ehat_semantic_interfaces.references import EntityReference

logger = logging.getLogger(__name__)


class DimensionCalculator:
    """Adds top-level dimensions to a plan. The tables and joins are the ones that the input dimensions need.

    A metric has the value of its own query by the entity, so nothing in the query that uses it changes the value.
    """

    def __init__(self, top_level_dimension_lookup: TopLevelDimensionLookup) -> None:  # noqa: D107
        self._top_level_dimension_lookup = top_level_dimension_lookup

    def create_calculations(self, linkable_specs: LinkableSpecSet) -> Tuple[DimensionCalculation, ...]:
        """Return how to calculate each top-level dimension in the specs, for the entity that it's asked for."""
        calculations = []
        for spec in dict.fromkeys(linkable_specs.dimension_specs):
            dimension = self._top_level_dimension_lookup.find_for_spec(spec)
            if dimension is not None:
                calculations.append(
                    DimensionCalculation(
                        output_spec=spec,
                        input_specs=tuple(DimensionSpec(name, spec.entity_links) for name in dimension.dimensions),
                        key_spec=EntitySpec(spec.entity_links[-1].element_name, spec.entity_links[:-1]),
                        expr=dimension.expr,
                        # In the query of the metric, the entity has its own name, and not the role that the dimension is for.
                        metric_specs=tuple(
                            GroupByMetricSpec(
                                element_name=metric_name,
                                entity_links=(),
                                metric_subquery_entity_links=(EntityReference(dimension.entity),),
                            )
                            for metric_name in dimension.metrics
                        ),
                    )
                )
        return tuple(calculations)

    @staticmethod
    def replace_with_inputs(
        linkable_specs: LinkableSpecSet, calculations: Sequence[DimensionCalculation]
    ) -> LinkableSpecSet:
        """Return the specs with the inputs and the keys, and without the dimensions that are calculated from them."""
        output_specs = {calculation.output_spec for calculation in calculations}
        return LinkableSpecSet.create_from_specs(
            (
                *(spec for spec in linkable_specs.as_tuple if spec not in output_specs),
                *(spec for calculation in calculations for spec in calculation.input_specs),
                *(calculation.key_spec for calculation in calculations),
            )
        ).dedupe()

    @staticmethod
    def add_dimensions(node: DataflowPlanNode, recipes: Sequence[DimensionCalculationRecipe]) -> DataflowPlanNode:
        """Return the node with the calculated dimensions. It has to have the input dimensions and the keys."""
        for recipe in recipes:
            node = CalculateDimensionNode.create(node, recipe.calculation, recipe.metric_nodes)
        return node
