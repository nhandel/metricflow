from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from ehat_semantics.specs.linkable_spec_set import LinkableSpecSet

from ehat.dataflow.builder.node_evaluator import JoinLinkableInstancesRecipe
from ehat.dataflow.dataflow_plan import DataflowPlanNode
from ehat.dataflow.nodes.calculate_dimension import DimensionCalculation
from ehat.dataflow.nodes.join_to_base import JoinDescription


@dataclass(frozen=True)
class DimensionCalculationRecipe:
    """A calculation, and the nodes with the values of its metrics for each entity."""

    calculation: DimensionCalculation
    metric_nodes: Tuple[DataflowPlanNode, ...]


@dataclass(frozen=True)
class SourceNodeRecipe:
    """Get a recipe for how to build a dataflow plan node that outputs simple-metric inputs and linkable instances as needed."""

    source_node: DataflowPlanNode
    required_local_linkable_specs: LinkableSpecSet
    join_linkable_instances_recipes: Tuple[JoinLinkableInstancesRecipe, ...]
    all_linkable_specs_required_for_source_nodes: LinkableSpecSet
    # The top-level dimensions to add after the joins.
    dimension_calculations: Tuple[DimensionCalculationRecipe, ...] = ()

    @property
    def join_targets(self) -> List[JoinDescription]:
        """Joins to be made to source node."""
        return [join_recipe.join_description for join_recipe in self.join_linkable_instances_recipes]
