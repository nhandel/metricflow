from __future__ import annotations

import logging
from collections.abc import Set
from enum import Enum
from typing import FrozenSet, List, Sequence

from ehat_semantics.model.semantic_manifest_lookup import SemanticManifestLookup
from ehat_semantics.specs.column_assoc import ColumnAssociationResolver

from ehat.dataflow.optimizer.common_subgraph.common_subgraph_deduplication_optimizer import (
    CommonSubgraphDeduplicationOptimizer,
)
from ehat.dataflow.optimizer.conditional_aggregation.conditional_aggregation_optimizer import (
    ConditionalAggregationOptimizer,
)
from ehat.dataflow.optimizer.cumulative_pre_aggregation.cumulative_pre_aggregation_optimizer import (
    CumulativePreAggregationOptimizer,
)
from ehat.dataflow.optimizer.dataflow_plan_optimizer import DataflowPlanOptimizer
from ehat.dataflow.optimizer.source_scan.source_scan_optimizer import SourceScanOptimizer
from ehat.plan_conversion.to_sql_plan.dataflow_to_subquery import DataflowNodeToSqlSubqueryVisitor
from ehat.protocols.sql_engine_features import SqlEngineFeatures
from ehat_semantic_interfaces.enum_extension import assert_values_exhausted
from ehat_semantic_interfaces.type_enums import AggregationType

logger = logging.getLogger(__name__)


class DataflowPlanOptimization(Enum):
    """Enumeration of optimization types available for execution.

    Values indicate order of application. Passthrough metric evaluation is applied first as the metric evaluation plan
    is used to generate the initial dataflow plan. The resulting dataflow plan can be fed into the source scan
    optimizer, followed by cumulative pre-aggregation, common subgraph deduplication and conditional aggregation.
    """

    SOURCE_SCAN = 0
    PASSTHROUGH_METRIC_EVALUATION = 1
    CUMULATIVE_PRE_AGGREGATION = 2
    COMMON_SUBGRAPH_DEDUPLICATION = 3
    CONDITIONAL_AGGREGATION = 4

    @staticmethod
    def all_optimizations() -> FrozenSet[DataflowPlanOptimization]:
        """All available optimizations."""
        return frozenset(DataflowPlanOptimization)

    @staticmethod
    def default_optimizations(engine_features: SqlEngineFeatures) -> FrozenSet[DataflowPlanOptimization]:
        """The optimizations that are applied to a query on an engine unless the query asks for other ones."""
        if engine_features.has_tested_optimizers:
            return DataflowPlanOptimization.all_optimizations()
        # The only one that MetricFlow uses by default.
        return frozenset((DataflowPlanOptimization.SOURCE_SCAN,))


class DataflowPlanOptimizerFactory:
    """Factory class for initializing an enumerated set of optimizers.

    This allows us to centralize initialization and, most importantly, share class instances with cached high cost
    processing between the DataflowPlanBuilder and the optimizer instances requiring that functionality.
    """

    def __init__(
        self,
        node_data_set_resolver: DataflowNodeToSqlSubqueryVisitor,
        semantic_manifest_lookup: SemanticManifestLookup,
        column_association_resolver: ColumnAssociationResolver,
        engine_features: SqlEngineFeatures = SqlEngineFeatures(),
    ) -> None:
        """Initializer.

        This collects all of the initialization requirements for the optimizers it manages.
        """
        self._node_data_set_resolver = node_data_set_resolver
        self._semantic_manifest_lookup = semantic_manifest_lookup
        self._column_association_resolver = column_association_resolver
        self._engine_features = engine_features

    def _get_metric_names_to_keep_apart(self) -> Set[str]:
        """Return the simple metrics with an exact percentile, if the engine can't mix those of different values.

        This includes metrics for the same value. `SqlSharedStepOptimizer` puts those back together, as it can see in the SQL
        whether they have the same ORDER BY.
        """
        if self._engine_features.can_mix_percentile_values:
            return frozenset()
        return {
            name
            for name, metric_input in (
                self._semantic_manifest_lookup.manifest_object_lookup.simple_metric_name_to_input.items()
            )
            if metric_input.agg is AggregationType.PERCENTILE
            and not (metric_input.agg_params and metric_input.agg_params.use_approximate_percentile)
        }

    def get_optimizers(self, optimizations: Set[DataflowPlanOptimization]) -> Sequence[DataflowPlanOptimizer]:
        """Initializes and returns a sequence of optimizers matching the input optimization requests."""
        optimizers: List[DataflowPlanOptimizer] = []
        for optimization in sorted(list(optimizations), key=lambda x: x.value):
            if optimization is DataflowPlanOptimization.PASSTHROUGH_METRIC_EVALUATION:
                # This optimization is handled through a separate step in plan generation.
                pass
            elif optimization is DataflowPlanOptimization.SOURCE_SCAN:
                optimizers.append(SourceScanOptimizer(self._get_metric_names_to_keep_apart()))
            elif optimization is DataflowPlanOptimization.CUMULATIVE_PRE_AGGREGATION:
                optimizers.append(
                    CumulativePreAggregationOptimizer(
                        semantic_manifest_lookup=self._semantic_manifest_lookup,
                        node_data_set_resolver=self._node_data_set_resolver,
                        column_association_resolver=self._column_association_resolver,
                    )
                )
            elif optimization is DataflowPlanOptimization.COMMON_SUBGRAPH_DEDUPLICATION:
                optimizers.append(CommonSubgraphDeduplicationOptimizer())
            elif optimization is DataflowPlanOptimization.CONDITIONAL_AGGREGATION:
                optimizers.append(ConditionalAggregationOptimizer(self._node_data_set_resolver))
            else:
                assert_values_exhausted(optimization)

        return tuple(optimizers)
