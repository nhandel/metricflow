from __future__ import annotations

import functools
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Tuple

from ehat.protocols.sql_engine_features import SqlEngineFeatures
from ehat.sql.optimizer.column_pruning.column_pruner import SqlColumnPrunerOptimizer
from ehat.sql.optimizer.inner_joins import SqlInnerJoinOptimizer
from ehat.sql.optimizer.join_key_merger import SqlJoinKeyMerger
from ehat.sql.optimizer.plain_cte_inliner import SqlPlainCteInliner
from ehat.sql.optimizer.readable_names import SqlReadableNameOptimizer
from ehat.sql.optimizer.rewriting_sub_query_reducer import SqlRewritingSubQueryReducer
from ehat.sql.optimizer.shared_steps import SqlSharedStepOptimizer
from ehat.sql.optimizer.sql_query_plan_optimizer import SqlPlanOptimizer
from ehat.sql.optimizer.table_alias_simplifier import SqlTableAliasSimplifier
from ehat_semantic_interfaces.enum_extension import assert_values_exhausted

logger = logging.getLogger(__name__)


@functools.total_ordering
class SqlOptimizationLevel(Enum):
    """Defines the level of query optimization and the associated optimizers to apply."""

    O0 = "O0"
    O1 = "O1"
    O2 = "O2"
    O3 = "O3"
    O4 = "O4"
    O5 = "O5"

    @staticmethod
    def default_level() -> SqlOptimizationLevel:  # noqa: D102
        return SqlOptimizationLevel.O5

    def __lt__(self, other: SqlOptimizationLevel) -> bool:  # noqa: D105
        if not isinstance(other, SqlOptimizationLevel):
            return NotImplemented

        return self.name < other.name


@dataclass(frozen=True)
class SqlGenerationOptionSet:
    """Defines the different SQL generation optimizers / options that should be used at each level."""

    optimizers: Tuple[SqlPlanOptimizer, ...]

    # Specifies whether CTEs can be used to simplify generated SQL.
    allow_cte: bool

    @staticmethod
    def options_for_level(  # noqa: D102
        level: SqlOptimizationLevel, engine_features: SqlEngineFeatures
    ) -> SqlGenerationOptionSet:
        optimizers: Tuple[SqlPlanOptimizer, ...] = ()
        alias_simplifier = SqlTableAliasSimplifier(
            has_ambiguous_alias_resolution=engine_features.has_ambiguous_alias_resolution
        )
        inner_join_optimizers = (SqlInnerJoinOptimizer(),) if engine_features.has_tested_optimizers else ()
        allow_cte = False
        if level is SqlOptimizationLevel.O0:
            pass
        elif level is SqlOptimizationLevel.O1:
            optimizers = (alias_simplifier,)
        elif level is SqlOptimizationLevel.O2:
            optimizers = (SqlColumnPrunerOptimizer(), alias_simplifier)
        elif level is SqlOptimizationLevel.O3:
            optimizers = (SqlColumnPrunerOptimizer(), alias_simplifier)
        elif level is SqlOptimizationLevel.O4:
            optimizers = (
                SqlColumnPrunerOptimizer(),
                SqlRewritingSubQueryReducer(
                    use_column_alias_in_group_bys=engine_features.use_column_alias_in_group_by,
                    has_ambiguous_alias_resolution=engine_features.has_ambiguous_alias_resolution,
                ),
                *inner_join_optimizers,
                alias_simplifier,
                SqlReadableNameOptimizer(allow_cte=False),
            )
        elif level is SqlOptimizationLevel.O5:
            name_optimizer = SqlReadableNameOptimizer(allow_cte=True)
            optimizers = (
                SqlColumnPrunerOptimizer(),
                *((SqlPlainCteInliner(), SqlColumnPrunerOptimizer()) if engine_features.has_tested_optimizers else ()),
                SqlRewritingSubQueryReducer(
                    use_column_alias_in_group_bys=engine_features.use_column_alias_in_group_by,
                    has_ambiguous_alias_resolution=engine_features.has_ambiguous_alias_resolution,
                ),
                *inner_join_optimizers,
                alias_simplifier,
                name_optimizer,
                *(
                    # A step that has more columns than before can need other aliases and names.
                    (
                        SqlSharedStepOptimizer(
                            next_optimizers=(alias_simplifier, name_optimizer),
                            can_mix_percentile_values=engine_features.can_mix_percentile_values,
                        ),
                    )
                    if engine_features.has_tested_optimizers
                    else ()
                ),
                *((SqlJoinKeyMerger(),) if engine_features.can_merge_join_keys else ()),
            )
            allow_cte = True
        else:
            assert_values_exhausted(level)

        return SqlGenerationOptionSet(
            optimizers=optimizers,
            allow_cte=allow_cte,
        )
