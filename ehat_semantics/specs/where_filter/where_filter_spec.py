from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Tuple

from ehat_semantics.semantic_graph.attribute_resolution.group_by_item_set import (
    GroupByItemSet,
)
from ehat_semantics.specs.instance_spec import LinkableInstanceSpec
from ehat_semantics.specs.linkable_spec_set import LinkableSpecSet
from ehat_semantics.specs.metadata_spec import MetadataSpec
from ehat_semantics.specs.spec_set import InstanceSpecSet
from ehat_semantics.specs.where_filter.exists_match import ExistsMatch
from ehat_semantics.sql.sql_bind_parameters import SqlBindParameterSet

from ehat_semantic_interfaces.dataclass_serialization import SerializableDataclass


@dataclass(frozen=True)
class WhereFilterSpec(SerializableDataclass):
    """Similar to the WhereFilter, but with the where_sql_template rendered and used elements extracted.

    For example:

    WhereFilter(where_sql_template="{{ Dimension('listing__country') }} == 'US'"))

    ->

    WhereFilterSpec(
        where_sql="listing__country == 'US'",
        bind_parameter_set: SqlBindParameters(),
        linkable_specs: (
            DimensionSpec(
                element_name='country',
                entity_links=('listing',),
        ),
        linkable_elements: (
            LinkableDimension(
                semantic_model_origin=SemanticModelReference(semantic_model_name='listings_latest')
                element_name='country',
                ...
            )
        )
    )
    """

    # Debating whether where_sql / bind_parameter_set belongs here. where_sql may become dialect specific if we introduce
    # quoted identifiers later.
    where_sql: str
    bind_parameters: SqlBindParameterSet
    element_set: GroupByItemSet
    # `where_sql` has a column for each of these. The entities to match are in `element_set`.
    exists_matches: Tuple[ExistsMatch, ...] = ()
    # Columns in `where_sql` that aren't group-by items. See `create_for_column`.
    metadata_specs: Tuple[MetadataSpec, ...] = ()
    # `where_sql` split at the names of the columns, e.g. ("", "listing__country", " == 'US'"). The names are the items at
    # odd positions. Empty if there are no columns, if it's not certain that each name is used as a column, or if there's
    # an `EXISTS`.
    where_sql_split_at_columns: Tuple[str, ...] = field(default=(), compare=False, repr=False)

    @staticmethod
    def create_for_column(metadata_spec: MetadataSpec) -> WhereFilterSpec:
        """Keep the rows where the column is true, e.g. `_where_1` for the `where` of a measure."""
        column_name = metadata_spec.dunder_name
        return WhereFilterSpec(
            where_sql=column_name,
            bind_parameters=SqlBindParameterSet(),
            element_set=GroupByItemSet(),
            metadata_specs=(metadata_spec,),
            where_sql_split_at_columns=("", column_name, ""),
        )

    @cached_property
    def linkable_spec_set(self) -> LinkableSpecSet:
        """Return the `LinkableSpecSet` of the group-by items referenced in this filter."""
        return LinkableSpecSet.create_from_specs(self.element_set.specs)

    @cached_property
    def linkable_specs(self) -> Tuple[LinkableInstanceSpec, ...]:  # noqa: D102
        return self.element_set.specs

    @cached_property
    def instance_spec_set(self) -> InstanceSpecSet:  # noqa: D102
        return InstanceSpecSet.create_from_specs((*self.linkable_specs, *self.metadata_specs))
