from __future__ import annotations

from abc import abstractmethod
from typing import Optional, Protocol, Sequence

from ehat_semantic_interfaces.protocols.meta import SemanticLayerElementConfig
from ehat_semantic_interfaces.references import EntityReference
from ehat_semantic_interfaces.type_enums import EntityType


class Entity(Protocol):
    """Describes a entity."""

    @property
    @abstractmethod
    def name(self) -> str:
        """The name that entities in different semantic models need to have in common to be joined."""
        pass

    @property
    @abstractmethod
    def description(self) -> Optional[str]:  # noqa: D102
        pass

    @property
    @abstractmethod
    def type(self) -> EntityType:  # noqa: D102
        pass

    @property
    @abstractmethod
    def role(self) -> Optional[str]:
        """The name to use in queries instead of `name`, so that a semantic model can have the same entity multiple times.

        e.g. an order with the roles `buyer` and `seller`, which both join to the entity `user` in another semantic model.
        """
        pass

    @property
    @abstractmethod
    def related_name(self) -> Optional[str]:
        """What the rows with a foreign entity are called from the other side. By default, the name of the semantic model.

        e.g. with `tags` for the entity `order` in `order_tags`, a filter can use `EXISTS(order__tags)`.
        """
        pass

    @property
    @abstractmethod
    def default_path_to(self) -> Sequence[str]:
        """The entities that a short name in a query gets to through this one, if there are other ways as well.

        e.g. with `customer` for the entity `order` in `events`, `customer__country` is `order__customer__country` for
        metrics in `events`.
        """
        pass

    @property
    @abstractmethod
    def expr(self) -> Optional[str]:  # noqa: D102
        pass

    @property
    @abstractmethod
    def reference(self) -> EntityReference:
        """Returns a reference to the entity. This uses the role if there is one, so it's unique in a semantic model."""
        ...

    @property
    @abstractmethod
    def is_linkable_entity_type(self) -> bool:
        """Indicates whether this entity can be used as a linkable entity type for joins.

        That is, can you use the entity as a linkable element in multi-hop dundered syntax. For example,
        the country dimension in the listings model can be linked via listing__country, because listing
        is the primary key.

        At the moment, you may only request things accessible via primary, unique, or natural keys, with natural
        keys reserved for SCD Type II style tables.
        """
        ...

    @property
    @abstractmethod
    def label(self) -> Optional[str]:
        """Returns a string representing a human readable label for the entity."""
        pass

    @property
    @abstractmethod
    def config(self) -> Optional[SemanticLayerElementConfig]:  # noqa: D102
        pass
