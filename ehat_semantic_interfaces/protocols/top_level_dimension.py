from __future__ import annotations

from abc import abstractmethod
from typing import Optional, Protocol, Sequence

from ehat_semantic_interfaces.protocols.meta import SemanticLayerElementConfig
from ehat_semantic_interfaces.protocols.metadata import Metadata
from ehat_semantic_interfaces.type_enums import DimensionType


class TopLevelDimension(Protocol):
    """A dimension of an entity that is calculated from other dimensions of the same entity, and from metrics.

    e.g. `order_kind` from `is_gift` and `status` of an order, or `customer_group` from the `revenue` of a customer. It isn't in
    a semantic model, as it doesn't use the columns of a table.
    """

    @property
    @abstractmethod
    def name(self) -> str:  # noqa: D102
        pass

    @property
    @abstractmethod
    def entity(self) -> str:
        """The `name` of the entity, e.g. `customer` if it also has the role `buyer`."""
        pass

    @property
    @abstractmethod
    def type(self) -> DimensionType:  # noqa: D102
        pass

    @property
    @abstractmethod
    def dimensions(self) -> Sequence[str]:
        """The names of the dimensions that the `expr` uses, without the entity. e.g. `is_gift` for `order__is_gift`."""
        pass

    @property
    @abstractmethod
    def metrics(self) -> Sequence[str]:
        """The names of the metrics that the `expr` uses. Each has one value for each entity, over all time."""
        pass

    @property
    @abstractmethod
    def expr(self) -> str:
        """SQL on `dimensions` and `metrics`, which goes to the warehouse as it is."""
        pass

    @property
    @abstractmethod
    def description(self) -> Optional[str]:  # noqa: D102
        pass

    @property
    @abstractmethod
    def label(self) -> Optional[str]:
        """Returns a string representing a human readable label for the dimension."""
        pass

    @property
    @abstractmethod
    def config(self) -> Optional[SemanticLayerElementConfig]:  # noqa: D102
        pass

    @property
    @abstractmethod
    def metadata(self) -> Optional[Metadata]:  # noqa: D102
        pass
