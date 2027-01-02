"""Base classes for modeling a graph.

The graph object in `networkx` was evaluated, but it was not found to be well-typed.
"""
from __future__ import annotations

import itertools
import logging
from abc import ABC, abstractmethod
from functools import cached_property
from typing import ClassVar, Generic, Optional, TypeVar

from ehat_semantics.toolkit.collections.ordered_set import FrozenOrderedSet, OrderedSet
from ehat_semantics.toolkit.dataclass_helpers import fast_frozen_dataclass
from ehat_semantics.toolkit.ehat_graph.comparable import Comparable
from ehat_semantics.toolkit.ehat_graph.formatting.dot_attributes import (
    DotEdgeAttributeSet,
    DotGraphAttributeSet,
    DotNodeAttributeSet,
)
from ehat_semantics.toolkit.ehat_graph.formatting.graph_formatter import EhatGraphFormatter
from ehat_semantics.toolkit.ehat_graph.formatting.pretty_graph_formatter import PrettyFormatGraphFormatter
from ehat_semantics.toolkit.ehat_graph.graph_element import (
    EhatGraphElement,
)
from ehat_semantics.toolkit.ehat_graph.graph_id import EhatGraphId
from ehat_semantics.toolkit.ehat_graph.graph_labeling import EhatGraphLabel
from ehat_semantics.toolkit.ehat_graph.node_descriptor import EhatGraphNodeDescriptor
from ehat_semantics.toolkit.ehat_logging.format_option import PrettyFormatOption
from ehat_semantics.toolkit.ehat_logging.lazy_formattable import LazyFormat
from ehat_semantics.toolkit.ehat_logging.pretty_formattable import EhatPrettyFormattable
from ehat_semantics.toolkit.ehat_logging.pretty_formatter import (
    EhatPrettyFormatter,
    PrettyFormatContext,
)
from typing_extensions import Self, override

logger = logging.getLogger(__name__)

NodeT = TypeVar("NodeT", bound="EhatGraphNode")
EdgeT = TypeVar("EdgeT", bound="EhatGraphEdge")

NodeT_co = TypeVar("NodeT_co", bound="EhatGraphNode", covariant=True)
EdgeT_co = TypeVar("EdgeT_co", bound="EhatGraphEdge", covariant=True)


class EhatGraphNode(EhatGraphElement, EhatPrettyFormattable, Comparable, ABC):
    """Base class for nodes in a directed graph."""

    _DEFAULT_NODE_LABELS: ClassVar[OrderedSet[EhatGraphLabel]] = FrozenOrderedSet()

    def as_dot_node(self, include_graphical_attributes: bool) -> DotNodeAttributeSet:
        """Return this as attributes for a DOT node.

        Args:
            include_graphical_attributes: If set, include attributes for a graphical representation.

        Returns: An attribute set that can be used to create the DOT node.
        """
        return DotNodeAttributeSet.create(
            name=self.node_descriptor.node_name,
        )

    @property
    @abstractmethod
    def node_descriptor(self) -> EhatGraphNodeDescriptor:  # noqa: D102
        raise NotImplementedError

    @property
    def labels(self) -> OrderedSet[EhatGraphLabel]:
        """Return the labels that can be used for lookups to get this node."""
        return EhatGraphNode._DEFAULT_NODE_LABELS

    @override
    def pretty_format(self, format_context: PrettyFormatContext) -> Optional[str]:
        formatter = EhatPrettyFormatter(
            format_option=format_context.formatter.format_option.merge(
                PrettyFormatOption(include_object_field_names=False)
            )
        )
        return formatter.pretty_format_object_by_parts(
            class_name=self.__class__.__name__,
            field_mapping={
                "node": self.node_descriptor.node_name,
            },
        )


@fast_frozen_dataclass(order=False)
class EhatGraphEdge(EhatGraphElement, EhatPrettyFormattable, Comparable, Generic[NodeT_co], ABC):
    """Base class for edges in a directed graph.

    An edge can be visualized as an arrow that points from the tail node to the head node.
    """

    _DEFAULT_EDGE_LABELS: ClassVar[OrderedSet[EhatGraphLabel]] = FrozenOrderedSet()

    tail_node: NodeT_co
    head_node: NodeT_co

    @property
    @abstractmethod
    def inverse(self) -> Self:
        """Return the inverse edge."""
        raise NotImplementedError()

    def as_dot_edge(self, include_graphical_attributes: bool) -> DotEdgeAttributeSet:
        """Return this as attributes for a DOT edge.

        Args:
            include_graphical_attributes: If set, include attributes for a graphical representation.

        Returns: An attribute set that can be used to create the DOT edge.
        """
        return DotEdgeAttributeSet.create(
            tail_name=self.tail_node.node_descriptor.node_name,
            head_name=self.head_node.node_descriptor.node_name,
        )

    @property
    def labels(self) -> OrderedSet[EhatGraphLabel]:
        """Return the labels that can be used for lookups to get this edge."""
        return EhatGraphEdge._DEFAULT_EDGE_LABELS

    @override
    def pretty_format(self, format_context: PrettyFormatContext) -> Optional[str]:
        formatter = EhatPrettyFormatter(
            format_option=format_context.formatter.format_option.merge(
                PrettyFormatOption(include_object_field_names=False)
            )
        )
        return formatter.pretty_format_object_by_parts(
            class_name=self.__class__.__name__,
            field_mapping={
                "edge_str": f"{self.tail_node.node_descriptor.node_name} -> {self.head_node.node_descriptor.node_name}",
            },
        )

    @cached_property
    def labels_for_path_addition(self) -> OrderedSet[EhatGraphLabel]:
        """Return the labels for this edge and the head node.

        This is useful for collecting labels while building a path by adding an edge.
        """
        return self.labels.union(self.head_node.labels)


class EhatGraph(EhatPrettyFormattable, Generic[NodeT_co, EdgeT_co], ABC):
    """Base class for a directed graph."""

    @property
    @abstractmethod
    def nodes(self) -> OrderedSet[NodeT_co]:
        """Return the set of nodes in the graph."""
        raise NotImplementedError()

    @abstractmethod
    def nodes_with_labels(self, *graph_labels: EhatGraphLabel) -> OrderedSet[NodeT_co]:
        """Return nodes in the graph with any one of the given labels.

        # TODO: Maybe rename to `nodes_with_any_label`.
        """
        raise NotImplementedError()

    def node_with_label(self, label: EhatGraphLabel) -> NodeT_co:
        """Finds the node with the given label. If not exactly one if found, an error is raised."""
        nodes = self.nodes_with_labels(label)
        matching_node_count = len(nodes)
        if matching_node_count != 1:
            raise KeyError(
                LazyFormat(
                    "Did not find exactly one node with the given label",
                    matching_node_count=matching_node_count,
                    first_10_nodes=list(itertools.islice(nodes, 10)),
                )
            )
        return next(iter(nodes))

    @property
    @abstractmethod
    def edges(self) -> OrderedSet[EdgeT_co]:
        """Return the set of edges in a graph."""
        raise NotImplementedError()

    @abstractmethod
    def edges_with_tail_node(self, tail_node: EhatGraphNode) -> OrderedSet[EdgeT_co]:
        """Returns edges with the given tail node."""
        raise NotImplementedError()

    @abstractmethod
    def edges_with_head_node(self, tail_node: EhatGraphNode) -> OrderedSet[EdgeT_co]:
        """Returns edges with the given head node."""
        raise NotImplementedError()

    def format(self, formatter: EhatGraphFormatter = PrettyFormatGraphFormatter()) -> str:
        """Return a representation of this graph using the given formatter."""
        return formatter.format_graph(self)

    @abstractmethod
    def successors(self, node: EhatGraphNode) -> OrderedSet[NodeT_co]:
        """Returns successors of the given node.

        Raises `UnknownNodeException` if the node does not exist in the graph.
        """
        return FrozenOrderedSet(edge.head_node for edge in self.edges_with_tail_node(node))

    @abstractmethod
    def predecessors(self, node: EhatGraphNode) -> OrderedSet[NodeT_co]:
        """Returns predecessors of the given node.

        Raises `UnknownNodeException` if the node does not exist in the graph.
        """
        return FrozenOrderedSet(edge.tail_node for edge in self.edges_with_head_node(node))

    @override
    def pretty_format(self, format_context: PrettyFormatContext) -> str:
        return format_context.formatter.pretty_format_object_by_parts(
            class_name=self.__class__.__name__,
            field_mapping={"nodes": self.nodes, "edges": self.edges},
        )

    @abstractmethod
    def as_sorted(self) -> Self:
        """Return a copy of this graph with the nodes and edges sorted."""
        raise NotImplementedError

    def _intersect_edges(self, other: EhatGraph[NodeT_co, EdgeT_co]) -> OrderedSet[EdgeT_co]:
        return self.edges.intersection(other.edges)

    @abstractmethod
    def intersection(self, other: Self) -> Self:  # noqa: D102
        raise NotImplementedError()

    @abstractmethod
    def inverse(self) -> Self:  # noqa: D102
        raise NotImplementedError()

    def as_dot_graph(self, include_graphical_attributes: bool) -> DotGraphAttributeSet:
        """Return the attributes that should be used when creating a representation of this graph in DOT.

        Note that this does not contain the nodes and edges.
        """
        return DotGraphAttributeSet.create(
            name=self.__class__.__name__,
        )

    @property
    @abstractmethod
    def graph_id(self) -> EhatGraphId:
        """Return a graph ID.

        This ID will be used for caching cases.
        """
        raise NotImplementedError()
