from __future__ import annotations

import itertools
import logging
from abc import ABC
from dataclasses import dataclass
from typing import DefaultDict, Generic, Iterable, TypeVar

from ehat_semantics.toolkit.collections.ordered_set import FrozenOrderedSet, MutableOrderedSet, OrderedSet
from ehat_semantics.toolkit.ehat_graph.ehat_graph import (
    EdgeT,
    EhatGraph,
    EhatGraphNode,
    NodeT,
)
from ehat_semantics.toolkit.ehat_graph.graph_id import EhatGraphId, SequentialGraphId
from ehat_semantics.toolkit.ehat_graph.graph_labeling import EhatGraphLabel
from ehat_semantics.toolkit.syntactic_sugar import ehat_flatten
from typing_extensions import override

logger = logging.getLogger(__name__)

MutableGraphT = TypeVar("MutableGraphT", bound="MutableGraph")


@dataclass
class MutableGraph(Generic[NodeT, EdgeT], EhatGraph[NodeT, EdgeT], ABC):
    """Base class for mutable graphs.

    The graph ID is changed to a new value whenever this changes for easier cache management.
    """

    _graph_id: EhatGraphId
    _nodes: MutableOrderedSet[NodeT]
    _edges: MutableOrderedSet[EdgeT]

    _label_to_nodes: DefaultDict[EhatGraphLabel, MutableOrderedSet[NodeT]]
    _tail_node_to_edges: DefaultDict[EhatGraphNode, MutableOrderedSet[EdgeT]]
    _head_node_to_edges: DefaultDict[EhatGraphNode, MutableOrderedSet[EdgeT]]
    _label_to_edges: DefaultDict[EhatGraphLabel, MutableOrderedSet[EdgeT]]

    _node_to_predecessor_nodes: DefaultDict[EhatGraphNode, MutableOrderedSet[NodeT]]
    _node_to_successor_nodes: DefaultDict[EhatGraphNode, MutableOrderedSet[NodeT]]

    def add_node(self, node: NodeT) -> None:  # noqa: D102
        self.add_nodes((node,))

    def add_nodes(self, nodes: Iterable[NodeT]) -> None:  # noqa: D102
        self._nodes.update(nodes)
        for node in nodes:
            for node_label in node.labels:
                self._label_to_nodes[node_label].add(node)
        self._graph_id = SequentialGraphId.create()

    def add_edge(self, edge: EdgeT) -> None:  # noqa: D102
        self.add_edges((edge,))

    def add_edges(self, edges: Iterable[EdgeT]) -> None:  # noqa: D102
        edges_tuple = tuple(edges)

        nodes_to_add: MutableOrderedSet[NodeT] = MutableOrderedSet()
        nodes_to_add.update(itertools.chain.from_iterable(((edge.tail_node, edge.head_node) for edge in edges_tuple)))
        nodes_to_add.difference_update(self.nodes)
        self.add_nodes(nodes_to_add)

        for edge in edges_tuple:
            tail_node = edge.tail_node
            head_node = edge.head_node

            self._tail_node_to_edges[tail_node].add(edge)
            self._head_node_to_edges[head_node].add(edge)
            self._node_to_successor_nodes[tail_node].add(head_node)
            self._node_to_predecessor_nodes[head_node].add(tail_node)

        self._edges.update(edges_tuple)
        self._graph_id = SequentialGraphId.create()

    def update(self, other: EhatGraph[NodeT, EdgeT]) -> None:
        """Add the nodes and edges to this graph."""
        self.add_nodes(other.nodes)
        self.add_edges(other.edges)
        self._graph_id = SequentialGraphId.create()

    @override
    @property
    def nodes(self) -> OrderedSet[NodeT]:  # noqa: D102
        return self._nodes

    @override
    def nodes_with_labels(self, *graph_labels: EhatGraphLabel) -> OrderedSet[NodeT]:
        return FrozenOrderedSet(ehat_flatten(self._label_to_nodes[label] for label in graph_labels))

    @override
    @property
    def edges(self) -> OrderedSet[EdgeT]:
        return self._edges

    @override
    def edges_with_tail_node(self, tail_node: EhatGraphNode) -> OrderedSet[EdgeT]:
        return self._tail_node_to_edges[tail_node]

    @override
    def edges_with_head_node(self, head_node: EhatGraphNode) -> OrderedSet[EdgeT]:
        return self._head_node_to_edges[head_node]

    @override
    def successors(self, node: EhatGraphNode) -> OrderedSet[NodeT]:
        return self._node_to_successor_nodes[node]

    @override
    def predecessors(self, node: EhatGraphNode) -> OrderedSet[NodeT]:
        return self._node_to_predecessor_nodes[node]

    @override
    @property
    def graph_id(self) -> EhatGraphId:
        return self._graph_id
