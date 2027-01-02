from __future__ import annotations

import logging
from typing import Iterable, Optional, Type

from _pytest.fixtures import FixtureRequest
from ehat_semantics.semantic_graph.builder.subgraph_generator import (
    SemanticSubgraphGenerator,
)
from ehat_semantics.semantic_graph.lookups.manifest_object_lookup import ManifestObjectLookup
from ehat_semantics.semantic_graph.sg_interfaces import (
    MutableSemanticGraph,
)
from ehat_semantics.test_helpers.snapshot_helpers import SnapshotConfiguration

from ehat_semantic_interfaces.protocols import SemanticManifest
from tests_ehat_semantics.helpers.graph_helpers import assert_graph_snapshot_equal

logger = logging.getLogger(__name__)


def check_graph_build(
    request: FixtureRequest,
    ehat_test_configuration: SnapshotConfiguration,
    semantic_manifest: SemanticManifest,
    subgraph_generators: Iterable[Type[SemanticSubgraphGenerator]],
    expectation_description: Optional[str] = None,
) -> None:
    """Helper method to snapshot the result of subgraph generators."""
    manifest_object_lookup = ManifestObjectLookup(semantic_manifest)
    semantic_graph = MutableSemanticGraph.create()
    for generator in subgraph_generators:
        generator_instance = generator(manifest_object_lookup=manifest_object_lookup)
        semantic_graph.add_edges(generator_instance.generate_edges())

    assert_graph_snapshot_equal(
        request=request,
        snapshot_configuration=ehat_test_configuration,
        graph=semantic_graph,
        expectation_description=expectation_description,
    )
