from __future__ import annotations

import logging
from typing import Callable, Optional

from _pytest.fixtures import FixtureRequest
from ehat_semantics.test_helpers.snapshot_helpers import (
    SnapshotConfiguration,
    assert_str_snapshot_equal,
)
from ehat_semantics.toolkit.ehat_graph.ehat_graph import EhatGraph
from ehat_semantics.toolkit.ehat_logging.pretty_print import ehat_pformat_dict

logger = logging.getLogger(__name__)


def assert_graph_snapshot_equal(
    request: FixtureRequest,
    snapshot_configuration: SnapshotConfiguration,
    graph: EhatGraph,
    snapshot_id: str = "result",
    expectation_description: Optional[str] = None,
    incomparable_strings_replacement_function: Optional[Callable[[str], str]] = None,
) -> None:
    """Generate / compare a snapshot of the graph in different formats."""
    sorted_graph = graph.as_sorted()
    assert_str_snapshot_equal(
        request=request,
        snapshot_configuration=snapshot_configuration,
        snapshot_str=ehat_pformat_dict(
            description=None,
            obj_dict={
                "pretty_format": sorted_graph.format(),
            },
        ),
        snapshot_id=snapshot_id,
        expectation_description=expectation_description,
        incomparable_strings_replacement_function=incomparable_strings_replacement_function,
    )
