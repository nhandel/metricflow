from __future__ import annotations

from importlib.metadata import version

from ehat_semantic_interfaces.implementations.semantic_manifest import (
    PydanticSemanticManifest,
)
from ehat_semantic_interfaces.implementations.semantic_version import (
    PydanticSemanticVersion,
)
from tests_ehat_semantic_interfaces.example_project_configuration import EXAMPLE_PROJECT_CONFIGURATION


def test_interfaces_version_matches() -> None:
    """Test that the interfaces_version property returns the installed version of ehat."""
    semantic_manifest = PydanticSemanticManifest(
        semantic_models=[],
        metrics=[],
        project_configuration=EXAMPLE_PROJECT_CONFIGURATION,
    )

    # get the actual installed version
    installed_version = version("ehat")
    assert semantic_manifest.project_configuration.dsi_package_version == PydanticSemanticVersion.create_from_string(
        installed_version
    )
