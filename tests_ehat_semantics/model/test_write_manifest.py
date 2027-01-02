"""A manifest that ehat writes can be loaded again, also after the transformations, which add fields."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

import pytest
from ehat_semantics.test_helpers import semantic_manifest_yamls

from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.parsing.dir_to_model import parse_directory_of_yaml_files_to_semantic_manifest
from ehat_semantic_interfaces.transformations.semantic_manifest_transformer import PydanticSemanticManifestTransformer
from ehat_semantic_interfaces.validations.semantic_manifest_validator import SemanticManifestValidator

logger = logging.getLogger(__name__)

# The first one has errors in it, and the second one only has the project configuration for the others.
_SKIPPED_NAMES = {"config_linter_manifest", "shared"}
_DIRECTORIES = tuple(
    path.parent
    for path in sorted(Path(semantic_manifest_yamls.__path__[0]).glob("*/__init__.py"))
    if path.parent.name not in _SKIPPED_NAMES
)


def test_directories() -> None:  # noqa: D103
    assert len(_DIRECTORIES) > 10


@pytest.mark.parametrize("is_transformed", (False, True))
@pytest.mark.parametrize("directory", _DIRECTORIES, ids=lambda path: path.name)
def test_write_and_load(directory: Path, is_transformed: bool, template_mapping: Dict[str, str]) -> None:  # noqa: D103
    manifest = parse_directory_of_yaml_files_to_semantic_manifest(
        str(directory), template_mapping=template_mapping, apply_transformations=is_transformed
    ).semantic_manifest
    loaded_manifest = PydanticSemanticManifest.parse_raw(manifest.json())
    assert loaded_manifest == manifest

    if is_transformed:
        validator = SemanticManifestValidator[PydanticSemanticManifest]()
        assert validator.validate_semantic_manifest(loaded_manifest).errors == ()
        # Loading it transforms it again.
        assert PydanticSemanticManifestTransformer.transform(loaded_manifest) == manifest
