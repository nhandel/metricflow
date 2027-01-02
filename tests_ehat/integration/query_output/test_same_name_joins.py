from __future__ import annotations

import logging
from typing import Optional, Tuple

import pytest

from ehat.engine.ehat_engine import EhatQueryRequest
from ehat.sql.optimizer.optimization_levels import SqlOptimizationLevel
from ehat_semantic_interfaces.implementations.elements.dimension import PydanticDimension
from ehat_semantic_interfaces.implementations.elements.entity import PydanticEntity
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.type_enums import DimensionType, EntityType
from tests_ehat.fixtures.manifest_fixtures import EhatEngineTestFixture
from tests_ehat.integration.conftest import IntegrationTestHelpers

logger = logging.getLogger(__name__)

_COMPANY = "MD Vacation Rentals LLC"


def _add_elements(
    manifest: PydanticSemanticManifest,
    model_name: str,
    entities: Tuple[PydanticEntity, ...] = (),
    dimensions: Tuple[PydanticDimension, ...] = (),
) -> None:
    model = next(model for model in manifest.semantic_models if model.name == model_name)
    model.entities = tuple(model.entities) + entities
    model.dimensions = tuple(model.dimensions) + dimensions


def _check_rows(
    manifest: PydanticSemanticManifest,
    it_helpers: IntegrationTestHelpers,
    metric_name: str,
    group_by_names: Tuple[str, ...],
    expected_rows: Tuple[Tuple[Optional[str | int], ...], ...],
) -> None:
    engine = EhatEngineTestFixture.from_parameters(it_helpers.sql_client, manifest).ehat_engine
    for level in (SqlOptimizationLevel.O0, SqlOptimizationLevel.O5):
        result = engine.query(
            EhatQueryRequest.create(
                metric_names=(metric_name,), group_by_names=group_by_names, sql_optimization_level=level
            )
        ).result_df
        if result is None or sorted(result.rows, key=str) != sorted(expected_rows, key=str):
            pytest.fail(f"With {level}, expected {expected_rows}, got {result and result.rows}")


@pytest.mark.duckdb_only
@pytest.mark.parametrize(
    "group_by_name, expected_rows",
    (
        ("user__company__home_state_latest", ((_COMPANY, 3), (None, 6))),
        # The names of the first table's own elements are shorter. This one should stay the same.
        ("user__home_state_latest", (("CA", 6), ("WA", 3))),
    ),
)
def test_same_dimension_name_in_both_joined_tables(
    simple_semantic_manifest: PydanticSemanticManifest,
    it_helpers: IntegrationTestHelpers,
    group_by_name: str,
    expected_rows: Tuple[Tuple[Optional[str | int], ...], ...],
) -> None:
    """`user__company__home_state_latest` is a column of `companies`, not the one with the same name in `users_latest`."""
    manifest = simple_semantic_manifest.copy(deep=True)
    _add_elements(
        manifest,
        "users_latest",
        entities=(
            PydanticEntity(
                name="company",
                type=EntityType.UNIQUE,
                expr="CASE WHEN user_id = 'u1612112' THEN 'cpid_0' ELSE user_id END",
            ),
        ),
    )
    _add_elements(
        manifest,
        "companies",
        dimensions=(PydanticDimension(name="home_state_latest", type=DimensionType.CATEGORICAL, expr="company_name"),),
    )
    # Without this, `companies` could be joined by `user` as well.
    companies = next(model for model in manifest.semantic_models if model.name == "companies")
    companies.entities = tuple(entity for entity in companies.entities if entity.name == "company")

    _check_rows(manifest, it_helpers, "views", (group_by_name,), expected_rows)


@pytest.mark.duckdb_only
def test_same_dimension_name_in_first_and_third_table(
    simple_semantic_manifest: PydanticSemanticManifest, it_helpers: IntegrationTestHelpers
) -> None:
    """Both `companies` and `company_details` are joined by the company, and only the second one has the state.

    `users_latest` has a company and a state as well, so joined to `companies` it also seems to have the state of a company.
    """
    manifest = simple_semantic_manifest.copy(deep=True)
    _add_elements(
        manifest,
        "users_latest",
        entities=(
            PydanticEntity(
                name="company",
                type=EntityType.UNIQUE,
                expr="CASE WHEN user_id = 'u1612112' THEN 'cpid_0' ELSE user_id END",
            ),
        ),
    )
    companies = next(model for model in manifest.semantic_models if model.name == "companies")
    companies.entities = tuple(entity for entity in companies.entities if entity.name == "company")
    company_details = companies.copy(deep=True)
    company_details.name = "company_details"
    company_details.dimensions = [
        PydanticDimension(name="home_state_latest", type=DimensionType.CATEGORICAL, expr="'NV'")
    ]
    manifest.semantic_models = [*manifest.semantic_models, company_details]

    _check_rows(
        manifest,
        it_helpers,
        "views",
        ("user__company__company_name", "user__company__home_state_latest"),
        ((_COMPANY, "NV", 3), (None, None, 6)),
    )


@pytest.mark.duckdb_only
def test_same_table_joined_by_different_entities(
    simple_semantic_manifest: PydanticSemanticManifest, it_helpers: IntegrationTestHelpers
) -> None:
    """`users_ds_source` is joined by `user`, and by `verification` through the listing.

    The listing's table then has the `user` of that other join as well, but it's not a key to look up a user's state.
    """
    manifest = simple_semantic_manifest.copy(deep=True)
    _add_elements(
        manifest,
        "users_ds_source",
        entities=(PydanticEntity(name="verification", type=EntityType.UNIQUE, expr="user_id"),),
    )
    _add_elements(
        manifest,
        "lux_listing_mapping",
        entities=(PydanticEntity(name="verification", type=EntityType.FOREIGN, expr="'u1612112'"),),
        dimensions=(PydanticDimension(name="home_state", type=DimensionType.CATEGORICAL, expr="'wrong'"),),
    )

    _check_rows(
        manifest,
        it_helpers,
        "views",
        ("listing__verification__home_state", "user__home_state"),
        (("CA", "CA", 2), ("WA", "CA", 2), ("WA", "WA", 2), (None, "CA", 3)),
    )


@pytest.mark.duckdb_only
@pytest.mark.parametrize(
    "group_by_name, expected_rows",
    (
        ("verification__user__home_state_latest", (("CA", 1), ("WA", 1), (None, 2))),
        ("user__verification__home_state", (("CA", 2), ("WA", 2))),
    ),
)
def test_same_entity_in_metric_table_and_joined_table(
    simple_semantic_manifest: PydanticSemanticManifest,
    it_helpers: IntegrationTestHelpers,
    group_by_name: str,
    expected_rows: Tuple[Tuple[Optional[str | int], ...], ...],
) -> None:
    """The `verification` entity leads to `users_ds_source`, not back to `id_verifications`, the table of the metric."""
    manifest = simple_semantic_manifest.copy(deep=True)
    _add_elements(
        manifest,
        "users_ds_source",
        entities=(
            PydanticEntity(
                name="verification",
                type=EntityType.UNIQUE,
                # The other way around from `id_verifications`, to tell the two tables apart.
                expr="CASE user_id WHEN 'u1612112' THEN 'v0000001' WHEN 'u0004114' THEN 'v0000002' END",
            ),
        ),
    )
    _add_elements(
        manifest,
        "users_latest",
        entities=(PydanticEntity(name="verification", type=EntityType.FOREIGN, expr="'v0000001'"),),
    )
    _add_elements(
        manifest,
        "id_verifications",
        dimensions=(PydanticDimension(name="home_state", type=DimensionType.CATEGORICAL, expr="'wrong'"),),
    )

    _check_rows(manifest, it_helpers, "identity_verifications", (group_by_name,), expected_rows)
