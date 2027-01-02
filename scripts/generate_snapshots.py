"""Script to help generate test snapshots for all supported engines.

Credentials are stored as a JSON string in an environment variable, with one entry per engine you run:

export EHAT_TEST_ENGINE_CREDENTIAL_SETS=$(cat <<EOF
{
    "postgres": {
        "engine_url": "postgresql://...",
        "engine_password": "..."
    }
}
EOF
)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import subprocess
from dataclasses import dataclass
from typing import Final, Optional, Sequence, cast

logger = logging.getLogger(__name__)


EHAT_TEST_DIRECTORY = "tests_ehat"
EHAT_SEMANTICS_TEST_DIRECTORY = "tests_ehat_semantics"

DUCKDB_ENGINE_NAME: Final[str] = "duckdb"

# Maps the engine name in the credentials JSON to the `hatch` environment name.
ENGINE_NAME_TO_HATCH_ENVIRONMENT_NAME: Final[dict[str, str]] = {
    DUCKDB_ENGINE_NAME: "dev-env",
    "redshift": "redshift-env",
    "snowflake": "snowflake-env",
    "bigquery": "bigquery-env",
    "databricks": "databricks-env",
    "postgres": "postgres-env",
    "clickhouse": "clickhouse-env",
}

ENGINES_WITH_PERSISTENT_SOURCE_SCHEMAS: Final[frozenset[str]] = frozenset(
    ("redshift", "snowflake", "bigquery", "databricks")
)

# Tests that generate SQL engine snapshots have this `pytest` marker set.
SQL_ENGINE_SNAPSHOT_MARKER_NAME = "sql_engine_snapshot"


@dataclass(frozen=True)
class EhatTestCredentialSet:  # noqa: D101
    engine_url: Optional[str]
    engine_password: Optional[str]


@dataclass(frozen=True)
class EhatEngineConfiguration:  # noqa: D101
    engine: str
    hatch_environment: str
    credential_set: EhatTestCredentialSet


@dataclass(frozen=True)
class GenerateSnapshotsConfig:  # noqa: D101
    engine: Optional[str]


def _parse_args(argv: Optional[Sequence[str]] = None) -> GenerateSnapshotsConfig:
    parser = argparse.ArgumentParser(description="Generate test snapshots for supported SQL engines.")
    parser.add_argument(
        "--engine",
        choices=tuple(ENGINE_NAME_TO_HATCH_ENVIRONMENT_NAME),
        help="Generate snapshots for only the specified engine.",
    )
    args = parser.parse_args(argv)
    return GenerateSnapshotsConfig(engine=args.engine)


def _credential_set_from_json(credential_set_json: dict[str, object]) -> EhatTestCredentialSet:
    return EhatTestCredentialSet(
        engine_url=cast(Optional[str], credential_set_json.get("engine_url")),
        engine_password=cast(Optional[str], credential_set_json.get("engine_password")),
    )


def parse_credential_sets(
    credential_sets_json_str: str, selected_engine: Optional[str]
) -> Sequence[EhatEngineConfiguration]:
    """Parse the JSON credential config of the selected engine, or of every engine if none is selected."""
    credential_sets_json = cast(dict[str, dict[str, object]], json.loads(credential_sets_json_str))

    return tuple(
        EhatEngineConfiguration(
            engine=engine,
            hatch_environment=hatch_environment,
            credential_set=_credential_set_from_json(credential_sets_json[engine]),
        )
        for engine, hatch_environment in ENGINE_NAME_TO_HATCH_ENVIRONMENT_NAME.items()
        if selected_engine is None or engine == selected_engine
    )


def run_hatch_command(hatch_environment: str, command: Sequence[str]) -> None:
    """Run a command inside the given `hatch` environment."""
    if len(command) == 0:
        raise ValueError(f"Command cannot be empty: {command!r}")

    complete_command = ["hatch", "-v", "run", f"{hatch_environment}:{command[0]}"]
    complete_command.extend(command[1:])
    logger.info(f"Running command: {shlex.join(complete_command)}")
    subprocess.run(complete_command, check=True)


def set_engine_env_variables(test_configuration: EhatEngineConfiguration) -> None:
    """Set connection env variables dynamically for the engine being used.

    Requires EHAT_TEST_ENGINE_CREDENTIALS env variable to be set with creds for all engines.
    """
    if test_configuration.credential_set.engine_url is None:
        if "EHAT_SQL_ENGINE_URL" in os.environ:
            del os.environ["EHAT_SQL_ENGINE_URL"]
    else:
        os.environ["EHAT_SQL_ENGINE_URL"] = test_configuration.credential_set.engine_url

    if test_configuration.credential_set.engine_password is None:
        if "EHAT_SQL_ENGINE_PASSWORD" in os.environ:
            del os.environ["EHAT_SQL_ENGINE_PASSWORD"]
    else:
        os.environ["EHAT_SQL_ENGINE_PASSWORD"] = test_configuration.credential_set.engine_password


def run_tests(test_configuration: EhatEngineConfiguration) -> None:  # noqa: D103
    set_engine_env_variables(test_configuration)

    if test_configuration.engine == DUCKDB_ENGINE_NAME:
        # DuckDB is fast, so generate all snapshots, including the engine-agnostic ones
        run_hatch_command(
            hatch_environment=test_configuration.hatch_environment,
            command=(
                "pytest",
                "-x",
                "-vv",
                "-n",
                "4",
                "--overwrite-snapshots",
                "-k",
                "not itest",
                EHAT_TEST_DIRECTORY,
            ),
        )

        # Run snapshots changes for ehat-semantics
        # these are not dialect specific, so only need to run once
        run_hatch_command(
            hatch_environment=test_configuration.hatch_environment,
            command=(
                "pytest",
                "-x",
                "-vv",
                "-n",
                "4",
                "--overwrite-snapshots",
                EHAT_SEMANTICS_TEST_DIRECTORY,
            ),
        )
    elif test_configuration.engine in ENGINE_NAME_TO_HATCH_ENVIRONMENT_NAME:
        command = [
            "pytest",
            "-x",
            "-vv",
            "-n",
            "4",
            "--overwrite-snapshots",
        ]
        if test_configuration.engine in ENGINES_WITH_PERSISTENT_SOURCE_SCHEMAS:
            command.append("--use-persistent-source-schema")
        command.extend(
            [
                "-m",
                SQL_ENGINE_SNAPSHOT_MARKER_NAME,
                EHAT_TEST_DIRECTORY,
            ]
        )
        run_hatch_command(hatch_environment=test_configuration.hatch_environment, command=command)
    else:
        raise ValueError(f"Unsupported engine: {test_configuration.engine}")


def setup_logging() -> None:
    """Set up logging for the script."""
    dev_format = "%(asctime)s %(levelname)s %(filename)s:%(lineno)d [%(threadName)s] - %(message)s"
    logging.basicConfig(level=logging.INFO, format=dev_format)


def load_engine_configs(selected_engine: Optional[str]) -> Sequence[EhatEngineConfiguration]:
    """Load test credential sets from the environment."""
    credential_sets_json_str = os.environ.get("EHAT_TEST_ENGINE_CREDENTIAL_SETS")
    if credential_sets_json_str is None:
        raise ValueError(
            f"Environment variable: EHAT_TEST_ENGINE_CREDENTIAL_SETS has not been set. Please see the comment in "
            f"{__file__} for details on how to set it."
        )

    return parse_credential_sets(credential_sets_json_str, selected_engine)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Generate snapshots for all engines, or for the requested engine."""
    args = _parse_args(argv)
    setup_logging()
    engine_configs = load_engine_configs(args.engine)
    logger.info(f"Running tests in {EHAT_TEST_DIRECTORY} with the marker {SQL_ENGINE_SNAPSHOT_MARKER_NAME}")
    for engine_config in engine_configs:
        logger.info(f"Running tests for {engine_config.engine} with URL: {engine_config.credential_set.engine_url}")
        run_tests(engine_config)


if __name__ == "__main__":
    main()
