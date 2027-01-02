from __future__ import annotations

from abc import abstractmethod
from enum import Enum
from typing import Protocol, Set

from ehat_semantics.sql.sql_bind_parameters import SqlBindParameterSet

from ehat.data_table.ehat_table import EhatDataTable
from ehat.protocols.sql_engine_features import SqlEngineFeatures
from ehat.sql.render.sql_plan_renderer import SqlPlanRenderer
from ehat_semantic_interfaces.enum_extension import assert_values_exhausted
from ehat_semantic_interfaces.type_enums.time_granularity import TimeGranularity


class SqlEngine(Enum):
    """Enumeration of supported SQL engines.

    Values are normalized engine names used for things like snapshot file locations.
    """

    BIGQUERY = "BigQuery"
    DUCKDB = "DuckDB"
    REDSHIFT = "Redshift"
    POSTGRES = "Postgres"
    SNOWFLAKE = "Snowflake"
    DATABRICKS = "Databricks"
    CLICKHOUSE = "ClickHouse"

    @property
    def unsupported_granularities(self) -> Set[TimeGranularity]:
        """Granularities that can't be used with this SqlEngine.

        We allow the smallest granularity the SqlEngine supports for its base TIMESTAMP type and all our required
        operations (e.g., DATE_TRUNC).
        """
        if self is SqlEngine.SNOWFLAKE:
            return set()
        elif self is SqlEngine.BIGQUERY:
            return {TimeGranularity.NANOSECOND}
        elif self is SqlEngine.DATABRICKS:
            return {TimeGranularity.NANOSECOND}
        elif self is SqlEngine.DUCKDB:
            return {TimeGranularity.NANOSECOND}
        elif self is SqlEngine.POSTGRES:
            return {TimeGranularity.NANOSECOND}
        elif self is SqlEngine.REDSHIFT:
            return {TimeGranularity.NANOSECOND}
        elif self is SqlEngine.CLICKHOUSE:
            return {TimeGranularity.NANOSECOND, TimeGranularity.MICROSECOND}
        else:
            assert_values_exhausted(self)

    @property
    def features(self) -> SqlEngineFeatures:
        """What this engine can do, and whether ehat's optimizers were tested on it."""
        if self is SqlEngine.BIGQUERY:
            return SqlEngineFeatures(
                has_tested_optimizers=True,
                use_column_alias_in_group_by=True,
                truncates_in_one_time_zone=True,
                can_merge_join_keys=True,
                # It can't partition by a FLOAT64.
                can_partition_by_any_type=False,
                has_percentile_for_group_by=False,
            )
        elif self is SqlEngine.CLICKHOUSE:
            return SqlEngineFeatures(has_tested_optimizers=True, has_ambiguous_alias_resolution=True)
        elif self is SqlEngine.DATABRICKS:
            # Tested on open-source Spark.
            return SqlEngineFeatures(
                has_tested_optimizers=True, truncates_in_one_time_zone=True, can_merge_join_keys=True
            )
        elif self is SqlEngine.DUCKDB or self is SqlEngine.POSTGRES:
            return SqlEngineFeatures(
                has_tested_optimizers=True, truncates_in_one_time_zone=True, can_merge_join_keys=True
            )
        elif self is SqlEngine.SNOWFLAKE:
            # A TIMESTAMP_TZ value has its own time zone.
            return SqlEngineFeatures(has_tested_optimizers=True)
        elif self is SqlEngine.REDSHIFT:
            # It's not documented in which time zone `DATE_TRUNC` cuts off a TIMESTAMPTZ value.
            return SqlEngineFeatures(
                has_tested_optimizers=True, can_merge_join_keys=True, can_mix_percentile_values=False
            )
        else:
            assert_values_exhausted(self)


class SqlClient(Protocol):
    """Base interface for SqlClient instances used inside ehat.

    This provides the methods needed to execute SQL queries against the relevant Data Warehouse configuration.
    """

    @property
    @abstractmethod
    def sql_engine_type(self) -> SqlEngine:
        """Enumerated value representing the underlying SqlEngine for this SqlClient instance."""
        raise NotImplementedError

    @property
    @abstractmethod
    def sql_plan_renderer(self) -> SqlPlanRenderer:
        """Dialect-specific SQL plan renderer used for converting ehat's query plan to executable SQL.

        This is bundled with the SqlClient partly as a convenenience for accessing a single instance of the renderer,
        and partly due to the close relationship between dialect and engine capabilities.
        """
        raise NotImplementedError

    @abstractmethod
    def query(
        self,
        stmt: str,
        sql_bind_parameter_set: SqlBindParameterSet = SqlBindParameterSet(),
    ) -> EhatDataTable:
        """Base query method, upon execution will run a query that returns a pandas DataTable."""
        raise NotImplementedError

    @abstractmethod
    def execute(
        self,
        stmt: str,
        sql_bind_parameter_set: SqlBindParameterSet = SqlBindParameterSet(),
    ) -> None:
        """Base execute method."""
        raise NotImplementedError

    @abstractmethod
    def dry_run(
        self,
        stmt: str,
        sql_bind_parameter_set: SqlBindParameterSet = SqlBindParameterSet(),
    ) -> None:
        """Base dry_run method."""
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Close the connections / engines used by this client."""
        raise NotImplementedError

    @abstractmethod
    def render_bind_parameter_key(self, bind_parameter_key: str) -> str:
        """Wrap the bind parameter key with syntax accepted by engine."""
        raise NotImplementedError
