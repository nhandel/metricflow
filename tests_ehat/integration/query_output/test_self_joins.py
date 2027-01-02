"""Tests joins of a semantic model to itself, e.g. from an employee to the manager, who is also an employee."""
from __future__ import annotations

import datetime
import logging
import textwrap
from typing import Optional, Sequence, Tuple

import pytest
from _pytest.fixtures import FixtureRequest
from ehat_semantics.errors.error_classes import InvalidQueryException
from ehat_semantics.test_helpers.config_helpers import EhatTestConfiguration

from ehat.engine.ehat_engine import EhatEngine, EhatQueryRequest, OutputColumnOrderMode
from ehat.protocols.sql_client import SqlClient
from ehat.sql.optimizer.optimization_levels import SqlOptimizationLevel
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.parsing.dir_to_model import parse_yaml_files_to_validation_ready_semantic_manifest
from ehat_semantic_interfaces.parsing.objects import YamlConfigFile
from ehat_semantic_interfaces.validations.semantic_manifest_validator import SemanticManifestValidator
from tests_ehat.fixtures.manifest_fixtures import EhatEngineTestFixture
from tests_ehat.snapshot_utils import assert_sql_snapshot_equal

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.duckdb_only

# Cy manages Ann and Bob, and Ann manages Dee. Cy has no manager, and the manager of Eve isn't in the table. The regions
# of an employee and the manager are only the same for Ann. Cy was hired before everyone else.
_TABLES = {
    "employees": """
        (employee_id, full_name, region, hired, salary, manager_id, mentor_id, department_id) AS (VALUES
            ('e1', 'Ann', 'US', TIMESTAMP '2020-01-02', 1, 'e3', 'e2', 'd1'),
            ('e2', 'Bob', 'EU', TIMESTAMP '2020-01-02', 2, 'e3', 'e1', 'd1'),
            ('e3', 'Cy', 'US', TIMESTAMP '2020-01-01', 4, NULL, NULL, 'd2'),
            ('e4', 'Dee', 'EU', TIMESTAMP '2020-01-03', 8, 'e1', 'e3', 'd2'),
            ('e5', 'Eve', 'EU', TIMESTAMP '2020-01-03', 16, 'e9', 'e4', NULL))
    """,
    "departments": "(department_id, department_name, head_id) AS (VALUES ('d1', 'Sales', 'e1'), ('d2', 'Legal', 'e3'))",
    # The level and manager change from one day to the next.
    "employee_days": """
        (employee_id, ds, level, manager_id) AS (VALUES
            ('e1', TIMESTAMP '2020-01-01', 'junior', 'e2'), ('e2', TIMESTAMP '2020-01-01', 'lead', NULL),
            ('e1', TIMESTAMP '2020-01-02', 'principal', NULL), ('e2', TIMESTAMP '2020-01-02', 'senior', 'e1'))
    """,
    "deals": """
        (deal_id, ds, owner_id, approver_id, amount) AS (VALUES
            ('o1', TIMESTAMP '2020-01-05', 'e1', 'e3', 1),
            ('o2', TIMESTAMP '2020-01-05', 'e2', 'e1', 2),
            ('o3', TIMESTAMP '2020-01-06', 'e3', 'e1', 4),
            ('o4', TIMESTAMP '2020-01-06', 'e4', 'e1', 8),
            ('o5', TIMESTAMP '2020-01-06', NULL, 'e4', 16))
    """,
}

_YAML = """\
semantic_model:
  name: employees
  node_relation: {schema_name: $source_schema, alias: self_join_employees}
  defaults: {agg_time_dimension: hired}
  entities:
    - {name: employee, type: primary, expr: employee_id}
    - {name: employee, role: manager, type: foreign, expr: manager_id}
    - {name: employee, role: mentor, type: foreign, expr: mentor_id}
    - {name: department, type: foreign, expr: department_id}
  dimensions:
    - {name: full_name, type: categorical}
    - {name: region, type: categorical}
    - {name: hired, type: time, type_params: {time_granularity: day}}
  measures:
    - {name: headcount, agg: sum, expr: "1", create_metric: true}
    - {name: payroll, agg: sum, expr: salary, create_metric: true}
---
semantic_model:
  name: departments
  node_relation: {schema_name: $source_schema, alias: self_join_departments}
  entities:
    - {name: department, type: primary, expr: department_id}
    - {name: employee, role: head, type: foreign, expr: head_id}
  dimensions: [{name: department_name, type: categorical}]
---
semantic_model:
  name: deals
  node_relation: {schema_name: $source_schema, alias: self_join_deals}
  no_default_path_to: [department, head, manager, mentor]
  defaults: {agg_time_dimension: ds}
  entities:
    - {name: deal, type: primary, expr: deal_id}
    - {name: employee, type: foreign, expr: owner_id}
    - {name: employee, role: approver, type: foreign, expr: approver_id}
  dimensions: [{name: ds, type: time, type_params: {time_granularity: day}}]
  measures: [{name: deal_total, agg: sum, expr: amount, create_metric: true}]
---
semantic_model:
  name: employee_days
  node_relation: {schema_name: $source_schema, alias: self_join_employee_days}
  defaults: {agg_time_dimension: ds}
  entities:
    - {name: worker, type: primary, expr: employee_id}
    - {name: worker, role: supervisor, type: foreign, expr: manager_id}
  dimensions:
    - {name: ds, type: time, type_params: {time_granularity: day}}
    - {name: ds_partitioned, type: time, is_partition: true, expr: ds, type_params: {time_granularity: day}}
    - {name: level, type: categorical}
  measures: [{name: worker_days, agg: sum, expr: "1", create_metric: true}]
---
metric:
  name: payroll_under_us_managers
  type: simple
  type_params: {measure: payroll}
  filter: "{{ Dimension('manager__region') }} = 'US'"
---
metric:
  name: running_payroll
  type: cumulative
  type_params: {measure: payroll}
---
metric:
  name: average_salary
  type: ratio
  type_params: {numerator: {name: payroll}, denominator: {name: headcount}}
---
project_configuration:
  time_spines:
    - node_relation: {schema_name: $source_schema, alias: mf_time_spine}
      primary_column: {name: ds, time_granularity: day}
"""


def _create_engine(sql_client: SqlClient, source_schema: str, yaml: str = _YAML) -> EhatEngine:
    manifest = parse_yaml_files_to_validation_ready_semantic_manifest(
        [YamlConfigFile(filepath="self_joins.yaml", contents=yaml.replace("$source_schema", source_schema))]
    ).semantic_manifest
    SemanticManifestValidator[PydanticSemanticManifest]().checked_validations(manifest)
    return EhatEngineTestFixture.from_parameters(sql_client, manifest).ehat_engine


@pytest.fixture(scope="module")
def self_join_engine(
    sql_client: SqlClient, create_source_tables: bool, ehat_test_configuration: EhatTestConfiguration
) -> EhatEngine:
    """An engine for the semantic models above."""
    source_schema = ehat_test_configuration.ehat_source_schema
    for table_name, rows in _TABLES.items():
        table = f"{source_schema}.self_join_{table_name}"
        sql_client.execute(f"DROP TABLE IF EXISTS {table}")
        sql_client.execute(
            f"CREATE TABLE {table} AS WITH source_rows {textwrap.dedent(rows).strip()} SELECT * FROM source_rows"
        )
    return _create_engine(sql_client, source_schema)


_Row = Tuple[Optional[str | int | float], ...]


def _check_rows(
    engine: EhatEngine,
    metric_names: Sequence[str],
    group_by_names: Sequence[str],
    expected_rows: Sequence[_Row],
    where_constraints: Sequence[str] = (),
) -> None:
    for level in (SqlOptimizationLevel.O0, SqlOptimizationLevel.O5):
        result = engine.query(
            EhatQueryRequest.create(
                metric_names=metric_names,
                group_by_names=group_by_names,
                where_constraints=where_constraints,
                sql_optimization_level=level,
                output_column_order_mode=OutputColumnOrderMode.INPUT_ORDER,
            )
        ).result_df
        if result is None or sorted(result.rows, key=str) != sorted(expected_rows, key=str):
            pytest.fail(f"With {level}, expected {expected_rows}, got {result and result.rows}")


@pytest.mark.parametrize(
    "metric_names, group_by_names, expected_rows",
    (
        # Cy has no manager, and the manager of Eve isn't in the table.
        pytest.param(("payroll",), ("manager__full_name",), (("Cy", 3), ("Ann", 8), (None, 20)), id="one_join"),
        pytest.param(
            ("payroll",),
            ("employee__full_name", "manager__full_name", "mentor__full_name"),
            (
                ("Ann", "Cy", "Bob", 1),
                ("Bob", "Cy", "Ann", 2),
                ("Cy", None, None, 4),
                ("Dee", "Ann", "Cy", 8),
                ("Eve", None, "Dee", 16),
            ),
            id="same_dimension_for_all",
        ),
        pytest.param(
            ("deal_total",),
            ("employee__manager__full_name",),
            (("Cy", 3), ("Ann", 8), (None, 20)),
            id="second_of_two_joins",
        ),
        pytest.param(
            ("deal_total",),
            ("approver__full_name", "approver__manager__full_name", "approver__manager"),
            (("Cy", None, None, 1), ("Ann", "Cy", "e3", 14), ("Dee", "Ann", "e1", 16)),
            id="through_another_role",
        ),
        pytest.param(
            ("payroll",),
            ("manager__mentor__full_name",),
            (("Bob", 8), (None, 23)),
            id="two_self_joins",
        ),
        pytest.param(
            ("payroll",),
            ("manager__department__department_name",),
            (("Legal", 3), ("Sales", 8), (None, 20)),
            id="first_of_two_joins",
        ),
        # The department is between the employee and the head, who is also an employee.
        pytest.param(
            ("payroll",),
            ("department__head__full_name",),
            (("Ann", 3), ("Cy", 12), (None, 16)),
            id="through_another_table",
        ),
        # From a deal, that's three joins, and the last one is to the table of the first one.
        pytest.param(
            ("deal_total",),
            ("employee__department__head__full_name",),
            (("Ann", 3), ("Cy", 12), (None, 16)),
            id="three_joins",
        ),
        pytest.param(
            ("headcount", "deal_total"),
            ("employee__region",),
            (("US", 2, 5), ("EU", 3, 10), (None, None, 16)),
            id="without_self_join",
        ),
        pytest.param(
            ("average_salary", "payroll_under_us_managers"),
            ("manager__full_name",),
            (("Cy", 1.5, 3), ("Ann", 8, 8), (None, 10, None)),
            id="ratio_and_filtered_metric",
        ),
        # Each row is joined to the one of the supervisor for the same day.
        pytest.param(
            ("worker_days",),
            ("worker__level", "supervisor__level"),
            (("junior", "lead", 1), ("lead", None, 1), ("principal", None, 1), ("senior", "principal", 1)),
            id="partitions",
        ),
        pytest.param(("running_payroll",), ("manager__region",), (("US", 11), (None, 20)), id="cumulative_metric"),
    ),
)
def test_group_by(  # noqa: D103
    self_join_engine: EhatEngine,
    metric_names: Sequence[str],
    group_by_names: Sequence[str],
    expected_rows: Sequence[_Row],
) -> None:
    _check_rows(self_join_engine, metric_names, group_by_names, expected_rows)


@pytest.mark.parametrize(
    "metric_name, group_by_name, where_constraint, expected_rows",
    (
        # A filter on the employees can't remove Cy from the managers.
        pytest.param(
            "payroll",
            "manager__full_name",
            "{{ Dimension('employee__region') }} = 'EU'",
            (("Cy", 2), ("Ann", 8), (None, 16)),
            id="employee",
        ),
        pytest.param(
            "payroll",
            "employee__full_name",
            "{{ Dimension('manager__region') }} = 'US'",
            (("Ann", 1), ("Bob", 2), ("Dee", 8)),
            id="manager",
        ),
        # Cy was hired before the others.
        pytest.param(
            "payroll",
            "manager__full_name",
            "{{ TimeDimension('metric_time', 'day') }} = '2020-01-02'",
            (("Cy", 3),),
            id="metric_time",
        ),
        pytest.param(
            "deal_total",
            "employee__manager__full_name",
            "{{ Dimension('employee__region') }} = 'EU'",
            (("Cy", 2), ("Ann", 8)),
            id="first_of_two_joins",
        ),
        pytest.param(
            "deal_total",
            "employee__full_name",
            "{{ Dimension('manager__region', entity_path=['employee']) }} = 'US'",
            (("Ann", 1), ("Bob", 2), ("Dee", 8)),
            id="second_of_two_joins",
        ),
        # Employees whose manager has another region.
        pytest.param(
            "payroll",
            "employee__full_name",
            "{{ Dimension('employee__region') }} != {{ Dimension('manager__region') }}",
            (("Bob", 2), ("Dee", 8)),
            id="both",
        ),
        # Employees with a manager who has more than 1 direct report.
        pytest.param(
            "payroll",
            "employee__full_name",
            "{{ Metric('headcount', group_by=['manager']) }} > 1",
            (("Ann", 1), ("Bob", 2)),
            id="metric_by_manager",
        ),
        # Bob is the mentor of 1 manager with 1 direct report. The result is joined to the employees by their own mentor, and
        # Bob is the mentor of Ann.
        pytest.param(
            "payroll",
            "employee__full_name",
            "{{ Metric('headcount', group_by=['manager__mentor']) }} = 1",
            (("Ann", 1),),
            id="metric_by_entity_after_self_join",
        ),
        # Similarly, 1 employee has a manager with a mentor in Sales, and Ann and Bob are in Sales.
        pytest.param(
            "payroll",
            "employee__full_name",
            "{{ Metric('headcount', group_by=['manager__mentor__department']) }} = 1",
            (("Ann", 1), ("Bob", 2)),
            id="metric_by_entity_after_two_self_joins",
        ),
        # From a deal, that's three joins. Only the deal of Dee has a mentor there, which is Bob, who is in Sales.
        pytest.param(
            "payroll",
            "employee__full_name",
            "{{ Metric('deal_total', group_by=['employee__manager__mentor__department']) }} > 1",
            (("Ann", 1), ("Bob", 2)),
            id="metric_by_entity_after_three_joins",
        ),
    ),
)
def test_filter(  # noqa: D103
    self_join_engine: EhatEngine,
    metric_name: str,
    group_by_name: str,
    where_constraint: str,
    expected_rows: Sequence[_Row],
) -> None:
    _check_rows(self_join_engine, (metric_name,), (group_by_name,), expected_rows, (where_constraint,))


@pytest.mark.sql_engine_snapshot
def test_rendered_sql(
    request: FixtureRequest,
    ehat_test_configuration: EhatTestConfiguration,
    sql_client: SqlClient,
) -> None:
    """Tests the SQL with a join to the employees, and then to the employees again for the manager."""
    # The IDs in the SQL depend on when the engine was created, so this can't use the one for all tests.
    engine = _create_engine(sql_client, ehat_test_configuration.ehat_source_schema)
    assert_sql_snapshot_equal(
        request=request,
        ehat_test_configuration=ehat_test_configuration,
        sql=engine.explain(
            EhatQueryRequest.create(metric_names=("deal_total",), group_by_names=("employee__manager__full_name",))
        ).sql_statement.sql,
        sql_engine=sql_client.sql_engine_type,
    )


def test_default_path_to_role(
    self_join_engine: EhatEngine, sql_client: SqlClient, ehat_test_configuration: EhatTestConfiguration
) -> None:
    """A deal has an owner and an approver, and both of those have a manager."""
    metric_names, group_by_names = ("deal_total",), ("manager__full_name",)
    with pytest.raises(InvalidQueryException) as exception_info:
        self_join_engine.query(EhatQueryRequest.create(metric_names=metric_names, group_by_names=group_by_names))
    for name in ("approver", "approver__mentor", "employee", "employee__mentor"):
        assert f"'{name}__manager__full_name'" in str(exception_info.value)

    yaml = _YAML.replace("[department, head, manager, mentor]", "[department, head, mentor]")
    for entity, expected_rows in (
        ("{name: employee, type: foreign, expr: owner_id", (("Cy", 3), ("Ann", 8), (None, 20))),
        ("{name: employee, role: approver, type: foreign, expr: approver_id", ((None, 1), ("Cy", 14), ("Ann", 16))),
    ):
        engine = _create_engine(
            sql_client,
            ehat_test_configuration.ehat_source_schema,
            yaml=yaml.replace(entity, f"{entity}, default_path_to: [manager]"),
        )
        _check_rows(engine, metric_names, group_by_names, expected_rows)


def test_time_range(self_join_engine: EhatEngine) -> None:
    """Tests that a time range is for the employees and not for the managers, as Cy was hired before it."""
    for level in (SqlOptimizationLevel.O0, SqlOptimizationLevel.O5):
        result = self_join_engine.query(
            EhatQueryRequest.create(
                metric_names=("payroll",),
                group_by_names=("manager__full_name",),
                time_constraint_start=datetime.datetime(2020, 1, 2),
                time_constraint_end=datetime.datetime(2020, 1, 2),
                sql_optimization_level=level,
            )
        ).result_df
        if result is None or tuple(result.rows) != (("Cy", 3),):
            pytest.fail(f"With {level}, got {result and result.rows}")


@pytest.mark.parametrize(
    "group_by_name, message",
    (
        pytest.param("manager__manager__full_name", "does not match any of the available", id="same_role_twice"),
        pytest.param("employee__manager__full_name", "'mentor__manager__full_name'", id="own_entity_first"),
    ),
)
def test_names_that_are_not_available(  # noqa: D103
    self_join_engine: EhatEngine, group_by_name: str, message: str
) -> None:
    with pytest.raises(InvalidQueryException, match=message):
        self_join_engine.query(EhatQueryRequest.create(metric_names=("payroll",), group_by_names=(group_by_name,)))
