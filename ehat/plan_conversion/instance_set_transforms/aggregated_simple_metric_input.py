from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from ehat_semantics.errors.error_classes import InvalidManifestException
from ehat_semantics.instances import InstanceSet, InstanceSetTransform, SimpleMetricInputInstance
from ehat_semantics.model.semantics.simple_metric_input import SimpleMetricInput
from ehat_semantics.semantic_graph.lookups.manifest_object_lookup import ManifestObjectLookup
from ehat_semantics.specs.column_assoc import ColumnAssociationResolver
from ehat_semantics.specs.simple_metric_input_spec import SimpleMetricInputSpec
from ehat_semantics.sql.sql_exprs import (
    SqlColumnReference,
    SqlColumnReferenceExpression,
    SqlExpressionNode,
    SqlFunctionExpression,
    SqlPercentileExpressionArgument,
    SqlWindowFunction,
    SqlWindowFunctionExpression,
    SqlWindowOrderByArgument,
)
from ehat_semantics.toolkit.ehat_logging.lazy_formattable import LazyFormat

from ehat.plan_conversion.instance_set_transforms.select_columns import CreateSelectColumnsForInstances
from ehat.plan_conversion.select_column_gen import SelectColumnSet
from ehat.sql.sql_plan import SqlSelectColumn
from ehat_semantic_interfaces.type_enums import AggregationType


def create_aggregation_expression(
    simple_metric_input: SimpleMetricInput, argument: SqlExpressionNode
) -> SqlFunctionExpression:
    """Return the expression that aggregates the argument as the simple metric says, e.g. `SUM(argument)`."""
    aggregation_type = simple_metric_input.agg
    if aggregation_type is not AggregationType.PERCENTILE:
        return SqlFunctionExpression.build_expression_for_non_percentile_aggregation(
            aggregation_type=aggregation_type,
            sql_column_expression=argument,
        )

    agg_params = simple_metric_input.agg_params
    if agg_params is None or agg_params.percentile is None:
        raise InvalidManifestException(
            LazyFormat(
                "Percentile value not set for a simple metric configured with a percentile aggregation."
                " This indicates an error in the manifest and should have been caught in validation.",
                simple_metric_name=simple_metric_input.name,
            )
        )
    return SqlFunctionExpression.build_expression_for_percentile_aggregation(
        percentile_args=SqlPercentileExpressionArgument.create(
            percentile=agg_params.percentile,
            approximate=agg_params.use_approximate_percentile,
            discrete=agg_params.use_discrete_percentile,
        ),
        sql_column_expression=argument,
    )


@dataclass(frozen=True)
class CreateAggregatedSimpleMetricInputsResult:
    """Result class for `CreateAggregatedSimpleMetricInputsTransform`."""

    # Columns that should be in the `SELECT` clause.
    select_column_set: SelectColumnSet
    # Columns that should be in the `GROUP BY` clause.
    group_by_column_set: SelectColumnSet


class CreateAggregatedSimpleMetricInputsTransform(InstanceSetTransform[CreateAggregatedSimpleMetricInputsResult]):
    """Create select columns of the form "fct_bookings.bookings AS bookings" for all the instances.

    However, for simple-metric-input columns, convert them into expressions like
    "SUM(fct_bookings.bookings) AS bookings" so that the resulting expressions can be used for aggregations.

    Also add an output alias that conforms to the alias
    """

    def __init__(  # noqa: D107
        self,
        table_alias: str,
        column_resolver: ColumnAssociationResolver,
        manifest_object_lookup: ManifestObjectLookup,
    ) -> None:
        self._table_alias = table_alias
        self._column_resolver = column_resolver
        self._manifest_object_lookup = manifest_object_lookup
        self._create_select_column_transform = CreateSelectColumnsForInstances(
            table_alias=table_alias,
            column_resolver=column_resolver,
        )

    def _make_sql_column_expression_for_aggregation(
        self, instances: Tuple[SimpleMetricInputInstance, ...]
    ) -> SelectColumnSet:
        output_columns: List[SqlSelectColumn] = []
        for instance in instances:
            output_columns.append(
                self._make_aggregation_sql_column_expression(instance=instance, output_spec=instance.spec)
            )

        return SelectColumnSet.create(simple_metric_input_columns=output_columns)

    def _make_aggregation_sql_column_expression(
        self, instance: SimpleMetricInputInstance, output_spec: SimpleMetricInputSpec
    ) -> SqlSelectColumn:
        """Convert one simple-metric input instance into a SQL column."""
        # Get the column name of the simple-metric input in the table that we're reading from
        column_name_in_table = instance.associated_column.column_name

        # Create an expression that will aggregate the given simple-metric input.
        simple_metric_input = self._manifest_object_lookup.simple_metric_name_to_input[instance.spec.element_name]

        read_expression = SqlColumnReferenceExpression.create(
            SqlColumnReference(self._table_alias, column_name_in_table)
        )

        # Get the output column name for the simple-metric input.

        aggregated_column_association = self._column_resolver.resolve_spec(output_spec)
        aggregated_column_name = aggregated_column_association.column_name

        return SqlSelectColumn(
            expr=(
                self._create_expression_for_one_row(simple_metric_input, read_expression)
                if simple_metric_input.agg.uses_one_row
                else create_aggregation_expression(simple_metric_input, read_expression)
            ),
            column_alias=aggregated_column_name,
        )

    def _create_expression_for_one_row(
        self, simple_metric_input: SimpleMetricInput, argument: SqlExpressionNode
    ) -> SqlFunctionExpression:
        """Return the value in the row that `order_by` chooses. See `WindowBeforeAggregationSqlBuilder`."""
        if simple_metric_input.order_by is None or simple_metric_input.row_key is None:
            raise InvalidManifestException(
                LazyFormat(
                    "`min_by` and `max_by` need an `order_by` and a key, which should have been an error in the validation.",
                    simple_metric_name=simple_metric_input.name,
                )
            )
        order_expr, key_expr = (
            SqlColumnReferenceExpression.from_column_reference(
                self._table_alias, self._column_resolver.resolve_spec(column.spec).column_name
            )
            for column in (simple_metric_input.order_by, simple_metric_input.row_key)
        )
        return SqlWindowFunctionExpression.create(
            sql_function=SqlWindowFunction.FIRST_VALUE,
            sql_function_args=(argument,),
            order_by_args=SqlWindowOrderByArgument.create_for_one_row(simple_metric_input.agg, order_expr, key_expr),
        )

    def transform(self, instance_set: InstanceSet) -> CreateAggregatedSimpleMetricInputsResult:  # noqa: D102
        instance_set_without_simple_metric_inputs = instance_set.without_simple_metric_inputs()
        column_set_without_simple_metric_inputs = self._create_select_column_transform.transform(
            instance_set_without_simple_metric_inputs
        ).select_column_set
        group_by_column_set = self._create_select_column_transform.transform(
            instance_set_without_simple_metric_inputs
        ).select_column_set
        simple_metric_input_column_set = self._make_sql_column_expression_for_aggregation(
            instance_set.simple_metric_input_instances
        )

        return CreateAggregatedSimpleMetricInputsResult(
            select_column_set=column_set_without_simple_metric_inputs.merge(simple_metric_input_column_set),
            group_by_column_set=group_by_column_set,
        )
