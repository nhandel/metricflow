from __future__ import annotations

import datetime
import logging
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterable, Sequence, Set
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from ehat_semantics.dag.sequential_id import SequentialIdGenerator
from ehat_semantics.errors.error_classes import (
    EhatInternalError,
    InvalidQueryException,
    UnknownMetricError,
)
from ehat_semantics.filters.time_constraint import TimeRangeConstraint
from ehat_semantics.model.linkable_element_property import GroupByItemProperty
from ehat_semantics.model.semantic_manifest_lookup import SemanticManifestLookup
from ehat_semantics.model.semantic_model_derivation import SemanticModelDerivation
from ehat_semantics.model.semantics.collection_lookup import Collection as EntityCollection
from ehat_semantics.model.semantics.element_filter import GroupByItemSetFilter
from ehat_semantics.model.semantics.linkable_element import LinkableElementType
from ehat_semantics.model.semantics.linkable_element_set_base import AnnotatedSpec, BaseGroupByItemSet
from ehat_semantics.model.semantics.semantic_model_helper import SemanticModelHelper
from ehat_semantics.naming.linkable_spec_name import StructuredLinkableSpecName
from ehat_semantics.protocols.query_parameter import (
    GroupByQueryParameter,
    MetricQueryParameter,
    OrderByQueryParameter,
)
from ehat_semantics.query.other_paths import OtherPaths
from ehat_semantics.query.query_parser import EhatQueryParser
from ehat_semantics.specs.column_assoc import ColumnAssociationResolver
from ehat_semantics.specs.dunder_column_association_resolver import DunderColumnAssociationResolver
from ehat_semantics.specs.instance_spec import LinkableInstanceSpec
from ehat_semantics.specs.patterns.full_name import FullNamePattern
from ehat_semantics.specs.query_param_implementations import SavedQueryParameter
from ehat_semantics.specs.query_spec import EhatQuerySpec
from ehat_semantics.specs.spec_set import InstanceSpecSet
from ehat_semantics.time.granularity import ExpandedTimeGranularity
from ehat_semantics.time.time_source import TimeSource
from ehat_semantics.time.time_spine_source import TimeSpineSource
from ehat_semantics.toolkit.ehat_logging.lazy_formattable import LazyFormat
from ehat_semantics.toolkit.id_helpers import ehat_random_id
from ehat_semantics.toolkit.performance_helpers import ExecutionTimer
from ehat_semantics.toolkit.syntactic_sugar import ehat_first_item
from typing_extensions import TypeVar

from ehat.data_table.ehat_table import EhatDataTable
from ehat.dataflow.builder.builder_cache import DataflowPlanBuilderCache
from ehat.dataflow.builder.dataflow_plan_builder import DataflowPlanBuilder
from ehat.dataflow.builder.source_node import SourceNodeBuilder
from ehat.dataflow.dataflow_plan import DataflowPlan
from ehat.dataflow.optimizer.dataflow_optimizer_factory import DataflowPlanOptimization
from ehat.dataset.convert_semantic_model import SemanticModelToDataSetConverter
from ehat.dataset.dataset_classes import DataSet
from ehat.dataset.semantic_model_adapter import SemanticModelDataSet
from ehat.engine.models import Collection, Dimension, Entity, Metric, SavedQuery, SearchableElement
from ehat.engine.time_source import ServerTimeSource
from ehat.plan_conversion.convert_to_sql_plan import ConvertToSqlPlanResult
from ehat.plan_conversion.to_sql_plan.dataflow_to_sql import DataflowToSqlPlanConverter
from ehat.plan_conversion.to_sql_plan.dataflow_to_subquery import (
    DEFAULT_MAX_CACHED_OUTPUT_DATA_SETS,
    DataflowNodeToSqlSubqueryVisitor,
)
from ehat.plan_conversion.to_sql_plan.output_column_orderer import (
    InputOrderPreservingOrderer,
    OutputColumnOrderer,
    TypeGroupedOrderer,
)
from ehat.protocols.sql_client import SqlClient
from ehat.sql.optimizer.optimization_levels import SqlOptimizationLevel
from ehat.sql.render.sql_plan_renderer import SqlPlanRenderResult
from ehat_semantic_interfaces.aggregated_dimensions import find_measure
from ehat_semantic_interfaces.enum_extension import assert_values_exhausted
from ehat_semantic_interfaces.implementations.elements.dimension import PydanticDimensionTypeParams
from ehat_semantic_interfaces.implementations.filters.where_filter import PydanticWhereFilter
from ehat_semantic_interfaces.naming.keywords import DUNDER, METRIC_TIME_ELEMENT_NAME
from ehat_semantic_interfaces.protocols.dimension import Dimension as SemanticManifestDimension
from ehat_semantic_interfaces.protocols.entity import Entity as SemanticManifestEntity
from ehat_semantic_interfaces.references import (
    DimensionReference,
    EntityReference,
    MetricReference,
    SemanticModelElementReference,
)
from ehat_semantic_interfaces.type_enums import DimensionType

logger = logging.getLogger(__name__)

SIMPLE_DIMENSIONS_WITHOUT_ANY_PROPERTIES: Set[GroupByItemProperty] = {
    GroupByItemProperty.ENTITY,
    GroupByItemProperty.DERIVED_TIME_GRANULARITY,
    GroupByItemProperty.DATE_PART,
    GroupByItemProperty.LOCAL_LINKED,
    GroupByItemProperty.METRIC,
}
ENTITY_WITH_ANY_PROPERTIES: Set[GroupByItemProperty] = {GroupByItemProperty.ENTITY}

SearchableElementGeneric = TypeVar("SearchableElementGeneric", bound=SearchableElement)


class GroupByOrderByAttribute(Enum):
    """Supported dimension attributes to order them by."""

    SEMANTIC_MODEL_NAME = "semantic_model_name"
    DUNDER_NAME = "dunder_name"


@dataclass(frozen=True)
class EhatRequestId:
    """Uniquely identifies a request to the ehat engine."""

    ehat_rid: str


class EhatQueryType(Enum):
    """An enum to designate what type of ehat query it is."""

    METRIC = "metric"
    DIMENSION_VALUES = "dimension_values"


class OutputColumnOrderMode(Enum):
    """Describes the ordering of the columns in the output SQL.

    See associated `OutputColumnOrderer` classes.
    """

    # Columns are grouped by the spec type (e.g. time dimensions, entities, ...), but columns in each group are in
    # the same order as the inputs.
    TYPE_GROUPED = "type_grouped"
    # Columns are in the order of the inputs.
    INPUT_ORDER = "input_order"


@dataclass(frozen=True)
class EhatQueryRequest:
    """Encapsulates the parameters for a metric query.

    TODO: This has turned into a bag of parameters that make it difficult to use without a bunch of conditionals.

    metric_names: Names of the metrics to query.
    metrics: Metric objects to query.
    group_by_names: Names of the dimensions and entities to query.
    group_by: Dimension or entity objects to query.
    limit: Limit the result to this many rows.
    time_constraint_start: Get data for the start of this time range.
    time_constraint_end: Get data for the end of this time range.
    where_constraints: A sequence of SQL strings that can be used like a where clause on the output data.
    order_by_names: metric and group by names to order by. A "-" can be used to specify reverse order e.g. "-ds".
    order_by: metric, dimension, or entity objects to order by.
    output_table: If specified, output the result data to this table instead of a result data_table.
    sql_optimization_level: The level of optimization for the generated SQL.
    query_type: Type of ehat query.
    output_column_order_mode: The ordering mode to use for columns in the output SQL.
    """

    request_id: EhatRequestId
    saved_query_name: Optional[str]
    metric_names: Optional[Sequence[str]]
    metrics: Optional[Sequence[MetricQueryParameter]]
    group_by_names: Optional[Sequence[str]]
    group_by: Optional[tuple[GroupByQueryParameter, ...]]
    limit: Optional[int]
    time_constraint_start: Optional[datetime.datetime]
    time_constraint_end: Optional[datetime.datetime]
    where_constraints: Optional[Sequence[str]]
    order_by_names: Optional[Sequence[str]]
    order_by: Optional[Sequence[OrderByQueryParameter]]
    min_max_only: bool
    apply_group_by: bool
    sql_optimization_level: SqlOptimizationLevel
    # If None, the default ones for the SQL engine are used.
    dataflow_plan_optimizations: Optional[frozenset[DataflowPlanOptimization]]
    query_type: EhatQueryType
    output_column_order_mode: OutputColumnOrderMode

    @staticmethod
    def create(  # noqa: D102
        request_id: Optional[EhatRequestId] = None,
        saved_query_name: Optional[str] = None,
        metric_names: Optional[Sequence[str]] = None,
        metrics: Optional[Sequence[MetricQueryParameter]] = None,
        group_by_names: Optional[Sequence[str]] = None,
        group_by: Optional[Sequence[GroupByQueryParameter]] = None,
        limit: Optional[int] = None,
        time_constraint_start: Optional[datetime.datetime] = None,
        time_constraint_end: Optional[datetime.datetime] = None,
        where_constraints: Optional[Sequence[str]] = None,
        order_by_names: Optional[Sequence[str]] = None,
        order_by: Optional[Sequence[OrderByQueryParameter]] = None,
        sql_optimization_level: Optional[SqlOptimizationLevel] = None,
        dataflow_plan_optimizations: Optional[Set[DataflowPlanOptimization]] = None,
        query_type: EhatQueryType = EhatQueryType.METRIC,
        min_max_only: bool = False,
        apply_group_by: bool = True,
        output_column_order_mode: Optional[OutputColumnOrderMode] = None,
    ) -> EhatQueryRequest:
        return EhatQueryRequest(
            request_id=EhatRequestId(ehat_rid=f"{ehat_random_id()}") if request_id is None else request_id,
            saved_query_name=saved_query_name,
            metric_names=metric_names,
            metrics=metrics,
            group_by_names=group_by_names,
            group_by=tuple(group_by) if group_by is not None else None,
            limit=limit,
            time_constraint_start=time_constraint_start,
            time_constraint_end=time_constraint_end,
            where_constraints=where_constraints,
            order_by_names=order_by_names,
            order_by=order_by,
            sql_optimization_level=sql_optimization_level
            if sql_optimization_level is not None
            else SqlOptimizationLevel.default_level(),
            dataflow_plan_optimizations=frozenset(dataflow_plan_optimizations)
            if dataflow_plan_optimizations is not None
            else None,
            query_type=query_type,
            min_max_only=min_max_only,
            apply_group_by=apply_group_by,
            output_column_order_mode=output_column_order_mode
            if output_column_order_mode is not None
            else OutputColumnOrderMode.TYPE_GROUPED,
        )

    def with_request_id(self, request_id: EhatRequestId) -> EhatQueryRequest:  # noqa: D102
        return EhatQueryRequest(
            request_id=request_id,
            saved_query_name=self.saved_query_name,
            metric_names=self.metric_names,
            metrics=self.metrics,
            group_by_names=self.group_by_names,
            group_by=self.group_by,
            limit=self.limit,
            time_constraint_start=self.time_constraint_start,
            time_constraint_end=self.time_constraint_end,
            where_constraints=self.where_constraints,
            order_by_names=self.order_by_names,
            order_by=self.order_by,
            min_max_only=self.min_max_only,
            apply_group_by=self.apply_group_by,
            sql_optimization_level=self.sql_optimization_level,
            dataflow_plan_optimizations=self.dataflow_plan_optimizations,
            query_type=self.query_type,
            output_column_order_mode=self.output_column_order_mode,
        )


@dataclass(frozen=True)
class EhatQueryResult:
    """The result of a query and context on how it was generated."""

    query_spec: EhatQuerySpec
    dataflow_plan: DataflowPlan
    sql: str
    result_df: Optional[EhatDataTable] = None
    # The names in the query that could have been used with another join path, e.g. for an agent to check the choice.
    other_paths: Sequence[OtherPaths] = ()

    @property
    def overlapping_group_bys(self) -> tuple[str, ...]:
        """See `EhatQuerySpec.overlapping_group_bys`."""
        return self.query_spec.overlapping_group_bys


@dataclass(frozen=True)
class EhatExplainResult:
    """Returns plans for resolving a query."""

    query_spec: EhatQuerySpec
    dataflow_plan: DataflowPlan
    convert_to_sql_plan_result: ConvertToSqlPlanResult
    # The rendered SQL and the bind parameters to run it with.
    sql_statement: SqlPlanRenderResult
    # See `EhatQueryResult`.
    other_paths: Sequence[OtherPaths] = ()

    @property
    def overlapping_group_bys(self) -> tuple[str, ...]:
        """See `EhatQuerySpec.overlapping_group_bys`."""
        return self.query_spec.overlapping_group_bys


class AbstractEhatEngine(ABC):
    """Query interface for clients."""

    @abstractmethod
    def query(
        self,
        ehat_request: EhatQueryRequest,
    ) -> EhatQueryResult:
        """Query for metrics."""
        pass

    @abstractmethod
    def explain(
        self,
        ehat_request: EhatQueryRequest,
    ) -> EhatExplainResult:
        """Similar to query - returns the query that would have been executed."""
        pass

    @abstractmethod
    def simple_dimensions_for_metrics(
        self,
        metric_names: list[str],
        without_any_property: Sequence[GroupByItemProperty],
    ) -> list[Dimension]:
        """Retrieves a list of all common dimensions for metric_names.

        "simple" dimensions are the ones that people expect from a UI perspective. For example, if "ds" is a time
        dimension at a day granularity, this would not list "ds__week".

        Args:
            metric_names: Names of metrics to get common dimensions from.
            without_any_property: Return dimensions not matching these properties.

        Returns:
            A list of Dimension objects containing metadata.
        """
        pass

    @abstractmethod
    def entities_for_metrics(self, metric_names: list[str]) -> list[Entity]:
        """Retrieves a list of all entities for metric_names.

        Args:
            metric_names: Names of metrics to get common entities from.

        Returns:
            A list of Entity objects containing metadata.
        """
        pass

    @abstractmethod
    def list_metrics(self, include_dimensions: bool = True) -> list[Metric]:
        """Retrieves a list of metric names.

        Returns:
            A list of Metric objects containing metadata.
        """
        pass

    @abstractmethod
    def get_dimension_values(
        self,
        metric_names: list[str],
        get_group_by_values: str,
        time_constraint_start: Optional[datetime.datetime] = None,
        time_constraint_end: Optional[datetime.datetime] = None,
    ) -> list[str]:
        """Retrieves a list of dimension values given a [metric_name, get_group_by_values].

        Args:
            metric_names: Names of metrics that contain the group_by.
            get_group_by_values: Name of group_by to get values from.
            time_constraint_start: Get data for the start of this time range.
            time_constraint_end: Get data for the end of this time range.

        Returns:
            A list of dimension values as string.
        """
        pass

    @abstractmethod
    def explain_get_dimension_values(
        self,
        metric_names: Optional[list[str]] = None,
        metrics: Optional[Sequence[MetricQueryParameter]] = None,
        get_group_by_values: Optional[str] = None,
        group_by: Optional[GroupByQueryParameter] = None,
        time_constraint_start: Optional[datetime.datetime] = None,
        time_constraint_end: Optional[datetime.datetime] = None,
    ) -> EhatExplainResult:
        """Returns the SQL query for get_dimension_values.

        Args:
            metric_names: Names of metrics that contain the group_by.
            metrics: Similar to `metric_names`, but specified via parameter objects.
            get_group_by_values: Name of group_by to get values from.
            group_by: Similar to `get_group_by_values`, but specified via parameter objects.
            time_constraint_start: Get data for the start of this time range.
            time_constraint_end: Get data for the end of this time range.

        Returns:
            An object with the rendered SQL and generated plans.
        """
        pass

    @abstractmethod
    def list_dimensions(self, metric_names: Optional[list[str]] = None) -> list[Dimension]:
        """List all dimensions in the semantic manifest, with optional filters."""
        pass

    @abstractmethod
    def list_group_bys(
        self,
        metric_names: Optional[list[str]] = None,
        include_derived_time_granularities: bool = False,
        order_by: GroupByOrderByAttribute = GroupByOrderByAttribute.DUNDER_NAME,
    ) -> list[Entity | Dimension]:
        """List all group bys in the semantic manifest, with optional filters.

        With metrics, this includes e.g. `EACH(order__tags.tag_name)`, where `groups_can_overlap` is true.
        """
        pass

    @abstractmethod
    def list_collections(self, metric_names: list[str]) -> list[Collection]:
        """List what can be used with `EXISTS` in a filter of these metrics.

        e.g. `order__tags` for `EXISTS(order__tags WHERE tag_name = 'gift')`. To group by the tags, see `list_group_bys()`.
        """
        pass

    @abstractmethod
    def list_saved_queries(self) -> list[SavedQuery]:
        """List all saved queries in the semantic manifest, with optional filters."""
        pass


class EhatEngine(AbstractEhatEngine):
    """Main entry point for queries.

    Attributes on this class should be treated as in use by our APIs.
    TODO: provide a more stable API layer instead of assuming this class is stable.
    """

    # When generating IDs in the initializer, start from this value.
    _ID_ENUMERATION_START_VALUE_FOR_INITIALIZER = 10000
    # When generating IDs in queries, start from this value.
    _ID_ENUMERATION_START_VALUE_FOR_QUERIES = 0

    def __init__(
        self,
        semantic_manifest_lookup: SemanticManifestLookup,
        sql_client: SqlClient,
        time_source: TimeSource = ServerTimeSource(),
        query_parser: Optional[EhatQueryParser] = None,
        column_association_resolver: Optional[ColumnAssociationResolver] = None,
        consistent_id_enumeration: Optional[bool] = True,
        *,
        max_cached_output_data_sets: int = DEFAULT_MAX_CACHED_OUTPUT_DATA_SETS,
    ) -> None:
        """Initializer for EhatEngine.

        consistent_id_enumeration can be set to True to reset the numbering of sequentially generated IDs on each query. This
        will help generate consistent SQL between queries as aliases will be the same.

        max_cached_output_data_sets sets the positive capacity of the plan builder's output data set LRU.
        Retained source data sets are outside this limit.

        For direct calls to construct EhatEngine, do not pass the following parameters,
        - time_source
        - column_association_resolver
        - time_spine_source

        These parameters are mainly there to be overridden during tests.
        """
        self._reset_id_enumeration = consistent_id_enumeration
        if self._reset_id_enumeration:
            # Some of the objects that are created below use generated IDs. To avoid collision with IDs that are
            # generated for queries, set the ID generation numbering to start at a high enough number.
            logger.debug(
                LazyFormat(
                    lambda: f"For creating setup objects, setting numbering of generated IDs to start at: "
                    f"{EhatEngine._ID_ENUMERATION_START_VALUE_FOR_INITIALIZER}"
                )
            )
            SequentialIdGenerator.reset(EhatEngine._ID_ENUMERATION_START_VALUE_FOR_INITIALIZER)
        self._semantic_manifest_lookup = semantic_manifest_lookup
        self._sql_client = sql_client
        self._column_association_resolver = column_association_resolver or (DunderColumnAssociationResolver())
        self._time_source = time_source
        self._time_spine_sources = TimeSpineSource.build_standard_time_spine_sources(
            semantic_manifest_lookup.semantic_manifest
        )
        self._source_data_sets: list[SemanticModelDataSet] = []
        converter = SemanticModelToDataSetConverter(
            column_association_resolver=self._column_association_resolver,
            manifest_lookup=self._semantic_manifest_lookup,
        )
        model_lookup = semantic_manifest_lookup.semantic_model_lookup
        for model_reference, semantic_model in model_lookup.model_reference_to_model.items():
            data_set = converter.create_sql_source_data_set(model_reference)
            self._source_data_sets.append(data_set)
            logger.debug(LazyFormat("Created source dataset from semantic model", model_reference=model_reference))

        source_node_builder = SourceNodeBuilder(
            column_association_resolver=self._column_association_resolver,
            semantic_manifest_lookup=self._semantic_manifest_lookup,
        )
        source_node_set = source_node_builder.create_from_data_sets(self._source_data_sets)

        node_output_resolver = DataflowNodeToSqlSubqueryVisitor(
            column_association_resolver=self._column_association_resolver,
            semantic_manifest_lookup=self._semantic_manifest_lookup,
            max_cached_output_data_sets=max_cached_output_data_sets,
        )
        node_output_resolver.cache_output_data_sets(source_node_set.all_nodes)

        self._dataflow_plan_builder_cache = DataflowPlanBuilderCache()
        self._dataflow_plan_builder = DataflowPlanBuilder(
            source_node_set=source_node_set,
            semantic_manifest_lookup=self._semantic_manifest_lookup,
            column_association_resolver=self._column_association_resolver,
            node_output_resolver=node_output_resolver,
            source_node_builder=source_node_builder,
            dataflow_plan_builder_cache=self._dataflow_plan_builder_cache,
            engine_features=self._sql_client.sql_engine_type.features,
        )
        self._to_sql_plan_converter = DataflowToSqlPlanConverter(
            column_association_resolver=self._column_association_resolver,
            semantic_manifest_lookup=self._semantic_manifest_lookup,
        )
        self._query_parser = query_parser or EhatQueryParser(
            semantic_manifest_lookup=self._semantic_manifest_lookup,
        )

    def query(self, ehat_request: EhatQueryRequest) -> EhatQueryResult:  # noqa: D102
        # Filters and time constraints can contain sensitive values, so only log how many filters there are.
        logger.info(
            LazyFormat(
                "Starting query request",
                request_id=ehat_request.request_id,
                metric_names=(
                    *(ehat_request.metric_names or ()),
                    *(metric.name for metric in ehat_request.metrics or ()),
                ),
                group_by_names=(
                    *(ehat_request.group_by_names or ()),
                    *(item.name for item in ehat_request.group_by or ()),
                ),
                filter_count=len(ehat_request.where_constraints or ()),
            )
        )
        explain_result = self._explain(ehat_request)
        sql_statement = explain_result.sql_statement
        result_df = self._sql_client.query(sql_statement.sql, sql_bind_parameter_set=sql_statement.bind_parameter_set)

        logger.info(LazyFormat("Finished query request", request_id=ehat_request.request_id))
        return EhatQueryResult(
            query_spec=explain_result.query_spec,
            dataflow_plan=explain_result.dataflow_plan,
            sql=sql_statement.sql,
            result_df=result_df,
            other_paths=explain_result.other_paths,
        )

    @property
    def all_time_constraint(self) -> TimeRangeConstraint:
        """Default bounds used when a query specifies only one end of its time range."""
        return TimeRangeConstraint.all_time()

    def _explain(self, ehat_query_request: EhatQueryRequest) -> EhatExplainResult:
        if self._reset_id_enumeration:
            logger.debug(
                LazyFormat(
                    lambda: f"Setting ID generation to start at: {EhatEngine._ID_ENUMERATION_START_VALUE_FOR_QUERIES}"
                )
            )
            SequentialIdGenerator.reset(EhatEngine._ID_ENUMERATION_START_VALUE_FOR_QUERIES)

        if ehat_query_request.saved_query_name is not None:
            if ehat_query_request.metrics or ehat_query_request.metric_names:
                raise InvalidQueryException("Metrics can't be specified with a saved query.")
            if ehat_query_request.group_by or ehat_query_request.group_by_names:
                raise InvalidQueryException("Group by items can't be specified with a saved query.")
            parse_result = self._query_parser.parse_and_validate_saved_query(
                saved_query_parameter=SavedQueryParameter(ehat_query_request.saved_query_name),
                where_filters=(
                    [
                        PydanticWhereFilter(where_sql_template=where_constraint)
                        for where_constraint in ehat_query_request.where_constraints
                    ]
                    if ehat_query_request.where_constraints is not None
                    else None
                ),
                limit=ehat_query_request.limit,
                time_constraint_start=ehat_query_request.time_constraint_start,
                time_constraint_end=ehat_query_request.time_constraint_end,
                order_by_names=ehat_query_request.order_by_names,
                order_by_parameters=ehat_query_request.order_by,
                min_max_only=ehat_query_request.min_max_only,
                apply_group_by=ehat_query_request.apply_group_by,
            )
        else:
            parse_result = self._query_parser.parse_and_validate_query(
                metric_names=ehat_query_request.metric_names,
                metrics=ehat_query_request.metrics,
                group_by_names=ehat_query_request.group_by_names,
                group_by=ehat_query_request.group_by,
                limit=ehat_query_request.limit,
                time_constraint_start=ehat_query_request.time_constraint_start,
                time_constraint_end=ehat_query_request.time_constraint_end,
                where_constraint_strs=ehat_query_request.where_constraints,
                order_by_names=ehat_query_request.order_by_names,
                order_by=ehat_query_request.order_by,
                min_max_only=ehat_query_request.min_max_only,
                apply_group_by=ehat_query_request.apply_group_by,
            )
        query_spec = parse_result.query_spec
        logger.debug(LazyFormat("Parsed query", query_spec=query_spec))

        output_selection_specs: Optional[InstanceSpecSet] = None
        if ehat_query_request.query_type == EhatQueryType.DIMENSION_VALUES:
            # Filter result by dimension columns if it's a dimension values query
            if len(query_spec.entity_specs) > 0:
                raise InvalidQueryException("Querying dimension values for entities is not allowed.")
            output_selection_specs = InstanceSpecSet(
                dimension_specs=query_spec.dimension_specs,
                time_dimension_specs=query_spec.time_dimension_specs,
            )
        dataflow_plan_optimizations = ehat_query_request.dataflow_plan_optimizations
        if dataflow_plan_optimizations is None:
            dataflow_plan_optimizations = DataflowPlanOptimization.default_optimizations(
                self._sql_client.sql_engine_type.features
            )
        if query_spec.metric_specs:
            logger.info(LazyFormat("Building dataflow plan", dataflow_plan_optimizations=dataflow_plan_optimizations))
            dataflow_plan = self._dataflow_plan_builder.build_plan(
                query_spec=query_spec,
                output_selection_specs=output_selection_specs,
                optimizations=dataflow_plan_optimizations,
            )
        else:
            logger.info(
                LazyFormat(
                    "Building dataflow plan for distinct values",
                    dataflow_plan_optimizations=dataflow_plan_optimizations,
                )
            )

            dataflow_plan = self._dataflow_plan_builder.build_plan_for_distinct_values(
                query_spec=query_spec, optimizations=dataflow_plan_optimizations
            )

        if len(dataflow_plan.sink_nodes) > 1:
            raise NotImplementedError(
                f"Multiple output nodes in the dataflow plan not yet supported. "
                f"Got tasks: {dataflow_plan.sink_nodes}"
            )

        output_column_order_mode = ehat_query_request.output_column_order_mode
        if output_column_order_mode is OutputColumnOrderMode.INPUT_ORDER:
            output_column_orderer: OutputColumnOrderer = InputOrderPreservingOrderer(query_spec.input_spec_order)
        elif output_column_order_mode is OutputColumnOrderMode.TYPE_GROUPED:
            output_column_orderer = TypeGroupedOrderer(query_spec.input_spec_order)
        else:
            assert_values_exhausted(output_column_order_mode)

        logger.info(LazyFormat("Generating SQL"))
        convert_to_sql_plan_result = self._to_sql_plan_converter.convert_to_sql_plan(
            sql_engine_type=self._sql_client.sql_engine_type,
            optimization_level=ehat_query_request.sql_optimization_level,
            dataflow_plan_node=dataflow_plan.sink_node,
            output_column_orderer=(output_column_orderer if not query_spec.min_max_only else None),
        )
        return EhatExplainResult(
            query_spec=query_spec,
            dataflow_plan=dataflow_plan,
            convert_to_sql_plan_result=convert_to_sql_plan_result,
            sql_statement=self._sql_client.sql_plan_renderer.render_sql_plan(convert_to_sql_plan_result.sql_plan),
            other_paths=parse_result.other_paths,
        )

    def explain(self, ehat_request: EhatQueryRequest) -> EhatExplainResult:  # noqa: D102
        with ExecutionTimer("Explain Request", duration_warning_threshold=5.0):
            return self._explain(ehat_request)

    def _build_metric_time_dimension(self, time_grain: Optional[ExpandedTimeGranularity]) -> Dimension:
        metric_time_name = DataSet.metric_time_dimension_name()

        return Dimension(
            name=metric_time_name,
            dunder_name=StructuredLinkableSpecName(
                element_name=metric_time_name,
                entity_link_names=(),
                time_granularity_name=(time_grain.name if time_grain is not None else None),
            ).dunder_name,
            entity_links=(),
            description="Event time for metrics.",
            metadata=None,
            type_params=PydanticDimensionTypeParams(
                time_granularity=(time_grain.base_granularity if time_grain is not None else None),
                validity_params=None,
            ),
            is_partition=False,
            type=DimensionType.TIME,
            semantic_model_reference=None,
        )

    def _check_metric_names(self, metric_names: Iterable[str]) -> None:
        """Raise an error that indicates unknown metric names.

        TODO: Check 0-length case. Seems like it's allowed / return an empty result.
        """
        unknown_metric_names = tuple(
            metric_name
            for metric_name in metric_names
            if MetricReference(metric_name) not in self._semantic_manifest_lookup.metric_lookup.metric_references
        )

        if len(unknown_metric_names) > 0:
            raise UnknownMetricError(unknown_metric_names)

    def simple_dimensions_for_metrics(  # noqa: D102
        self,
        metric_names: list[str],
        without_any_property: Sequence[GroupByItemProperty] = tuple(SIMPLE_DIMENSIONS_WITHOUT_ANY_PROPERTIES),
    ) -> list[Dimension]:
        self._check_metric_names(metric_names)

        group_by_item_set = self._semantic_manifest_lookup.metric_lookup.get_listed_group_by_items(
            metric_references=tuple(MetricReference(element_name=mname) for mname in metric_names),
            set_filter=GroupByItemSetFilter.create(
                any_properties_denylist=without_any_property,
            ),
        )
        return self._filter_simple_linkable_dimensions(group_by_item_set=group_by_item_set)

    def _filter_simple_linkable_dimensions(self, group_by_item_set: BaseGroupByItemSet) -> list[Dimension]:
        dimensions: list[Dimension] = []

        for annotated_spec in group_by_item_set.annotated_specs:
            properties = annotated_spec.property_set
            element_type = annotated_spec.element_type
            if element_type is LinkableElementType.TIME_DIMENSION:
                # Simple dimensions shouldn't show date part items.
                if GroupByItemProperty.DATE_PART in properties:
                    continue
                if GroupByItemProperty.METRIC_TIME in properties:
                    dimensions.append(self._build_metric_time_dimension(time_grain=annotated_spec.time_grain))
                else:
                    dimensions.extend(self._create_dimension_from_spec(annotated_spec))
            elif element_type is LinkableElementType.DIMENSION:
                dimensions.extend(self._create_dimension_from_spec(annotated_spec))
            elif element_type is LinkableElementType.ENTITY or element_type is LinkableElementType.METRIC:
                pass
            else:
                assert_values_exhausted(element_type)

        return sorted(set(dimensions), key=lambda x: x.default_search_and_sort_attribute)

    def _create_dimension_from_spec(self, annotated_spec: AnnotatedSpec) -> Sequence[Dimension]:
        top_level_dimension = self._semantic_manifest_lookup.top_level_dimension_lookup.find_for_spec(
            annotated_spec.spec
        )
        if top_level_dimension is not None:
            return (Dimension.from_top_level_dimension(top_level_dimension, annotated_spec.spec.entity_links),)
        dimensions: list[Dimension] = []
        for origin_semantic_model_reference in annotated_spec.origin_semantic_model_references:
            assert (
                origin_semantic_model_reference != SemanticModelDerivation.VIRTUAL_SEMANTIC_MODEL_REFERENCE
            ), "Only metric_time can a virtual model ID."
            semantic_model = self._semantic_manifest_lookup.semantic_model_lookup.get_by_reference(
                origin_semantic_model_reference
            )
            if semantic_model is None:
                raise EhatInternalError(
                    LazyFormat(
                        "Unable to find the semantic model associated with a spec",
                        spec=annotated_spec.spec,
                        origin_semantic_model_reference=origin_semantic_model_reference,
                    )
                )

            manifest_dimension = SemanticModelHelper.get_dimension_from_semantic_model(
                semantic_model=semantic_model,
                dimension_reference=DimensionReference(annotated_spec.element_name),
            )
            dimensions.append(
                Dimension.from_pydantic(
                    pydantic_dimension=manifest_dimension,
                    measure=find_measure(semantic_model, manifest_dimension.measure),
                    entity_links=annotated_spec.spec.entity_links,
                    semantic_model_reference=origin_semantic_model_reference,
                )
            )
        return dimensions

    def list_dimensions(
        self,
        metric_names: Optional[list[str]] = None,
        order_by: GroupByOrderByAttribute = GroupByOrderByAttribute.DUNDER_NAME,
    ) -> list[Dimension]:
        """Get full dimension object for all dimensions in the semantic manifest."""
        dimensions: list[Dimension] = []
        if metric_names:
            dimensions = self.simple_dimensions_for_metrics(metric_names=metric_names)
        else:
            semantic_model_lookup = self._semantic_manifest_lookup.semantic_model_lookup
            aggregated_dimension_lookup = self._semantic_manifest_lookup.aggregated_dimension_lookup
            for dimension_reference in semantic_model_lookup.get_dimension_references():
                for semantic_model in semantic_model_lookup.get_semantic_models_for_dimension(dimension_reference):
                    manifest_dimension = SemanticModelHelper.get_dimension_from_semantic_model(
                        semantic_model=semantic_model, dimension_reference=dimension_reference
                    )
                    entity_references: Sequence[EntityReference]
                    if manifest_dimension.measure is None:
                        entity_references = (SemanticModelHelper.resolved_primary_entity(semantic_model),)
                    else:
                        entity_references = aggregated_dimension_lookup.get_query_entities(
                            SemanticModelElementReference(semantic_model.name, manifest_dimension.name)
                        )
                    dimensions.extend(
                        Dimension.from_pydantic(
                            pydantic_dimension=manifest_dimension,
                            measure=find_measure(semantic_model, manifest_dimension.measure),
                            entity_links=(entity_reference,),
                            semantic_model_reference=semantic_model.reference,
                        )
                        for entity_reference in entity_references
                    )
            top_level_dimension_lookup = self._semantic_manifest_lookup.top_level_dimension_lookup
            for top_level_dimension in self._semantic_manifest_lookup.semantic_manifest.dimensions:
                dimensions.extend(
                    Dimension.from_top_level_dimension(top_level_dimension, (entity_reference,))
                    for entity_reference in top_level_dimension_lookup.get_query_entities(top_level_dimension)
                )

        def sort_dimensions(dimension: Dimension) -> tuple[str, ...]:
            if order_by == GroupByOrderByAttribute.DUNDER_NAME:
                return (dimension.dunder_name,)
            elif order_by == GroupByOrderByAttribute.SEMANTIC_MODEL_NAME:
                return (
                    (
                        dimension.semantic_model_reference.semantic_model_name
                        if dimension.semantic_model_reference
                        else ""
                    ),
                    dimension.dunder_name,
                )
            else:
                assert_values_exhausted(order_by)

        return sorted(set(dimensions), key=sort_dimensions)

    def entities_for_metrics(self, metric_names: list[str]) -> list[Entity]:  # noqa: D102
        group_by_item_set = self._semantic_manifest_lookup.metric_lookup.get_listed_group_by_items(
            metric_references=tuple(MetricReference(element_name=mname) for mname in metric_names),
            set_filter=GroupByItemSetFilter.create(
                any_properties_allowlist=ENTITY_WITH_ANY_PROPERTIES,
            ),
        )

        entities = self._filter_linkable_entities(group_by_item_set=group_by_item_set)
        return sorted(set(entities), key=lambda x: x.default_search_and_sort_attribute)

    def list_collections(self, metric_names: list[str]) -> list[Collection]:  # noqa: D102
        return [
            Collection(
                dunder_name=name,
                field_names=collection.clear_field_names,
                semantic_model_reference=collection.model_reference,
            )
            for name, _, collection in self._find_collections(metric_names)
        ]

    def _find_collections(self, metric_names: Sequence[str]) -> Sequence[tuple[str, AnnotatedSpec, EntityCollection]]:
        """Return the names of the collections that all of the metrics have, with the entity that each of them is for."""
        group_by_item_set = self._semantic_manifest_lookup.metric_lookup.get_listed_group_by_items(
            metric_references=tuple(MetricReference(element_name=mname) for mname in metric_names),
            set_filter=GroupByItemSetFilter.create(
                any_properties_allowlist=ENTITY_WITH_ANY_PROPERTIES,
            ),
        )
        short_names = {
            entity.element_name for entity in group_by_item_set.annotated_specs if len(entity.spec.entity_links) == 0
        }
        name_to_matches: dict[str, list[tuple[AnnotatedSpec, EntityCollection]]] = defaultdict(list)
        for entity in group_by_item_set.annotated_specs:
            # e.g. for a metric of the orders, `order__customer` is the same as `customer`. Together with a metric of the events,
            # `customer` can be another one.
            if (
                GroupByItemProperty.LOCAL in entity.property_set
                and GroupByItemProperty.JOINED not in entity.property_set
                and len(entity.spec.entity_links) > 0
                and entity.element_name in short_names
            ):
                continue
            for collection in self._semantic_manifest_lookup.collection_lookup.get_collections(entity):
                name_to_matches[DUNDER.join((entity.spec.dunder_name, collection.name))].append((entity, collection))
        return tuple(
            (name, *matches[0])
            for name, matches in sorted(name_to_matches.items(), key=lambda item: item[0])
            # The others would be an error in a query.
            if len(matches) == 1 and matches[0][1].unsupported_reason is None
        )

    def _has_one_row(
        self, metric_names: Sequence[str], entity_spec: LinkableInstanceSpec, collection: EntityCollection
    ) -> bool:
        """Whether one of the metrics already has one row of the collection for each of its rows.

        The name of the entity can be for another one in each metric, e.g. `customer` for the `buyer` of a gift.
        """
        metric_lookup = self._semantic_manifest_lookup.metric_lookup
        entity_name = tuple(link.element_name for link in entity_spec.entity_links) + (entity_spec.element_name,)
        return any(
            self._semantic_manifest_lookup.collection_lookup.has_one_row(collection, entity)
            for metric_name in metric_names
            for simple_metric, full_name in metric_lookup.find_full_names(
                MetricReference(metric_name), entity_name
            ).items()
            if full_name is not None
            for entity in metric_lookup.get_common_group_by_items((simple_metric,))
            .filter_by_spec_patterns((FullNamePattern(full_name),))
            .annotated_specs
        )

    def _create_each_dimensions(self, metric_names: Sequence[str]) -> Sequence[Dimension]:
        """Return the `EACH(...)` that can be used in a group-by of these metrics."""
        collection_lookup = self._semantic_manifest_lookup.collection_lookup
        dimensions: list[Dimension] = []
        for name, entity, collection in self._find_collections(metric_names):
            # A metric of the tags has one value for each row, so those are normal group-bys.
            if collection.model_reference in entity.origin_semantic_model_references and self._has_one_row(
                metric_names, entity.spec, collection
            ):
                continue
            for field in collection_lookup.get_each_fields(collection):
                semantic_model = self._semantic_manifest_lookup.semantic_model_lookup.get_by_reference(
                    field.model_reference
                )
                assert semantic_model is not None
                elements: Sequence[SemanticManifestDimension | SemanticManifestEntity] = (
                    *semantic_model.dimensions,
                    *semantic_model.entities,
                )
                (element,) = (item for item in elements if item.reference.element_name == field.element_name)
                name_to_measure = {
                    dimension.name: find_measure(semantic_model, dimension.measure)
                    for dimension in semantic_model.dimensions
                }
                each_text = f"EACH({name}.{field.name})"
                dimensions.append(
                    Dimension(
                        name=each_text,
                        dunder_name=each_text,
                        description=element.description,
                        type=DimensionType.CATEGORICAL,
                        entity_links=(),
                        type_params=None,
                        metadata=None,
                        semantic_model_reference=field.model_reference,
                        config=element.config,
                        expr=element.expr,
                        measure=name_to_measure.get(field.element_name),
                        label=element.label,
                        groups_can_overlap=True,
                    )
                )
        return dimensions

    def _filter_linkable_entities(self, group_by_item_set: BaseGroupByItemSet) -> list[Entity]:
        entities: list[Entity] = []

        for annotated_spec in group_by_item_set.annotated_specs:
            element_type = annotated_spec.element_type
            if element_type is LinkableElementType.ENTITY:
                semantic_model = self._semantic_manifest_lookup.semantic_model_lookup.get_by_reference(
                    ehat_first_item(annotated_spec.origin_model_ids).semantic_model_reference
                )
                assert semantic_model
                pydantic_entity = self._semantic_manifest_lookup.semantic_model_lookup.get_entity_in_semantic_model(
                    SemanticModelElementReference(
                        semantic_model_name=ehat_first_item(
                            annotated_spec.origin_semantic_model_references
                        ).semantic_model_name,
                        element_name=annotated_spec.spec.element_name,
                    )
                )
                if pydantic_entity:
                    entity = Entity.from_pydantic(
                        pydantic_entity=pydantic_entity,
                        semantic_model_reference=semantic_model.reference,
                    )
                    # Dedupe. Duplicates currently show up because of local linked entities.
                    if entity not in entities:
                        entities.append(entity)
            elif (
                element_type is LinkableElementType.DIMENSION
                or element_type is LinkableElementType.METRIC
                or element_type is LinkableElementType.TIME_DIMENSION
            ):
                pass
            else:
                assert_values_exhausted(element_type)
        return entities

    def list_metrics(self, include_dimensions: bool = True) -> list[Metric]:
        """List all metrics in semantic manifest matching params. Sorted automatically."""
        metric_lookup = self._semantic_manifest_lookup.metric_lookup
        metrics: list[Metric] = []
        for pydantic_metric in metric_lookup.get_metrics(metric_lookup.metric_references):
            if pydantic_metric.type_params.is_private:
                continue
            metric = Metric.from_pydantic(
                pydantic_metric=pydantic_metric,
                dimensions=self.simple_dimensions_for_metrics([pydantic_metric.name]) if include_dimensions else [],
                semantic_models=list(
                    self._semantic_manifest_lookup.metric_lookup.get_derived_from_semantic_models(
                        MetricReference(pydantic_metric.name)
                    )
                ),
            )
            metrics.append(metric)
        return sorted(metrics, key=lambda m: m.default_search_and_sort_attribute)

    def list_saved_queries(self) -> list[SavedQuery]:  # noqa: D102
        saved_queries: list[SavedQuery] = []
        for pydantic_saved_query in self._semantic_manifest_lookup.semantic_manifest.saved_queries:
            saved_query = SavedQuery.from_pydantic(pydantic_saved_query)
            saved_queries.append(saved_query)
        return sorted(saved_queries, key=lambda x: x.default_search_and_sort_attribute)

    def get_dimension_values(  # noqa: D102
        self,
        metric_names: list[str],
        get_group_by_values: str,
        time_constraint_start: Optional[datetime.datetime] = None,
        time_constraint_end: Optional[datetime.datetime] = None,
    ) -> list[str]:
        # Run query
        query_result: EhatQueryResult = self.query(
            EhatQueryRequest.create(
                metric_names=metric_names,
                group_by_names=[get_group_by_values],
                time_constraint_start=time_constraint_start,
                time_constraint_end=time_constraint_end,
                query_type=EhatQueryType.DIMENSION_VALUES,
            )
        )
        if query_result.result_df is None:
            return []

        return sorted([str(val) for val in query_result.result_df.column_values_iterator(0)])

    def explain_get_dimension_values(  # noqa: D102
        self,
        metric_names: Optional[list[str]] = None,
        metrics: Optional[Sequence[MetricQueryParameter]] = None,
        get_group_by_values: Optional[str] = None,
        group_by: Optional[GroupByQueryParameter] = None,
        time_constraint_start: Optional[datetime.datetime] = None,
        time_constraint_end: Optional[datetime.datetime] = None,
        min_max_only: bool = False,
    ) -> EhatExplainResult:
        assert not (
            get_group_by_values and group_by
        ), "Both get_group_by_values and group_by were set, but if a group by is specified you should only use one of these!"
        return self._explain(
            EhatQueryRequest.create(
                metric_names=metric_names,
                metrics=metrics,
                group_by_names=(get_group_by_values,) if get_group_by_values else None,
                group_by=(group_by,) if group_by else None,
                time_constraint_start=time_constraint_start,
                time_constraint_end=time_constraint_end,
                min_max_only=min_max_only,
                query_type=EhatQueryType.DIMENSION_VALUES,
            )
        )

    def list_group_bys(
        self,
        metric_names: Optional[list[str]] = None,
        include_derived_time_granularities: bool = False,
        order_by: GroupByOrderByAttribute = GroupByOrderByAttribute.DUNDER_NAME,
    ) -> list[Entity | Dimension]:
        """List all possible group bys, or all group bys allowed for the selected metrics."""
        if metric_names:
            without_any_of = SIMPLE_DIMENSIONS_WITHOUT_ANY_PROPERTIES - ENTITY_WITH_ANY_PROPERTIES
            if include_derived_time_granularities:
                without_any_of = without_any_of - {GroupByItemProperty.DERIVED_TIME_GRANULARITY}
            group_by_item_set = self._semantic_manifest_lookup.metric_lookup.get_listed_group_by_items(
                metric_references=tuple(MetricReference(element_name=mname) for mname in metric_names),
                set_filter=GroupByItemSetFilter.create(
                    any_properties_denylist=without_any_of,
                ),
            )
            group_bys: Sequence = (
                *self._filter_linkable_entities(group_by_item_set=group_by_item_set),
                *self._filter_simple_linkable_dimensions(group_by_item_set=group_by_item_set),
                *self._create_each_dimensions(metric_names),
            )
        else:
            # TODO: better support for querying entities without metrics; include entities here at that time
            group_bys = self.list_dimensions()

        def sort_group_bys(group_by: Entity | Dimension) -> tuple[str, ...]:
            name_attr = group_by.default_search_and_sort_attribute
            if order_by == GroupByOrderByAttribute.DUNDER_NAME:
                return (name_attr,)
            elif order_by == GroupByOrderByAttribute.SEMANTIC_MODEL_NAME:
                return (
                    (
                        group_by.semantic_model_reference.semantic_model_name
                        if group_by.semantic_model_reference
                        else ""
                    ),
                    name_attr,
                )
            else:
                assert_values_exhausted(order_by)

        return sorted(set(group_bys), key=sort_group_bys)

    def group_by_exists(self, structured_name: StructuredLinkableSpecName) -> bool:
        """Check if a group by exists in the semantic manifest by its element name."""
        semantic_model_lookup = self._semantic_manifest_lookup.semantic_model_lookup
        if (
            structured_name.granularity_free_dunder_name == METRIC_TIME_ELEMENT_NAME
            or EntityReference(structured_name.element_name) in semantic_model_lookup.entity_index
        ):
            return True
        if len(structured_name.entity_link_names) != 1:
            return False

        # The dimensions have the name of the entity in their own semantic model. With a role, that's another name. e.g. if a
        # `buyer` is a `user`, `buyer__country` is the dimension `user__country`.
        entity_reference = EntityReference(structured_name.entity_link_names[0])
        aggregated_dimension_lookup = self._semantic_manifest_lookup.aggregated_dimension_lookup
        if aggregated_dimension_lookup.find(entity_reference, structured_name.element_name) is not None:
            return True
        top_level_dimension_lookup = self._semantic_manifest_lookup.top_level_dimension_lookup
        if any(
            dimension.name == structured_name.element_name
            for dimension in top_level_dimension_lookup.get_for_query_entity(entity_reference.element_name)
        ):
            return True
        return any(
            StructuredLinkableSpecName(
                entity_link_names=(possible_entity_reference.element_name,), element_name=structured_name.element_name
            ).dunder_name
            in semantic_model_lookup.dimension_lookup.dimensions_by_dunder_name
            for possible_entity_reference in (
                entity_reference,
                *semantic_model_lookup.get_joined_entity_references(entity_reference),
            )
        )
