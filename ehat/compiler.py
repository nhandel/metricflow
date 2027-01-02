"""Compile metric queries to SQL without a connection to a warehouse."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, replace
from datetime import datetime
from functools import cached_property
from typing import Optional, Union

from ehat_semantics.dag.sequential_id import SequentialIdGenerator
from ehat_semantics.errors.error_classes import EhatException
from ehat_semantics.model.semantic_manifest_lookup import SemanticManifestLookup
from ehat_semantics.model.semantics.metric_lookup import MetricLookup
from ehat_semantics.model.semantics.semantic_model_helper import SemanticModelHelper
from ehat_semantics.model.semantics.simple_metric_input import SimpleMetricInput
from ehat_semantics.specs.dunder_column_association_resolver import DunderColumnAssociationResolver
from ehat_semantics.specs.entity_spec import EntitySpec
from ehat_semantics.specs.group_by_metric_spec import GroupByMetricSpec
from ehat_semantics.specs.instance_spec import LinkableInstanceSpec
from ehat_semantics.specs.linkable_spec_set import LinkableSpecSet
from ehat_semantics.specs.metric_spec import MetricSpec
from ehat_semantics.specs.query_spec import EhatQuerySpec
from ehat_semantics.specs.time_dimension_spec import TimeDimensionSpec
from ehat_semantics.sql.sql_table import SqlTable
from ehat_semantics.time.time_spine_source import TimeSpineSource
from ehat_semantics.toolkit.ehat_logging.lazy_formattable import LazyFormat

from ehat.compiler_errors import literal_free_errors
from ehat.compiler_models import (
    AffectedBucketsResult,
    ChangedDates,
    CompileResult,
    EhatQueryError,
    EmptySetBehavior,
    FilterMetricTimeGrain,
    GraphInspectionResult,
    ItemKind,
    NameAndGrain,
    QueryableNames,
    ReachableDimension,
    ReferencedRelation,
    ResolvedQuerySpec,
    ResolvedSavedQuery,
    SavedQueryExport,
    SavedQueryFilterItem,
    SavedQueryGroupBy,
    SavedQueryOrderBy,
    UnreachableDimension,
    ValidationIssue,
    ValidationResult,
)
from ehat.compiler_query_parser import CompilerQueryParser
from ehat.dataflow.builder.dataflow_plan_builder import DataflowPlanBuilder
from ehat.dataflow.builder.source_node import SourceNodeBuilder, SourceNodeSet
from ehat.dataflow.dataflow_plan import DataflowPlan
from ehat.dataflow.optimizer.dataflow_optimizer_factory import DataflowPlanOptimization
from ehat.dataset.convert_semantic_model import SemanticModelToDataSetConverter
from ehat.interval_mapper import ROLLUP_GRAINS, AffectedBucketMapper
from ehat.plan_conversion.to_sql_plan.dataflow_to_sql import DataflowToSqlPlanConverter
from ehat.plan_conversion.to_sql_plan.dataflow_to_subquery import DataflowNodeToSqlSubqueryVisitor
from ehat.plan_conversion.to_sql_plan.output_column_orderer import TypeGroupedOrderer
from ehat.protocols.sql_client import SqlEngine
from ehat.protocols.sql_engine_features import SqlEngineFeatures
from ehat.sql.render.big_query import BigQuerySqlPlanRenderer
from ehat.sql.render.clickhouse import ClickHouseSqlPlanRenderer
from ehat.sql.render.databricks import DatabricksSqlPlanRenderer
from ehat.sql.render.duckdb_renderer import DuckDbSqlPlanRenderer
from ehat.sql.render.postgres import PostgresSQLSqlPlanRenderer
from ehat.sql.render.redshift import RedshiftSqlPlanRenderer
from ehat.sql.render.snowflake import SnowflakeSqlPlanRenderer
from ehat.sql.render.sql_plan_renderer import SqlPlanRenderer
from ehat.sql.sql_table_collector import SqlTableCollector
from ehat_pydantic_shim import ValidationError
from ehat_semantic_interfaces.errors import ModelTransformError
from ehat_semantic_interfaces.implementations.project_configuration import PydanticProjectConfiguration
from ehat_semantic_interfaces.implementations.semantic_manifest import PydanticSemanticManifest
from ehat_semantic_interfaces.naming.keywords import METRIC_TIME_ELEMENT_NAME
from ehat_semantic_interfaces.parsing.parse_errors import find_parse_problems
from ehat_semantic_interfaces.protocols import SavedQuery
from ehat_semantic_interfaces.references import SemanticModelElementReference
from ehat_semantic_interfaces.transformations.semantic_manifest_transformer import PydanticSemanticManifestTransformer
from ehat_semantic_interfaces.type_enums import AggregationType, DimensionType, MetricType, TimeGranularity
from ehat_semantic_interfaces.validations.semantic_manifest_validator import SemanticManifestValidator
from ehat_semantic_interfaces.validations.validator_helpers import ValidationIssueLevel

logger = logging.getLogger(__name__)

_ENGINE_TO_RENDERER: Mapping[SqlEngine, type[SqlPlanRenderer]] = {
    SqlEngine.BIGQUERY: BigQuerySqlPlanRenderer,
    SqlEngine.CLICKHOUSE: ClickHouseSqlPlanRenderer,
    SqlEngine.DATABRICKS: DatabricksSqlPlanRenderer,
    SqlEngine.DUCKDB: DuckDbSqlPlanRenderer,
    SqlEngine.POSTGRES: PostgresSQLSqlPlanRenderer,
    SqlEngine.REDSHIFT: RedshiftSqlPlanRenderer,
    SqlEngine.SNOWFLAKE: SnowflakeSqlPlanRenderer,
}


@dataclass(frozen=True)
class _Planner:
    """The parts of ehat that plan queries on a valid manifest."""

    manifest: PydanticSemanticManifest
    lookup: SemanticManifestLookup
    query_parser: CompilerQueryParser
    source_node_builder: SourceNodeBuilder
    source_node_set: SourceNodeSet
    node_output_resolver: DataflowNodeToSqlSubqueryVisitor
    column_resolver: DunderColumnAssociationResolver
    sql_converter: DataflowToSqlPlanConverter

    @staticmethod
    def create(manifest: PydanticSemanticManifest) -> _Planner:
        lookup = SemanticManifestLookup(manifest)
        column_resolver = DunderColumnAssociationResolver()
        # Source nodes are in the plans of all queries, so their IDs must not overlap with the ones of a query.
        with SequentialIdGenerator.id_number_space(10000):
            converter = SemanticModelToDataSetConverter(column_resolver, lookup)
            source_node_builder = SourceNodeBuilder(column_resolver, lookup)
            source_node_set = source_node_builder.create_from_data_sets(
                [converter.create_sql_source_data_set(model.reference) for model in manifest.semantic_models]
            )
            node_output_resolver = DataflowNodeToSqlSubqueryVisitor(column_resolver, lookup)
            node_output_resolver.cache_output_data_sets(source_node_set.all_nodes)
        return _Planner(
            manifest=manifest,
            lookup=lookup,
            query_parser=CompilerQueryParser(lookup),
            source_node_builder=source_node_builder,
            source_node_set=source_node_set,
            node_output_resolver=node_output_resolver,
            column_resolver=column_resolver,
            sql_converter=DataflowToSqlPlanConverter(column_resolver, lookup),
        )

    def _plan_builder(self, engine_features: SqlEngineFeatures) -> DataflowPlanBuilder:
        # The builder caches nodes with their IDs, and the order of IDs can affect the SQL. A new one for each plan makes
        # the SQL independent of earlier queries.
        return DataflowPlanBuilder(
            source_node_set=self.source_node_set,
            semantic_manifest_lookup=self.lookup,
            node_output_resolver=self.node_output_resolver,
            column_association_resolver=self.column_resolver,
            source_node_builder=self.source_node_builder,
            engine_features=engine_features,
        )

    def build_plan(self, query_spec: EhatQuerySpec, sql_engine: SqlEngine) -> DataflowPlan:
        optimizations = DataflowPlanOptimization.default_optimizations(sql_engine.features)
        plan_builder = self._plan_builder(sql_engine.features)
        if query_spec.metric_specs:
            return plan_builder.build_plan(query_spec, optimizations=optimizations)
        return plan_builder.build_plan_for_distinct_values(query_spec, optimizations=optimizations)

    @literal_free_errors
    def check_query_without_metrics(self, query_spec: EhatQuerySpec, sql_engine: SqlEngine) -> None:
        """Raise an error for a query that only works with a metric.

        That's for dimensions with a `measure` and top-level dimensions. e.g. for `order__is_gift`, there has to be a table with
        the orders to list. The query parser doesn't check this. For other queries, this does nothing.
        """
        if query_spec.metric_specs:
            return
        filter_specs = (
            resolution.resolved_spec.spec
            for resolution in query_spec.filter_spec_resolution_lookup.spec_resolutions
            if resolution.resolved_spec is not None
        )
        if any(
            self.lookup.aggregated_dimension_lookup.find_for_spec(spec) is not None
            or self.lookup.top_level_dimension_lookup.find_for_spec(spec) is not None
            for spec in (*query_spec.linkable_specs.as_tuple, *filter_specs)
        ):
            self.build_plan(query_spec, sql_engine)

    def bucket_mapper(self, query_spec: EhatQuerySpec) -> AffectedBucketMapper:
        """The mapper needs the filters and joins that the optimizers can merge."""
        return AffectedBucketMapper(
            self._plan_builder(SqlEngineFeatures()).build_plan(query_spec, optimizations=frozenset()), self.manifest
        )

    def collection_models(self, query_spec: EhatQuerySpec) -> Set[str]:
        """Return the names of the models that are read to find the rows of an `EXISTS` or `EACH`.

        Models for dimensions with a `measure` are only included if such a row has them. Otherwise, they're in the plan.
        """
        matches = (
            *(resolution.match for resolution in query_spec.filter_spec_resolution_lookup.exists_resolutions),
            *(each.rows for each in query_spec.each_group_bys),
        )
        return {reference.semantic_model_name for match in matches for reference in match.model_references}


_LIVE_ONLY_REASON = "live_only_grouping"


class EhatCompiler:
    """Compiles queries on one semantic manifest to SQL in one dialect, without a connection to a warehouse.

    The manifest is validated when it's first needed. All methods except `validate()` raise an `EhatQueryError` if it
    isn't valid, or if the query isn't.
    """

    def __init__(self, manifest: PydanticSemanticManifest, dialect: Union[str, SqlEngine]) -> None:
        """Initializer.

        Args:
            manifest: The manifest, either as parsed or after the standard transformations.
            dialect: An engine or its name in any case, e.g. `duckdb`.
        """
        self._input_manifest = manifest
        self._parse_issue: Optional[ValidationIssue] = None
        match dialect:
            case SqlEngine():
                self._sql_engine = dialect
            case _:
                name_to_engine = {engine.value.lower(): engine for engine in SqlEngine}
                if dialect.lower() not in name_to_engine:
                    raise EhatQueryError("UNSUPPORTED_DIALECT_FEATURE", dialect, candidates=sorted(name_to_engine))
                self._sql_engine = name_to_engine[dialect.lower()]

    @classmethod
    def from_manifest_json(cls, raw_json: str, dialect: Union[str, SqlEngine]) -> EhatCompiler:
        """Create a compiler from the contents of a `semantic_manifest.json`.

        If the contents can't be parsed, `validate()` returns the reason, as it does for other problems with a manifest.
        """
        try:
            return cls(PydanticSemanticManifest.parse_raw(raw_json), dialect)
        except ValidationError as error:
            try:
                document = json.loads(raw_json)
            except ValueError:
                document = None
            detail = "\n".join(str(problem) for problem in find_parse_problems(error, document))
            issue = ValidationIssue("ERROR", "The manifest can't be parsed", context="", detail=detail)
        empty_manifest = PydanticSemanticManifest(
            semantic_models=[], metrics=[], project_configuration=PydanticProjectConfiguration()
        )
        compiler = cls(empty_manifest, dialect)
        compiler._parse_issue = issue
        return compiler

    @cached_property
    def _validation_and_planner(self) -> tuple[ValidationResult, Optional[_Planner]]:
        if self._parse_issue is not None:
            return ValidationResult((self._parse_issue,)), None
        validator = SemanticManifestValidator[PydanticSemanticManifest]()
        found_issues = validator.validate_semantic_manifest(self._input_manifest).all_issues
        planner = None
        build_issues: tuple[ValidationIssue, ...] = ()
        if not any(issue.level is ValidationIssueLevel.ERROR for issue in found_issues):
            try:
                manifest = PydanticSemanticManifestTransformer.transform(self._input_manifest)
                found_issues += validator.validate_semantic_manifest(manifest).all_issues
                if not any(issue.level is ValidationIssueLevel.ERROR for issue in found_issues):
                    planner = _Planner.create(manifest)
            except (ModelTransformError, EhatException) as error:
                # e.g. a metric has the name of a measure, or there's no time spine.
                message = "The manifest can't be used for queries"
                build_issues = (ValidationIssue("ERROR", message, context="", detail=str(error)),)
        issues = (
            ValidationIssue(
                level=issue.level.name,
                message=issue.message,
                context=issue.context.context_str().strip() if issue.context is not None else "",
                detail=issue.extra_detail,
            )
            for issue in found_issues
        )
        # Most issues are found both before and after the transformations.
        return ValidationResult(tuple(dict.fromkeys((*issues, *build_issues)))), planner

    def validate(self) -> ValidationResult:
        """Check the manifest in this process, before and after the standard transformations."""
        return self._validation_and_planner[0]

    @property
    def _planner(self) -> _Planner:
        planner = self._validation_and_planner[1]
        if planner is None:
            raise EhatQueryError("INVALID_MANIFEST")
        return planner

    def queryable_names(self) -> QueryableNames:
        """Return the names of all dimensions and entities. Not every metric can be grouped by each of them."""
        models = self._planner.manifest.semantic_models
        entity_names = {entity.role or entity.name for model in models for entity in model.entities}
        entity_names.update(model.primary_entity for model in models if model.primary_entity)
        entity_to_roles: dict[str, set[str]] = {}
        for entity in (entity for model in models for entity in model.entities):
            if entity.role:
                entity_to_roles.setdefault(entity.name, set()).add(entity.role)

        aggregated_dimension_lookup = self._planner.lookup.aggregated_dimension_lookup
        dimension_names: set[str] = set()
        time_dimension_to_grain = {METRIC_TIME_ELEMENT_NAME: TimeGranularity.DAY.value}
        for model in models:
            model_links = {link.element_name for link in SemanticModelHelper.entity_links_for_local_elements(model)}
            for dimension in model.dimensions:
                if dimension.measure is None:
                    links = model_links.union(*(entity_to_roles.get(link, ()) for link in model_links))
                else:
                    element = SemanticModelElementReference(model.name, dimension.name)
                    links = {link.element_name for link in aggregated_dimension_lookup.get_query_entities(element)}
                for name in (f"{link}__{dimension.name}" for link in links):
                    if dimension.type_params is None:
                        dimension_names.add(name)
                    else:
                        time_dimension_to_grain[name] = dimension.type_params.time_granularity.value
        top_level_dimension_lookup = self._planner.lookup.top_level_dimension_lookup
        dimension_names.update(
            f"{link.element_name}__{top_level_dimension.name}"
            for top_level_dimension in self._planner.manifest.dimensions
            for link in top_level_dimension_lookup.get_query_entities(top_level_dimension)
        )
        return QueryableNames(
            dimension_names=frozenset(dimension_names),
            entity_names=frozenset(entity_names),
            time_dimension_grains=tuple(NameAndGrain(*item) for item in sorted(time_dimension_to_grain.items())),
        )

    def saved_queries(self) -> tuple[ResolvedSavedQuery, ...]:
        """Resolve all saved queries. The ones that can't be used have an `unsupported_reason`."""
        return tuple(self._resolve_saved_query(saved_query) for saved_query in self._planner.manifest.saved_queries)

    def _resolve_saved_query(self, saved_query: SavedQuery) -> ResolvedSavedQuery:
        params = saved_query.query_params
        unresolved = ResolvedSavedQuery(
            name=saved_query.name,
            description=saved_query.description,
            metrics=(),
            group_by=(),
            where_filters=tuple(where.strip() for where in _filters(saved_query)),
            where_filter_items=(),
            order_by=(),
            limit=params.limit,
            exports=tuple(
                SavedQueryExport(
                    name=export.name,
                    export_as=export.config.export_as.value,
                    schema_name=export.config.schema_name,
                    alias=export.config.alias,
                )
                for export in saved_query.exports
            ),
        )
        try:
            spec = self._planner.query_parser.parse(
                params.metrics,
                params.group_by,
                _filters(saved_query),
                order_by=params.order_by or (),
                limit=params.limit,
            ).query_spec
            self._planner.check_query_without_metrics(spec, self._sql_engine)
        except EhatQueryError as error:
            return replace(unresolved, unsupported_reason=error.message)

        resolve_column = self._planner.column_resolver.resolve_spec
        filter_specs = [
            resolution.resolved_spec.spec
            for resolution in spec.filter_spec_resolution_lookup.spec_resolutions
            if resolution.resolved_spec is not None
        ]
        filter_items = [_kind_and_name(filter_spec) for filter_spec in filter_specs]
        # A metric in a filter or grouping is joined through these entities.
        for metric_spec in (
            *LinkableSpecSet.create_from_specs(filter_specs).group_by_metric_specs,
            *spec.group_by_metric_specs,
        ):
            filter_items.extend(("entity", link.element_name) for link in metric_spec.metric_subquery_entity_links)
        time_spec_to_grain_and_date_part: dict[LinkableInstanceSpec, tuple[Optional[str], Optional[str]]] = {
            time_spec: (time_spec.time_granularity_name, None)
            if time_spec.date_part is None
            else (None, time_spec.date_part.value)
            for time_spec in spec.time_dimension_specs
        }

        def _group_by_item(group_by_spec: LinkableInstanceSpec) -> SavedQueryGroupBy:
            kind, name = _kind_and_name(group_by_spec)
            grain, date_part = time_spec_to_grain_and_date_part.get(group_by_spec, (None, None))
            return SavedQueryGroupBy(kind, name, grain, date_part, resolve_column(group_by_spec).column_name)

        return replace(
            unresolved,
            metrics=tuple(metric_spec.element_name for metric_spec in spec.metric_specs),
            group_by=tuple(
                _group_by_item(group_by_spec)
                for group_by_spec in (
                    *spec.time_dimension_specs,
                    *spec.dimension_specs,
                    *spec.entity_specs,
                    *spec.group_by_metric_specs,
                )
            ),
            where_filter_items=tuple(SavedQueryFilterItem(*item) for item in dict.fromkeys(filter_items)),
            order_by=tuple(
                SavedQueryOrderBy(resolve_column(order_by.instance_spec).column_name, order_by.descending)
                for order_by in spec.order_by_specs
            ),
        )

    @literal_free_errors
    def resolve(
        self, metrics: Sequence[str], group_by: Sequence[str] = (), where: Sequence[str] = ()
    ) -> ResolvedQuerySpec:
        """Return what the names in a query refer to, without generating SQL.

        `filter_metric_time_grains` also has the filters in the definitions of the metrics.
        """
        query_spec = self._planner.query_parser.parse(metrics, group_by, where).query_spec
        base_metrics = self._base_metrics(spec.element_name for spec in query_spec.metric_specs)
        filter_grains = []
        for resolution in query_spec.filter_spec_resolution_lookup.spec_resolutions:
            item = resolution.resolved_spec
            if (
                item is not None
                and item.element_name == METRIC_TIME_ELEMENT_NAME
                and not item.entity_link_names
                and item.time_grain is not None
            ):
                names = tuple(
                    reference.element_name for reference in resolution.lookup_key.filter_location.metric_references
                )
                filter_grains.append(
                    FilterMetricTimeGrain(names, item.time_grain.name, _grains(self._base_metrics(names)))
                )
        return ResolvedQuerySpec(
            base_metric_names=tuple(sorted(metric.name for metric in base_metrics)),
            base_grains=_grains(base_metrics),
            group_by_grains=tuple(
                NameAndGrain(_kind_and_name(spec)[1], spec.time_granularity.name)
                for spec in query_spec.time_dimension_specs
                if spec.time_granularity is not None
            ),
            filter_metric_time_grains=tuple(dict.fromkeys(filter_grains)),
        )

    @literal_free_errors
    def compile(
        self,
        metrics: Sequence[str] = (),
        group_by: Sequence[str] = (),
        where: Sequence[str] = (),
        time_constraint_start: Optional[datetime] = None,
        time_constraint_end: Optional[datetime] = None,
        saved_query: Optional[str] = None,
    ) -> CompileResult:
        """Generate the SQL for a query. Without metrics, the query returns the distinct values of `group_by`.

        With a saved query, `metrics` and `group_by` must be empty and `where` is added to its filters. Its order and
        limit are not in the SQL, so that the caller can apply them after other operations.
        """
        logger.info(
            LazyFormat(
                "Compiling query",
                metrics=tuple(metrics),
                group_by=tuple(group_by),
                filter_count=len(where),
                saved_query=saved_query,
            )
        )
        if saved_query is not None:
            if metrics or group_by:
                raise EhatQueryError("INVALID_QUERY", saved_query)
            saved = self._saved_query(saved_query)
            metrics, group_by = saved.query_params.metrics, saved.query_params.group_by
            saved_filters = _filters(saved)
        else:
            saved_filters = ()

        # Start at the same IDs each time to get the same SQL.
        with SequentialIdGenerator.id_number_space(0):
            parse_result = self._planner.query_parser.parse(
                metrics,
                group_by,
                where,
                saved_filters=saved_filters,
                time_constraint_start=time_constraint_start,
                time_constraint_end=time_constraint_end,
            )
            query_spec = parse_result.query_spec
            sql_plan = self._planner.sql_converter.convert_to_sql_plan(
                sql_engine_type=self._sql_engine,
                dataflow_plan_node=self._planner.build_plan(query_spec, self._sql_engine).sink_node,
                output_column_orderer=TypeGroupedOrderer(query_spec.input_spec_order),
            ).sql_plan
            select_node = sql_plan.render_node.as_select_node
            assert select_node is not None, "The plan for a query should end with a SELECT"
            sql = _ENGINE_TO_RENDERER[self._sql_engine]().render_sql_plan(sql_plan).sql

            mapper = self._planner.bucket_mapper(query_spec) if query_spec.metric_specs else None
            full_rebuild_reason = (
                mapper.full_rebuild_reason if mapper and not _is_live_only(query_spec) else _LIVE_ONLY_REASON
            )
        return CompileResult(
            sql=sql,
            output_columns=tuple(column.column_alias for column in select_node.select_columns),
            referenced_relations=self._referenced_relations(
                SqlTableCollector(self._sql_engine).collect(sql_plan), mapper
            ),
            empty_set_behaviors=tuple(
                EmptySetBehavior(spec.element_name, self._on_empty(spec.element_name))
                for spec in query_spec.metric_specs
            ),
            partition_composable=full_rebuild_reason is None,
            warnings=(full_rebuild_reason,) if full_rebuild_reason is not None else (),
            other_paths=parse_result.other_paths,
        )

    def inspect_graph(self, metrics: Sequence[str], candidate_dims: Sequence[str]) -> GraphInspectionResult:
        """Return which of the candidate names all metrics can be grouped by."""
        reachable: list[ReachableDimension] = []
        unreachable: list[UnreachableDimension] = []
        for name in candidate_dims:
            try:
                query_spec = self._planner.query_parser.parse(metrics, (name,)).query_spec
                self._planner.check_query_without_metrics(query_spec, self._sql_engine)
            except EhatQueryError as error:
                if error.code == "INVALID_MANIFEST":
                    raise
                unreachable.append(UnreachableDimension(name, error.code, error.competing_paths))
                continue
            time_grains = self._rollup_grains(query_spec)
            if time_grains is None:
                unreachable.append(UnreachableDimension(name, "INVALID_DIMENSION", ()))
                continue
            (spec,) = query_spec.linkable_specs.as_tuple
            reachable.append(
                ReachableDimension(name, self._get_entity_path(query_spec.metric_specs, spec), time_grains)
            )
        return GraphInspectionResult(tuple(reachable), tuple(unreachable))

    def _get_entity_path(self, metric_specs: Sequence[MetricSpec], spec: LinkableInstanceSpec) -> tuple[str, ...]:
        """Return the entities that the first metric is joined by, e.g. `order` and `customer` for `customer__country`."""
        entity_names = tuple(link.element_name for link in spec.entity_links)
        if not metric_specs:
            return entity_names
        full_names = self._planner.lookup.metric_lookup.find_full_names(
            metric_specs[0].reference, (*entity_names, spec.element_name)
        )
        full_name = next(iter(full_names.values()))
        return entity_names if full_name is None else full_name[:-1]

    @literal_free_errors
    def map_affected_buckets(self, saved_query: str, changed_entries: Sequence[ChangedDates]) -> AffectedBucketsResult:
        """Return the `metric_time` periods in the result of a saved query that changes to fact tables affect.

        A saved query with a limit requires a full rebuild, since a change can move rows in or out of it.
        """
        saved = self._saved_query(saved_query)
        params = saved.query_params
        query_spec = self._planner.query_parser.parse(
            params.metrics,
            params.group_by,
            saved_filters=_filters(saved),
            order_by=params.order_by or (),
            limit=params.limit,
        ).query_spec
        if not query_spec.metric_specs or _is_live_only(query_spec):
            return AffectedBucketsResult(full_rebuild_required=True, reason=_LIVE_ONLY_REASON)
        grains = {
            spec.time_granularity.name
            for spec in query_spec.time_dimension_specs
            if spec.is_metric_time and spec.time_granularity is not None
        }
        if len(grains) != 1:
            reason = "missing_or_ambiguous_metric_time_partition_grain"
            return AffectedBucketsResult(full_rebuild_required=True, reason=reason)

        model_to_time_dimensions: dict[str, set[str]] = {}
        for metric in self._base_metrics(spec.element_name for spec in query_spec.metric_specs):
            model_to_time_dimensions.setdefault(metric.model_id.model_name, set()).add(metric.agg_time_dimension_name)
        return self._planner.bucket_mapper(query_spec).map_changes(
            changes=changed_entries,
            output_grain=grains.pop(),
            aggregation_time_dimensions=model_to_time_dimensions,
            collection_models=self._planner.collection_models(query_spec),
        )

    def _saved_query(self, name: str) -> SavedQuery:
        for saved_query in self._planner.manifest.saved_queries:
            if saved_query.name == name:
                return saved_query
        raise EhatQueryError("INVALID_QUERY", name)

    def _base_metrics(self, metric_names: Iterable[str]) -> Sequence[SimpleMetricInput]:
        """Return the simple metrics that the metrics are computed from."""
        manifest_objects = self._planner.lookup.manifest_object_lookup
        name_to_base_metric: dict[str, SimpleMetricInput] = {}
        visited: set[str] = set()
        pending = list(metric_names)
        while pending:
            name = pending.pop()
            if name in visited:
                continue
            visited.add(name)
            simple_metric = manifest_objects.simple_metric_name_to_input.get(name)
            if simple_metric is not None:
                name_to_base_metric[name] = simple_metric
            else:
                inputs = MetricLookup.metric_inputs(
                    manifest_objects.get_metric(name), include_conversion_metric_input=True
                )
                pending.extend(metric_input.name for metric_input in inputs)
        return tuple(name_to_base_metric.values())

    def _rollup_grains(self, query_spec: EhatQuerySpec) -> Optional[tuple[str, ...]]:
        """Return the grains that the queried time dimension can be grouped by, or None if its own grain is not one.

        e.g. `metric_time__month` is not valid for a metric with weekly dates, since weeks can span two months.
        """
        time_grains = [spec.time_granularity for spec in query_spec.time_dimension_specs if spec.time_granularity]
        if not time_grains:
            return ()
        grain = time_grains[0].name
        if time_grains[0].is_custom_granularity:
            return (grain,)
        rollups = ROLLUP_GRAINS.get(grain, (grain,))
        if query_spec.time_dimension_specs[0].is_metric_time:
            for base in _grains(self._base_metrics(spec.element_name for spec in query_spec.metric_specs)):
                rollups = tuple(rollup for rollup in rollups if rollup in ROLLUP_GRAINS.get(base, (base,)))
        return rollups if grain in rollups else None

    def _on_empty(self, metric_name: str) -> str:
        metric = self._planner.lookup.manifest_object_lookup.get_metric(metric_name)
        if metric.type in (MetricType.RATIO, MetricType.DERIVED, MetricType.CONVERSION):
            return "COMPUTED"
        # This is the metric itself, or the input of a cumulative metric.
        (simple_metric,) = self._base_metrics((metric_name,))
        fill_value = simple_metric.fill_nulls_with
        if fill_value is None:
            fill_value = metric.type_params.fill_nulls_with
        if fill_value == 0 or simple_metric.agg is AggregationType.COUNT_DISTINCT:
            return "ZERO"
        # A count is a sum of ones, so it's NULL too.
        return "NULL" if fill_value is None else f"FILL:{fill_value}"

    def _referenced_relations(
        self, relations: Sequence[str], mapper: Optional[AffectedBucketMapper]
    ) -> tuple[ReferencedRelation, ...]:
        """Add what the manifest says about each relation."""
        time_columns: dict[str, set[str]] = {}
        spine_relations: set[str] = set()
        for spine in TimeSpineSource.build_standard_time_spine_sources(self._planner.manifest).values():
            spine_relations.add(spine.sql_table.sql)
            time_columns.setdefault(spine.sql_table.sql, set()).add(spine.base_column)
        for model in self._planner.manifest.semantic_models:
            time_columns.setdefault(SqlTable.from_node_relation(model.node_relation).sql, set()).update(
                dimension.expr or dimension.name
                for dimension in model.dimensions
                if dimension.type is DimensionType.TIME and dimension.measure is None
            )
        fact_relations = {
            SqlTable.from_node_relation(model.node_relation).sql for model in (mapper.fact_models if mapper else ())
        }
        return tuple(
            ReferencedRelation(
                relation=relation,
                kind="fact"
                if relation in fact_relations
                else "time_spine"
                if relation in spine_relations
                else "dimension",
                time_columns=tuple(sorted(time_columns.get(relation, ()))),
            )
            for relation in relations
        )


def _filters(saved_query: SavedQuery) -> tuple[str, ...]:
    where = saved_query.query_params.where
    return tuple(where_filter.where_sql_template for where_filter in where.where_filters) if where is not None else ()


def _grains(metrics: Iterable[SimpleMetricInput]) -> tuple[str, ...]:
    """Return the distinct grains of the metrics' dates, from fine to coarse."""
    return tuple(grain.value for grain in sorted({metric.agg_time_dimension_grain for metric in metrics}))


def _is_live_only(query_spec: EhatQuerySpec) -> bool:
    """Whether the query has groups without a period, such as the month number, or depends on totals of a metric."""
    return bool(query_spec.group_by_metric_specs) or any(
        spec.date_part is not None for spec in query_spec.time_dimension_specs
    )


def _kind_and_name(spec: LinkableInstanceSpec) -> tuple[ItemKind, str]:
    """Return the name without a grain, e.g. `listing__created_at`."""
    match spec:
        case TimeDimensionSpec():
            return "time_dimension", "__".join((*(link.element_name for link in spec.entity_links), spec.element_name))
        case GroupByMetricSpec():
            return "metric", spec.element_name
        case EntitySpec():
            return "entity", spec.dunder_name
        case _:
            return "dimension", spec.dunder_name
