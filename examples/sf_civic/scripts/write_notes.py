#!/usr/bin/env python3
"""Write notes about the warehouse for an agent that asks in SQL, from the same definitions that ehat reads.

One page for each table and one for its metrics, made from the compact manifest and the column descriptions of the dbt
project, so that both ways of asking have the same words. Needs a built warehouse for the column types and row counts.

    hatch run dev-env:python examples/sf_civic/scripts/write_notes.py
"""

from __future__ import annotations

import argparse
import collections
import logging
import re
import shutil
from pathlib import Path
from typing import Any, Optional

import questions_lib as lib

logger = logging.getLogger(__name__)

README = """# San Francisco city data: how to calculate things

DuckDB, one file. `tables/` has one page for each table: its columns, keys and joins. `metrics/` has the agreed definition
of each metric, one page for each table. If a question matches a metric, use its definition. Otherwise calculate it from
the columns in the same spirit.

Rules:

- Join from the table with the events to the tables with one row for each key. Such a join never repeats a row.
- To combine numbers from two tables with events, add up each one by the same groups first, and then join the results with
  FULL OUTER JOIN.
- "By month" and so on means the date column of the metric. If a metric names no date column, use the one of its inputs.
- A row without a match in the joined table stays, with an empty name.
- To list dates without rows, join to `sf_civic_core.dim_time_spine`.
- If there are several ways to a place such as a neighborhood, the page of the table says which one is usual.

Tables:

"""

# How each aggregation is written in SQL.
AGGREGATIONS = {
    "sum": "SUM({})",
    "count": "COUNT({})",
    "count_distinct": "COUNT(DISTINCT {})",
    "average": "AVG({})",
    "min": "MIN({})",
    "max": "MAX({})",
    "median": "MEDIAN({})",
    "stddev": "STDDEV_SAMP({})",
    "any": "BOOL_OR({})",
    "max_by": "the {} of the last row",
    "min_by": "the {} of the first row",
}


class NotesWriter:
    """Turns the manifest into pages."""

    def __init__(self, database: Path) -> None:  # noqa: D107
        manifest = lib.transformed_manifest()
        self.models = {model.name: model for model in manifest.semantic_models}
        self.metrics = {metric.name: metric for metric in manifest.metrics}
        self.docs = lib.column_docs()
        self.calculated = lib.load_manifest().get("dimensions", [])
        self.connection = lib.connect(database)
        # For each entity, the models with one row for each of its values.
        self.entity_homes: dict[str, list[tuple[Any, Any]]] = collections.defaultdict(list)
        for model in self.models.values():
            for entity in model.entities:
                if entity.type.value in ("primary", "unique"):
                    self.entity_homes[entity.name].append((model, entity))

    @staticmethod
    def table(model: Any) -> str:
        """The name of a model's table, e.g. `sf_civic_core.fct_311_cases`."""
        return f"{model.node_relation.schema_name}.{model.node_relation.alias}"

    def column(self, name: str) -> str:
        """Where a dimension in a filter comes from, e.g. `fire_dispatch__unit_type` -> `fct_fire_ems_calls.unit_type`."""
        parts = name.split("__")
        if parts[0] == "metric_time":
            return "the date of the metric"
        dimension_name, entity_name = parts[-1], parts[-2] if len(parts) > 1 else ""
        for model, _ in self.entity_homes.get(entity_name, ()):
            for dimension in model.dimensions:
                if dimension.name == dimension_name:
                    expr = dimension.expr or dimension_name
                    alias = model.node_relation.alias
                    return f"{alias}.{expr}" if re.fullmatch(r"\w+", expr) else f"({expr}) in {alias}"
        return name

    def filter_text(self, where: Any) -> str:
        """A filter of the manifest with columns instead of the names in `{{ }}`."""
        if not where:
            return ""
        texts = []
        for item in where.where_filters:
            # e.g. {{ Dimension('weather_day__is_rainy_day') }} = 1
            text = re.sub(
                r"{{\s*(?:Time)?Dimension\(\s*'([^']+)'(?:\s*,\s*'(\w+)')?[^}]*}}",
                lambda m: self.column(m[1]) + (f" (by {m[2]})" if m[2] else ""),
                item.where_sql_template,
            )
            text = re.sub(
                r"{{\s*Metric\(\s*'([^']+)'\s*,\s*(?:group_by\s*=\s*)?(\[[^\]]*\])\s*\)\s*}}",
                lambda m: f"[metric {m[1]} for each {m[2]}]",
                text,
            )
            text = re.sub(r"{{\s*Entity\(\s*'([^']+)'\s*\)\s*}}", lambda m: m[1], text)
            texts.append(" ".join(text.split()))
        return " AND ".join(f"({text})" for text in texts)

    def metric_input(self, item: Any) -> str:
        """A metric that another metric uses, with its filter and offset."""
        text = f"`{item.name}`"
        where = self.filter_text(item.filter)
        if where:
            text += f" where {where}"
        if item.offset_window:
            count, grain = item.offset_window.count, item.offset_window.granularity
            text += f" of {count} {grain}{'s' if count != 1 else ''} earlier"
        if item.offset_to_grain:
            text += f" at the first day of the {item.offset_to_grain}"
        return text

    def aggregation(self, metric: Any) -> str:
        """The SQL of a metric that aggregates rows of one table."""
        params = metric.type_params.metric_aggregation_params
        model = self.models[params.semantic_model]
        expr = str(metric.type_params.expr or metric.name)
        aggregation = params.agg.value
        # ehat reads a count as a sum, e.g. `SUM(CASE WHEN ride_id IS NOT NULL THEN 1 ELSE 0 END)`.
        counted = re.fullmatch(r"CASE WHEN (.+) IS NOT NULL THEN 1 ELSE 0 END", expr, re.S)
        if aggregation == "percentile":
            function = "PERCENTILE_DISC" if params.agg_params.use_discrete_percentile else "PERCENTILE_CONT"
            sql = f"{function}({params.agg_params.percentile}) WITHIN GROUP (ORDER BY {expr})"
        elif aggregation == "sum" and counted:
            sql = f"COUNT({counted[1]})"
        else:
            sql = AGGREGATIONS[aggregation].format(expr)
        if aggregation in ("max_by", "min_by"):
            sql += f" by {params.agg_params.order_by}"
        date_name = params.agg_time_dimension or (model.defaults.agg_time_dimension if model.defaults else None)
        date = next((d.expr or d.name for d in model.dimensions if d.name == date_name), date_name)
        text = f"{sql} from `{self.table(model)}`, date column `{date}`"
        if params.where:
            text += f", only rows where {params.where}"
        text += "."
        non_additive = params.non_additive_dimension
        if non_additive:
            column = next((d.expr or d.name for d in model.dimensions if d.name == non_additive.name), non_additive.name)
            end = "latest" if non_additive.window_choice.value == "max" else "earliest"
            groups = non_additive.window_groupings
            text += (
                f" Semi-additive: don't add it up over time. In each period of the result use only the rows with the "
                f"{end} {column}" + (f" of each {', '.join(groups)}" if groups else "") + "."
            )
        if metric.type_params.join_to_timespine:
            text += " Dates without rows are listed too."
        if metric.type_params.fill_nulls_with is not None:
            text += f" Empty values become {metric.type_params.fill_nulls_with}."
        return text

    def definition(self, metric: Any) -> str:
        """How to calculate a metric."""
        params, kind = metric.type_params, metric.type.value
        where = self.filter_text(metric.filter)
        only = f" Only rows where {where}." if where else ""
        if kind == "simple":
            return self.aggregation(metric) + only
        if kind == "ratio":
            return (
                f"{self.metric_input(params.numerator)} / {self.metric_input(params.denominator)}. Empty if the "
                "denominator is 0 or empty. Calculate both for each group, then divide." + only
            )
        if kind == "derived":
            inputs = "; ".join(f"{item.alias or item.name} = {self.metric_input(item)}" for item in params.metrics)
            return f"{params.expr}, with {inputs}. Calculate each input for each group first." + only
        if kind == "cumulative":
            cumulative = params.cumulative_type_params
            window, grain = cumulative.window, cumulative.grain_to_date
            if window:
                how = f"over the last {window.count} {window.granularity}s, up to and including each day"
            elif grain:
                how = f"from the start of the {grain} up to and including each day"
            else:
                how = "over all time, up to and including each day"
            period = cumulative.period_agg.value if cumulative.period_agg else "first"
            base = self.metric_input(cumulative.metric)
            return f"Running calculation {how} of {base}. For a longer period than a day, the value of its {period} day." + only
        conversion = params.conversion_type_params
        window = conversion.window
        same = [
            f"`{item.base_property}` of the start and `{item.conversion_property}` of the conversion"
            for item in conversion.constant_properties or ()
        ]
        match = f" Only pairs with the same {'; the same '.join(same)}." if same else ""
        within = f" within {window.count} {window.granularity}s" if window else ""
        return (
            f"Conversion ({conversion.calculation.value}) for each {conversion.entity}{within}. "
            f"Starts: {self.metric_input(conversion.base_metric)}. "
            f"Conversions: {self.metric_input(conversion.conversion_metric)}." + match + only
        )

    def first_model(self, metric: Any) -> Any:
        """The model of a metric, or of the first metric that it uses."""
        params = metric.type_params
        if params.metric_aggregation_params:
            return self.models[params.metric_aggregation_params.semantic_model]
        if params.conversion_type_params:
            item = params.conversion_type_params.base_metric
        elif params.cumulative_type_params:
            item = params.cumulative_type_params.metric
        else:
            item = params.numerator or params.metrics[0]
        return self.first_model(self.metrics[item.name])

    def table_page(self, table: str, models: list[Any], description: str, has_metrics: bool) -> str:
        """The page of one table: columns, calculated dimensions, keys and joins."""
        schema, alias = table.split(".")
        column_descriptions = self.docs.get(alias, ("", {}))[1]
        number_of_rows = self.connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]  # type: ignore[index]
        lines = [f"# {table}", "", description, "", f"{number_of_rows:,} rows.", "", "## Columns", ""]
        columns = self.connection.execute(
            "SELECT column_name, data_type FROM information_schema.columns WHERE table_schema = ? AND table_name = ? "
            "ORDER BY ordinal_position",
            [schema, alias],
        ).fetchall()
        for name, data_type in columns:
            note = column_descriptions.get(name)
            lines.append(f"- `{name}` {data_type}" + (f": {note}" if note else ""))
        derived = {}
        for model in models:
            for dimension in model.dimensions:
                if dimension.measure:
                    derived[dimension.name] = f"per {dimension.entity}, calculated over these rows by `{dimension.measure}`"
                    measure = next(m for m in model.measures if m.name == dimension.measure)
                    derived[dimension.name] += f": `{measure.agg.value}` of `{measure.expr or measure.name}`"
                elif dimension.expr and not re.fullmatch(r"\w+", dimension.expr):
                    derived[dimension.name] = f"`{dimension.expr}`"
        if derived:
            lines += ["", "## Derived columns", ""] + [f"- {name}: {how}" for name, how in derived.items()]
        meanings = {
            dimension.name: dimension.description
            for model in models
            for dimension in model.dimensions
            if dimension.description
        }
        if meanings:
            lines += ["", "## What some columns mean", ""] + [f"- {name}: {text}" for name, text in meanings.items()]
        calculated = self.calculated_dimensions(models)
        if calculated:
            lines += ["", "## Calculated for each row of this table", ""] + calculated
        lines += ["", "## Keys and joins", ""] + self.joins(table, models)
        paths = self.usual_paths(models)
        if paths:
            lines += ["", "## The usual way from here, if there are several", ""] + paths
        if has_metrics:
            lines += ["", f"Metrics on this table: metrics/{alias}.md"]
        return "\n".join(lines) + "\n"

    def calculated_dimensions(self, models: list[Any]) -> list[str]:
        """The dimensions of `calculated_dimensions.yml` for the entities that these models have one row for."""
        keys = {e.name for model in models for e in model.entities if e.type.value in ("primary", "unique")}
        lines = []
        for item in self.calculated:
            if item["entity"] not in keys:
                continue
            uses = [*item.get("dimensions", ()), *item.get("metrics", ())]
            text = f"{item.get('description') or ''} `{item['expr']}`, from {', '.join(f'`{name}`' for name in uses)}."
            lines.append(f"- {item['name']}: {text.strip()}")
        return lines

    def joins(self, table: str, models: list[Any]) -> list[str]:
        """One line for each key of the table and for each other table that it joins to."""
        lines, seen = [], set()
        for model in models:
            for entity in model.entities:
                expr = entity.expr or entity.name
                if entity.type.value in ("primary", "unique") and (expr, table) not in seen:
                    seen.add((expr, table))
                    lines.append(f"- One row for each `{expr}`.")
                for other_model, other_entity in self.entity_homes.get(entity.name, ()):
                    other = self.table(other_model)
                    if other != table and (expr, other) not in seen:
                        seen.add((expr, other))
                        lines.append(f"- `{expr}` = `{other}.{other_entity.expr or other_entity.name}`")
        return lines

    @staticmethod
    def usual_paths(models: list[Any]) -> list[str]:
        """The join paths that `default_paths.yml` chooses."""
        lines = []
        for model in models:
            for entity in model.entities:
                for target in entity.default_path_to or ():
                    lines.append(f"- {target}: through `{entity.expr or entity.name}` ({entity.name})")
            for target in model.no_default_path_to or ():
                lines.append(f"- {target}: no usual way. Say which one is meant.")
        return list(dict.fromkeys(lines))

    def write(self, directory: Path) -> None:
        """Write the pages, and a first page that lists the tables."""
        readme = directory / "README.md"
        # Only earlier notes are replaced, so that a wrong `--out` doesn't delete other files.
        if directory.exists() and any(directory.iterdir()):
            if not (readme.is_file() and readme.read_text().startswith(README.splitlines()[0])):
                raise SystemExit(f"{directory} has other files. Give a new or empty folder, or one with earlier notes.")
            shutil.rmtree(directory)
        (directory / "tables").mkdir(parents=True)
        (directory / "metrics").mkdir()
        metrics_of_table: dict[str, list[Any]] = collections.defaultdict(list)
        for metric in self.metrics.values():
            metrics_of_table[self.table(self.first_model(metric))].append(metric)
        models_of_table: dict[str, list[Any]] = collections.defaultdict(list)
        for model in self.models.values():
            models_of_table[self.table(model)].append(model)

        index = []
        for table, models in sorted(models_of_table.items()):
            alias = table.split(".")[1]
            descriptions = [self.docs.get(alias, ("", {}))[0], *(model.description or "" for model in models)]
            description = max(descriptions, key=len)
            page = self.table_page(table, models, description, bool(metrics_of_table.get(table)))
            (directory / "tables" / f"{alias}.md").write_text(page)
            short: Optional[str] = description if len(description) <= 400 else description[:400] + "…"
            index.append(f"- `{table}`: {short}")
        for table, metrics in metrics_of_table.items():
            pages = [
                f"## {metric.name}\n\n{metric.label or ''}. {metric.description or ''}\n\n"
                f"Definition: {self.definition(metric)}\n"
                for metric in sorted(metrics, key=lambda metric: metric.name)
            ]
            (directory / "metrics" / f"{table.split('.')[1]}.md").write_text(
                f"# Metrics on {table}\n\n" + "\n".join(pages)
            )
        (directory / "README.md").write_text(README + "\n".join(index) + "\n")


def main() -> None:
    """Write the notes."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--database", type=Path, default=lib.DATABASE)
    parser.add_argument("--out", type=Path, default=lib.EXAMPLE_DIR / "data" / "notes", help="The folder is replaced.")
    arguments = parser.parse_args()
    NotesWriter(arguments.database).write(arguments.out)
    print(f"Wrote {arguments.out}")


if __name__ == "__main__":
    main()
