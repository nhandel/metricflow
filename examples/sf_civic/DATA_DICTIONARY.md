# `sf_civic` Data Dictionary & Engineering Reference

Comprehensive, code-linked reference for the **San Francisco Civic & Mobility Open-Data Warehouse** (`examples/sf_civic`). Every source, column, transformation rule, and semantic metric documented here maps directly to its implementation in this repository.

> Start with the [README](./README.md) to build the warehouse. The first nine sections describe the original models and shared infrastructure. [Section 10](#10-source-packs-26-tables-6-packs) maps the other 26 raw tables to the six packs. The full suite includes all 46 tables.

> Generate the interactive dbt lineage and catalog from the completed DuckDB build. Keep the output separate from the manifests the verifiers read.
> ```bash
> cd examples/sf_civic
> SF_CIVIC_DUCKDB_PATH="$PWD/data/sf_civic.duckdb" uv run dbt docs generate --project-dir dbt_project --profiles-dir dbt_project --target duckdb --target-path "$PWD/dbt_project/target/docs_duckdb"
> ```

---

## Table of Contents

1. [Warehouse Architecture & Lineage](#1-warehouse-architecture--lineage)
2. [External sources and ingestion](#2-external-sources-and-ingestion)
3. [Conformed Spine, Portability Macros & Normalization Rules](#3-conformed-spine-portability-macros--normalization-rules)
4. [Staging Layer (`sf_civic_stg`: 20 Views + 11 `int_*` Tables + 1 Seed)](#4-staging-layer-sf_civic_stg-20-views--11-int_-tables--1-seed)
5. [Core Dimensions (`sf_civic_core`: 17 Tables)](#5-core-dimensions-sf_civic_core-17-tables)
6. [Core Facts (`sf_civic_core`: 10 Tables)](#6-core-facts-sf_civic_core-10-tables)
7. [Marts, Downstream Views, Exposures & Singular Tests (`sf_civic_marts`)](#7-marts-downstream-views-exposures--singular-tests-sf_civic_marts)
8. [Semantic layer](#8-semantic-layer)
9. [Point-in-time loads and suites](#9-point-in-time-loads-and-suites)
10. [Source Packs (26 Tables, 6 Packs)](#10-source-packs-26-tables-6-packs)

---

## 1. Warehouse Architecture & Lineage

`sf_civic` runs identically on **2-Replica ClickHouse 25.12 + Keeper** (`join_use_nulls = 1`, `enable_extended_results_for_datetime_functions = 1`), **DuckDB**, and **PostgreSQL 17.5** via [`dbt_project/profiles.yml`](./dbt_project/profiles.yml) and [`dbt_project/dbt_project.yml`](./dbt_project/dbt_project.yml).

```mermaid
flowchart LR
    subgraph Sources["Original civic and mobility inputs"]
        DS["DataSF Socrata API (18 datasets, PDDL-1.0)"]
        NOAA["NOAA NCEI, SFO Airport (1 dataset, US Government Works)"]
        BW["Bay Wheels S3 (1 dataset, Lyft Bike License)"]
    end

    subgraph Raw["sf_civic_raw (20 MergeTree / DuckDB String Tables)"]
        RAW["raw_* Parquet -> Arrow Load (optional --as-of / --tick)"]
    end

    subgraph Stg["sf_civic_stg (20 Views + 11 int_* Tables + 1 Seed)"]
        STG["20 stg_* Views + 11 int_* Geo-Enrichment Tables (incl. int_311_cases): UTC Timestamps, Types, USPS & Surrogate Geo IDs"]
        SEED["sf_neighborhood_precincts (41 rows)"]
    end

    subgraph Core["sf_civic_core (27 Tables: 17 Dims + 10 Facts)"]
        SPINE["Conformed Spine: dim_geo_hierarchy, dim_street_blocks, dim_intersections, dim_neighborhoods (neighborhood_id), dim_supervisor_districts, dim_police_precincts (precinct_id), dim_tenants, dim_time_spine, dim_time_spine_hourly, dim_weather_daily"]
        AUXDIM["Domain & Conformance Dims: dim_addresses, dim_muni_stops, dim_muni_routes, dim_parking_meters, dim_businesses_scd2, dim_conformance_scd2, dim_conformance_scd2_overlap"]
        FACTS["10 Facts (tenant_id; 9 civic facts carry geo_id/start+end_geo_id + weather_date; conformance_edge_cases has neither): crashes, sfpd, 311, 311_backlog, fire_ems, parking, permits, evictions, bike_trips, conformance_edge_cases"]
    end

    subgraph Marts["sf_civic_marts (6 Tables + 1 View)"]
        LEG["6 legacy_mart_* Tables"]
        EXEC["exec_city_pulse_weekly View -> Exposure Dashboard"]
    end

    subgraph Sem["Semantic layer"]
        MF["Base project · 39 semantic models, 88 compiled metrics and 19 saved queries"]
    end

    DS --> RAW
    NOAA --> RAW
    BW --> RAW
    RAW --> STG
    STG --> SPINE
    SEED --> SPINE
    STG --> AUXDIM
    SPINE --> AUXDIM
    STG --> FACTS
    SPINE --> FACTS
    AUXDIM --> FACTS
    FACTS --> LEG
    SPINE --> LEG
    AUXDIM --> LEG
    LEG --> EXEC
    SPINE --> MF
    AUXDIM --> MF
    FACTS --> MF
```

### Schema & Materialization Summary

| Schema / Database | Materialization | Objects | Purpose |
| --- | --- | --- | --- |
| `sf_civic_raw` | Raw tables | 46 published datasets and two loader tables for coverage and precinct assignments | String columns and upstream values after projection, filtering and redaction |
| `sf_civic_stg` | 47 views + 29 intermediate tables + 2 seeds | `stg_*` and `int_*` | Types, keys, deduplication and geographic enrichment |
| `sf_civic_core` | 76 tables | 33 dimensions and 43 facts, plus a separate canary | Shared citywide and tenant models |
| `sf_civic_marts` | 12 tables and a view | `legacy_mart_*` and `exec_city_pulse_weekly` | Migration comparisons and downstream dependencies |

---

## 2. External sources and ingestion

Row totals per preset in this section are for all 46 tables; everything else describes the 20 original sources.

Source registry: [`sources_manifest.yml`](./sources_manifest.yml). Fetcher: [`scripts/fetch_raw.py`](./scripts/fetch_raw.py). Coverage reporter: [`scripts/source_coverage.py`](./scripts/source_coverage.py). Loaders: [`scripts/load_clickhouse.py`](./scripts/load_clickhouse.py), [`scripts/load_duckdb.py`](./scripts/load_duckdb.py), [`scripts/load_postgres.py`](./scripts/load_postgres.py), [`scripts/arrow_io.py`](./scripts/arrow_io.py).

### Preset Windows, Custom Date Windows & Caps (`sources_manifest.yml`)

| Preset / Mode | Date Window | Runaway `max_rows_per_fact` Ceiling | Large Dims (`raw_addresses`, `raw_businesses`) | Bay Wheels Months & Monthly Cap |
| --- | --- | ---: | --- | --- |
| `dev` | `2026-07-01` .. `2026-09-30` (Q3 2026, `1,253,389` rows) | 2,000,000 | Uncapped full pagination | `202607`..`202609` (15,000/mo) |
| `medium` | `2024-01-01` .. `2025-03-31` (15 months; includes 2024 leap year & full seasonal cycle) | 2,000,000 | Uncapped full pagination | `202401`..`202503` (25,000/mo) |
| `full` | `2024-01-01` .. `2025-12-31` (2 full years, `10,706,956` rows for scale & FinOps benchmarks) | 2,000,000 | Uncapped full pagination | `202401`..`202512` (100,000/mo; exact 2,400,000 rows) |
| `recent` | `2026-01-01` .. `2026-10-31` (2026 10-month live-tail slice, `1,909,311` rows, committed [`snapshots/manifest.recent.json`](./snapshots/manifest.recent.json)) | 2,000,000 | Uncapped full pagination | `202601`..`202610` (15,000/mo) |
| `full_through_2026` | `2024-01-01` .. `2026-10-31` (34 complete months across 2024–2026) | 2,000,000 | Uncapped full pagination | `202401`..`202610` (100,000/mo) |
| `--start-date` / `--end-date` | Arbitrary custom window bounded by `dim_time_spine` / `dim_time_spine_hourly` (**`2023-12-01..2028-12-31`**, validated fail-fast in `scripts/source_coverage.py`; defaults `--end-date` to today); isolates `data/raw/custom_*`, `sf_civic_custom_*.duckdb`, and `mf_totals_*_custom_*.json`; emits `_source_coverage.json` & `_sf_civic_source_coverage.parquet` atomically inside `LOCK_EX` | 2,000,000 | Uncapped full pagination | Calendar months spanning window (skips ONLY trailing unpublished `== current_month` on custom windows, with no day 1–10 prev-month exception; interior/closed months and single-month current-month-only windows fail closed rather than succeeding with 0 rides) |

The fetcher samples by minute or second within each day. It fails on repeated pages or truncation. It downloads into staging, verifies each file, then publishes the data and receipt under an exclusive lock. Loaders hold a shared lock while validating SHA-256 hashes and loading the same generation. If publication fails, the previous generation is restored. See [fetch_raw.py](./scripts/fetch_raw.py) and [arrow_io.py](./scripts/arrow_io.py).

Use `uv run python scripts/verify_snapshot.py --check-dev-in-full` to compare dev with `full_through_2026`. This checks keys on 41 tables and entire row multisets on six. The `full` and `medium` windows end in 2025, before dev starts. Fetch both overlapping windows from matching revisions. Upstream revisions can remove keys or change entire rows, while changes to non-key attributes are reported separately.

Custom dates keep the base preset's sampling rules and finance extracts. For example, an explicit date range with `--preset dev` still requests FY 2026 and FY 2027 where published. For historical finance, choose a preset covering the intended fiscal year and filter by that year. If a custom cache predates the Q3 change, run the same custom command online once to refresh its finance inputs before using `--offline`.

The Q3 snapshot covers 92 days of Bay Wheels, BART and parking payments, and two SFO months. There are no observations from the SFO feeds in September. Missing periods are not zero measurements.

The loaders recompute `sf_civic_raw._sf_civic_source_coverage` from the validated files even offline. `observed_days` counts dates with rows. `covered_days` counts dates for which the feed covers a complete day, including quiet days in the earthquake feed and excluding BART rollover-only hours. For snapshots without a daily coverage test, `covered_days` is null. For election sources, `first_publication_date` comes from the original file before the replay cutoff. It distinguishes an unpublished result from a missing row. A replay with no published rows is marked unproven in MetricFlow coverage.

### Original civic and mobility catalog

| Raw Table | Upstream Portal & ID / URL | License | Category | Date Filter Column | Primary Key | Ingest Subsampling, Geometry & PII Rules (`fetch_raw.py`) |
| --- | --- | --- | --- | --- | --- | --- |
| `raw_street_blocks` | DataSF [`3psu-pn9h`](https://data.sf.gov/resource/3psu-pn9h.json) | PDDL-1.0 | dimension | — | `cnn` | GeoJSON `line` flattened into arc-length 50% midpoint (`mid_lat`/`mid_lon`) + endpoints (`from_*`/`to_*`) |
| `raw_traffic_signals` | DataSF [`ybh5-27n2`](https://data.sf.gov/resource/ybh5-27n2.json) | PDDL-1.0 | dimension | — | `objectid` | Full fetch (up to `2,000,000` runaway cap) |
| `raw_addresses` | DataSF [`3mea-di5p`](https://data.sf.gov/resource/3mea-di5p.json) | PDDL-1.0 | large_dimension | — | `eas_address_id` | Uncapped full SF Enterprise Addressing System (`224,310` rows, ordered by `eas_address_id ASC`) |
| `raw_neighborhoods` | DataSF [`ajp5-b2md`](https://data.sf.gov/resource/ajp5-b2md.json) | PDDL-1.0 | dimension | — | `nhood` | Full 41 official SF Analysis Neighborhoods |
| `raw_supervisor_districts` | DataSF [`26cr-cadq`](https://data.sf.gov/resource/26cr-cadq.json) | PDDL-1.0 | dimension | — | `supdistpad` | Full 11 SF Supervisor Districts (**omits personal `supname` at ingest**) |
| `raw_police_precincts` | DataSF [`qgnn-b9vv`](https://data.sf.gov/resource/qgnn-b9vv.json) | PDDL-1.0 | dimension | — | `district` | Full 10 SFPD Police Districts |
| `raw_bike_network` | DataSF [`ygmz-vaxd`](https://data.sf.gov/resource/ygmz-vaxd.json) | PDDL-1.0 | dimension | — | `objectid` | Full fetch; `length` arrives in miles (converted `* 5280.0` in `stg_bike_network`) |
| `raw_muni_stops` | DataSF [`i28k-bkz6`](https://data.sf.gov/resource/i28k-bkz6.json) | PDDL-1.0 | dimension | — | `stopid` | Full fetch |
| `raw_muni_routes` | DataSF [`9exe-acju`](https://data.sf.gov/resource/9exe-acju.json) | PDDL-1.0 | dimension | — | `objectid` | Full fetch |
| `raw_parking_meters` | DataSF [`8vzz-qzz9`](https://data.sf.gov/resource/8vzz-qzz9.json) | PDDL-1.0 | dimension | — | `post_id` | Full fetch; natively carries `street_seg_ctrln_id` (block CNN) |
| `raw_businesses` | DataSF [`g8m3-pdis`](https://data.sf.gov/resource/g8m3-pdis.json) | PDDL-1.0 | large_dimension | `location_start/end_date` overlap | `uniqueid` | **Uncapped** for `city = 'San Francisco'` overlapping preset window (~102k-122k rows). **Strips PII** (`ownership_name`, `mailing_address_1`, `dba_name`); flattens `location` -> `latitude`/`longitude` |
| `raw_weather_daily` | [NOAA NCEI Access Data Service](https://www.ncei.noaa.gov/access/services/data/v1) | US-Government-Works | dimension | `weather_date` | `weather_date` | SFO Airport (station `USW00023234`); days are midnight to midnight PST; cloud cover derived from hourly METAR sky reports |
| `raw_traffic_crashes` | DataSF [`ubvf-ztfx`](https://data.sf.gov/resource/ubvf-ztfx.json) | PDDL-1.0 | fact | `collision_datetime` | `unique_id` | Full unsubsampled fetch within window |
| `raw_sfpd_incidents` | DataSF [`wg3w-h783`](https://data.sf.gov/resource/wg3w-h783.json) | PDDL-1.0 | fact | `incident_datetime` | `row_id` | Full unsubsampled fetch; offense-row grain (`COUNT(DISTINCT incident_id)` = police reports) |
| `raw_311_cases` | DataSF [`vw6y-z8j6`](https://data.sf.gov/resource/vw6y-z8j6.json) | PDDL-1.0 | fact | `requested_datetime` | `service_request_id` | Strictly nested subsample (`dev`: `mm<8` ⊂ `medium`: `mm<16` ⊂ `full`: `mm<32`, `fetch_raw.py`) plus 365-day pre-window open carry-in lookback (excludes cases open >365 days before window start) |
| `raw_fire_ems_calls` | DataSF [`nuek-vuh3`](https://data.sf.gov/resource/nuek-vuh3.json) | PDDL-1.0 | fact | `received_dttm` | `rowid` | Strictly nested subsample (`dev`: `mm<15` ⊂ `medium`: `mm<30` ⊂ `full`: unrestricted, `fetch_raw.py`). Flattens `case_location` -> `latitude`/`longitude` |
| `raw_parking_transactions` | DataSF [`imvp-dq3v`](https://data.sf.gov/resource/imvp-dq3v.json) | PDDL-1.0 | fact | `session_start_dt` | composite SHA-256 `txn_id` | Strictly nested subsample (`dev`: `mm=17, ss 1..15` ⊂ `medium`: `mm in (17,47), ss 1..15` ⊂ `full`: `mm in (7,17,27,37,47,57), ss 1..15`, `fetch_raw.py`) |
| `raw_building_permits` | DataSF [`i98e-djp9`](https://data.sf.gov/resource/i98e-djp9.json) | PDDL-1.0 | fact | `filed_date` | `record_id` | Unsubsampled; omits personal contact columns; flattens `location` -> `latitude`/`longitude` |
| `raw_evictions` | DataSF [`5cei-gny5`](https://data.sf.gov/resource/5cei-gny5.json) | PDDL-1.0 | fact | `file_date` | `eviction_id` | Unsubsampled; flattens `client_location` -> `latitude`/`longitude` |
| `raw_bike_trips` | [Bay Wheels S3](https://s3.amazonaws.com/baywheels-data) | Lyft Bike License (test-time download only; never committed) | fact | `started_at` | `ride_id` | Filtered strictly to each archive's `YYYY-MM` calendar month and SF bounding box (`37.70<=lat<=37.82`, `-122.52<=lng<=-122.35`), deterministically deduplicated on `ride_id` (keeping latest `started_at`/`ended_at`), ordered by `(crc32(ride_id), ride_id)` and capped per month (`15k`/`25k`/`100k`: exact `45,000` dev across 3 archives, exact `2,400,000` full across 24 archives; `archive_keys`, `archive_sha256s`, `capped`, and `deduped_rows` recorded in both `_fetch_receipt.json` and `snapshots/manifest*.json`) |

---

### Incremental models

The [dbt strategies](./dbt_project/macros/incremental.sql) reconcile 42 facts, 26 intermediate models and five changing dimensions by unique key. The other 44 tables include small reference dimensions, time spines and independent comparison marts. Staging and downstream views account for 48 models. The two seeds are separate.

Cases can close long after filing. An edited record can change dates, and a replay can remove the last row for a day. The sources supply snapshots, so the strategies compare every incoming row with the stored state, including nulls, and write just the differences. They save target writes, but they still scan the snapshot. A small unchanged run can take longer than a full refresh.

- DuckDB and PostgreSQL 17 use `MERGE`. They update changed rows, delete absent keys and insert new keys.
- The city supplies a single street-tree inventory. A new latest planting date changes the shared inventory date on every fact. The intermediate table holds only tree-level attributes.
- ClickHouse 25.12 groups the union of old rows (−1) and incoming rows (+1). Unchanged rows cancel out. The dbt `delete+insert` strategy stages the difference in `sf_civic_stg`, deletes old keys synchronously and inserts replacements. The two statements are not atomic. Keep one writer per target and rerun a failed build before serving it.
- `--full-refresh` replaces the relation. Use it after changing a model’s key or schema. Time Machine starts from a clean baseline and retains derived tables across T1–T4. At the end of the quarter and after deleting a day it compares every incremental table to its full SQL result in both directions, including duplicates.

#### Running individual builds

For development after loading the full dev suite, run an individual dbt build from `examples/sf_civic`. Keep the same connection environment as the loader.

```bash
export SF_CIVIC_DUCKDB_PATH="$PWD/data/sf_civic.duckdb"
vars="$(uv run python - <<'PYV'
import json, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from pack_registry import load_packs
from source_coverage import source_dbt_vars
print(json.dumps({
    **source_dbt_vars(Path("data/raw/dev"), "dev"),
    "sf_civic_pack_geo_models": [m for p in load_packs() for m in p.geo_intermediate_models],
}))
PYV
)"
build_civic() {
  uv run dbt build --project-dir dbt_project --profiles-dir dbt_project \
    --target "$1" --target-path "$PWD/dbt_project/target/$2" --vars "$vars" "${@:3}"
}
build_civic duckdb duckdb
build_civic clickhouse ch_r1
SF_CIVIC_CH_PORT="${SF_CIVIC_CH_REPLICA2_PORT:-18124}" build_civic clickhouse ch_r2
build_civic postgres postgres
```

Add `--full-refresh` to a call to force replacement.

## 3. Conformed Spine, Portability Macros & Normalization Rules

All cross-engine SQL helpers live in [`dbt_project/macros/compat.sql`](./dbt_project/macros/compat.sql).

### Portability Macros (`macros/compat.sql`)

| Macro | ClickHouse Implementation | DuckDB Implementation | Purpose & Edge Cases |
| --- | --- | --- | --- |
| `to_ts(expr)` | `toTimeZone(parseDateTime64BestEffortOrNull(toString(expr), 3, 'America/Los_Angeles'), 'UTC')` with fall-back DST fold=1 normalization | `timezone('America/Los_Angeles', try_cast(expr as timestamp))` bounded `1900..2299` | Parses timezone-naive SF local strings in `America/Los_Angeles` and normalizes to UTC so `diff_seconds` is exact across spring-forward (`2025-03-09`) and ambiguous autumn fall-back (`2024-11-03`, `2025-11-02`, resolved consistently to PST/UTC-8 across ClickHouse, DuckDB, and Postgres 17; verified by `assert_dst_fallback_parity.sql`). |
| `to_dt(expr)` | `toDate32OrNull(substring(toString(expr), 1, 10))` | `try_cast(substring(..., 1, 10) as date)` bounded `1900..2299` | Guarantees ClickHouse `Date32` bounds (`1900-01-01`..`2299-12-31`) match DuckDB identically. |
| `to_int(expr)` | `toInt64OrNull(replaceRegexpOne(trim(...), '\\.0+$', ''))` | Regex `^-?[0-9]+$` after stripping trailing `.0+`, then `try_cast(... as bigint)` | Safely parses float-formatted integer strings (`"12345.0"`) while rejecting scientific/malformed text. |
| `to_dbl(expr)` | `toFloat64OrNull(trim(...))` | `try_cast(expr as double)` | Safe floating-point parsing. |
| `diff_seconds(a, b)` | `dateDiff('second', a, b)` | `date_diff('second', a, b)` | Elapsed seconds between UTC timestamps. |
| `trunc_week(d)` | `toMonday(d)` | `cast(date_trunc('week', d) as date)` | Monday-anchored week start. |
| `trunc_month(d)` | `toStartOfMonth(d)` | `cast(date_trunc('month', d) as date)` | First calendar day of the month. |
| `add_days(d, n)` | `addDays(d, n)` | `cast(d + interval 'n day' as date)` | Calendar-day arithmetic (used for 30-day permit issuance and 4-week rolling joins). |
| `norm_str(expr)` / `norm_upper(expr)` | `nullIf(trim(BOTH ' \t\n\r' FROM toString(expr)), '')` / `upperUTF8(...)` | `nullif(trim(...), '')` / `upper(...)` | Consistent whitespace/empty-string -> `NULL` normalization. |
| `street_before_comma(expr)` | `splitByChar(',', ...)[1]` | `split_part(..., ',', 1)` | Strips `, SAN FRANCISCO, CA` suffixes from 311 addresses prior to EAS lookup. |
| `bool_flag(cond)` / `to_bool_flag(expr)` | `if(cond, 1, 0)` | `case when cond then 1 else 0 end` | Portable integer `1`/`0` flags (`true`/`1`/`y`/`yes`). |
| `date_spine_days(s, e)` | `numbers(dateDiff('day', s, e) + 1)` | `generate_series(date s, date e, interval '1 day')` | Generates `dim_time_spine` without external packages; fails at compile time if `s > e`. |
| `any_non_null(expr)` | `min(expr)` | `min(expr)` (identical on Postgres) | 100% deterministic non-null scalar aggregation inside `GROUP BY` across all 3 engines. |
| `geo_grid(coord)` | `CAST(floor(coord * 500.0 + 0.5) AS Nullable(Int64))` | `cast(floor(coord * 500.0 + 0.5) as bigint)` | `0.002` degree (~220m) spatial grid bucket. |
| `nearest_block_by_geo(...)` | 3x3 grid-neighbor join against `dim_street_blocks` ranked by `(dlat^2 + 0.624 * dlon^2) ASC, block_cnn ASC` | Identical SQL | Deterministic nearest-block snapping (`0.624 ~= cos^2(37.77 deg)` for SF latitude). |
| `norm_neighborhood(expr)` | Canonical `CASE` mapping | Identical SQL | Maps `Financial District/South Beach` -> `Financial District`; `Bayview District`/`Bayview Heights`/`Hunters Point` -> `Bayview Hunters Point`; `Crocker Amazon` -> `Excelsior`; nulls `None`/`NONE`/`N/A`/`San Francisco Bay`/`North Waterfront`. |
| `norm_precinct(expr)` | Uppercase + null-out `OUT OF SF`/`UNASSIGNED`/`NONE`/`N/A` | Identical SQL | Ensures 100% FK match against the 10 SFPD precincts. |

### Crash locations

Keep the reported intersection ID when present. When the report identifies an intersection but omits both ID and coordinates, use a street pair only if both street names match exactly and the block endpoints identify one unique intersection. Preserve `raw_intersection_cnn`. Midblock reports and ambiguous pairs receive no inferred intersection. In the Q3 snapshot 820 IDs came directly from the source, two were resolved by name and 42 remain unmapped.

### Conformed Entity Attribution & Precedence Rules

1. **Block Snapping (`block_cnn`):**
   - **Native CNN:** `dim_parking_meters` (`street_seg_ctrln_id`), `dim_addresses` (`cnn`), `fct_sfpd_incidents` (`cnn` checked against `dim_street_blocks` -> `dim_intersections` leg -> 3x3 geo).
   - **Intersection-to-Block Bridge:** `fct_traffic_crashes` maps `intersection_cnn` to `min(block_cnn)` across connected block legs, falling back to `nearest_block_by_geo()`.
   - **EAS Address + 3x3 Geo Fallback:** `fct_311_cases` (`street_address`), `fct_building_permits` (USPS-normalized address), and `dim_businesses_scd2` match `dim_addresses.normalized_address` -> `min(block_cnn)`, falling back to `nearest_block_by_geo()`.
   - **Pure 3x3 Geo Snapping:** `dim_muni_stops`, `fct_fire_ems_calls`, `fct_evictions`, and `fct_bike_trips` (both `start_*` and `end_*`) snap directly via `nearest_block_by_geo()`.
2. **Precinct Hierarchy (`precinct_id` -> `dim_police_precincts.precinct_name`):**
   - Fact's validated own SFPD precinct (when present on crashes, SFPD, 311) -> `dim_neighborhoods.primary_precinct_id` (derived from static seed [`seeds/sf_neighborhood_precincts.csv`](./dbt_project/seeds/sf_neighborhood_precincts.csv) joined to `dim_police_precincts`) -> snapped intersection/block `precinct_id`.
3. **Single-Source-of-Truth Tenant Assignment (`tenant_id`):**
   - Defined canonically in [`dim_supervisor_districts.sql`](./dbt_project/models/core/dim_supervisor_districts.sql) and [`dim_tenants.sql`](./dbt_project/models/core/dim_tenants.sql):
     - Districts `1, 2, 3, 4` -> `tenant_sf_north_west`
     - Districts `5, 6, 8, 9` -> `tenant_sf_central`
     - Districts `7, 10, 11` -> `tenant_sf_south`
     - Unmapped / NULL -> `tenant_sf_citywide`
   - Every fact and tenant-scoped dimension resolves `tenant_id` using the same non-citywide-first precedence:
     `supervisor_district -> neighborhood.primary_tenant_id -> snapped intersection/block tenant_id -> 'tenant_sf_citywide'`.

---

## 4. Staging Layer (`sf_civic_stg`: 20 Views + 11 `int_*` Tables + 1 Seed)

All 20 `stg_*` views live in [`dbt_project/models/staging/`](./dbt_project/models/staging/) (100% column-documented in [`models/staging/schema.yml`](./dbt_project/models/staging/schema.yml)), while all 11 `int_*` spatial-enrichment intermediate tables (`int_311_cases`, `int_311_open_backlog`, `int_bike_trips`, `int_building_permits`, `int_businesses_scd2`, `int_evictions`, `int_fire_ems_calls`, `int_muni_stops`, `int_parking_transactions`, `int_sfpd_incidents`, `int_traffic_crashes`) live in [`dbt_project/models/intermediate/`](./dbt_project/models/intermediate/) (100% column-documented in [`models/intermediate/schema.yml`](./dbt_project/models/intermediate/schema.yml) and materialized as tables in `sf_civic_stg`). Each `int_*` table resolves raw coordinates/addresses into `(block_cnn, neighborhood_id, precinct_id, supervisor_district_num)` and deterministic `geo_id` (`geo_surrogate_id(...)`) once, feeding both `dim_geo_hierarchy` and the lean `sf_civic_core` fact/dimension models.

| Staging View / Seed | Source Table | Key Transformations |
| --- | --- | --- |
| `sf_neighborhood_precincts` (seed) | [`seeds/sf_neighborhood_precincts.csv`](./dbt_project/seeds/sf_neighborhood_precincts.csv) | Static 41-row canonical mapping of SF Analysis Neighborhoods -> primary SFPD precinct (ensures determinism across light suites and `--as-of` ticks). |
| [`stg_street_blocks`](./dbt_project/models/staging/stg_street_blocks.sql) | `raw_street_blocks` | Parses CNNs, house ranges, mid/endpoint coords; `coalesce(analysis_neighborhood, nhood)`; filters non-null `block_cnn`. |
| [`stg_traffic_signals`](./dbt_project/models/staging/stg_traffic_signals.sql) | `raw_traffic_signals` | Parses `signal_object_id`, `intersection_cnn`, uppercased `aps`/`ped_signal`/`ped_actuat`/`caltrans` flags. |
| [`stg_addresses`](./dbt_project/models/staging/stg_addresses.sql) | `raw_addresses` | Uppercases `normalized_address`, parses `eas_address_id`, `block_cnn`, `supervisor_district_num`, coords. |
| [`stg_neighborhoods`](./dbt_project/models/staging/stg_neighborhoods.sql) | `raw_neighborhoods` | Normalizes 41 neighborhood names, `area_acres`, `area_sq_miles`. |
| [`stg_supervisor_districts`](./dbt_project/models/staging/stg_supervisor_districts.sql) | `raw_supervisor_districts` | Parses `supervisor_district_num` (1-11) and `district_label` (`supname` omitted at ingest). |
| [`stg_police_precincts`](./dbt_project/models/staging/stg_police_precincts.sql) | `raw_police_precincts` | Uppercases 10 precinct names, `company_code`, `shape_area`. |
| [`stg_bike_network`](./dbt_project/models/staging/stg_bike_network.sql) | `raw_bike_network` | Converts upstream `length` (miles) `* 5280.0` -> `segment_length_ft`; excludes `block_cnn` null or `0`. |
| [`stg_muni_stops`](./dbt_project/models/staging/stg_muni_stops.sql) | `raw_muni_stops` | Parses `muni_stop_id`, uppercased `on_street`/`at_street`, coords, `accessibility_mask`. |
| [`stg_muni_routes`](./dbt_project/models/staging/stg_muni_routes.sql) | `raw_muni_routes` | Parses `route_object_id`, `line_abbr`, `direction`, `pattern_id`, `route_sub_type`. |
| [`stg_parking_meters`](./dbt_project/models/staging/stg_parking_meters.sql) | `raw_parking_meters` | Maps `street_seg_ctrln_id` -> `block_cnn` (`0` nulled); uppercases `cap_color`, `meter_type`, `active_meter_flag`. |
| [`stg_businesses`](./dbt_project/models/staging/stg_businesses.sql) | `raw_businesses` | Derives opaque SHA-256 `business_location_id` surrogate (never concatenating masked identifiers verbatim); parses `dba_start/end_date`, `location_start/end_date` with `to_dt()`; parses `is_admin_closed` (`***Administratively Closed` -> `1`). |
| [`stg_weather_daily`](./dbt_project/models/staging/stg_weather_daily.sql) | `raw_weather_daily` | Parses `weather_date` and station measurements. Missing precipitation or cloud cover stays null. |
| [`stg_traffic_crashes`](./dbt_project/models/staging/stg_traffic_crashes.sql) | `raw_traffic_crashes` | LA->UTC `collision_ts` & `updated_ts`; coalesces `number_injured`/`number_killed` to `0`. |
| [`stg_sfpd_incidents`](./dbt_project/models/staging/stg_sfpd_incidents.sql) | `raw_sfpd_incidents` | LA->UTC `incident_ts` & `report_ts`; preserves multi-date `incident_date` vs `report_date`. |
| [`stg_311_cases`](./dbt_project/models/staging/stg_311_cases.sql) | `raw_311_cases` | LA->UTC `opened_ts`/`closed_ts`/`updated_ts`; extracts `street_address` via `street_before_comma()`. |
| [`stg_fire_ems_calls`](./dbt_project/models/staging/stg_fire_ems_calls.sql) | `raw_fire_ems_calls` | LA->UTC parsing of all 6 dispatch SLA timestamps; parses `is_als_unit` and `number_of_alarms`. |
| `stg_parking_transactions` | `raw_parking_transactions` | LA->UTC `session_start_ts`/`session_end_ts`; deterministic composite SHA-256 `txn_id` (zero dropped concurrent meter posts); `gross_paid_usd` as exact `DECIMAL(18,2)`. |
| [`int_311_cases`](./dbt_project/models/intermediate/int_311_cases.sql) | `stg_311_cases` | Shared address and 3x3 grid matching. For missing or (0, 0) coordinates, a named crossing must identify one intersection. All incident blocks must agree on neighborhood, both precincts, supervisor district and tenant. The case must agree on police and supervisor districts and any stated neighborhood. The lowest connected block CNN represents the crossing, as for crashes. This proxy never fills a missing neighborhood or changes a case’s tenant. The model also resolves surrogate `neighborhood_id`/`precinct_id`/`geo_id`, tenant resolution, and UTC `resolution_hours` in `dbt_project/models/intermediate/` feeding `dim_geo_hierarchy`, `fct_311_cases` (in-window), and `int_311_open_backlog` / `fct_311_open_backlog` (in-window + 365-day pre-window open carry-in). Companion `int_*` tables in [`dbt_project/models/intermediate/`](./dbt_project/models/intermediate/) follow the same pattern for all other civic core facts plus `dim_businesses_scd2` and `dim_muni_stops`. |
| [`stg_building_permits`](./dbt_project/models/staging/stg_building_permits.sql) | `raw_building_permits` | Lowercases `permit_status`; maps DBI 2-letter suffixes (`AV`->`AVE`, `BL`->`BLVD`, `WY`->`WAY`, etc.) to USPS standard and constructs `normalized_address`. |
| [`stg_evictions`](./dbt_project/models/staging/stg_evictions.sql) | `raw_evictions` | Parses `file_date` and 6 primary legal-ground boolean indicators (`is_non_payment`..`is_capital_improvement`). |
| [`stg_bike_trips`](./dbt_project/models/staging/stg_bike_trips.sql) | `raw_bike_trips` | LA->UTC `started_ts`/`ended_ts`; derives `is_electric_bike`; lowercases `rideable_type` & `rider_type`. |

---

## 5. Core Dimensions (`sf_civic_core`: 17 Tables)

All core models live in [`dbt_project/models/core/`](./dbt_project/models/core/) with complete schema & FK tests in [`models/core/schema.yml`](./dbt_project/models/core/schema.yml), [`models/semantic/time_spine.yml`](./dbt_project/models/semantic/time_spine.yml), and [`models/semantic/time_spine_hourly.yml`](./dbt_project/models/semantic/time_spine_hourly.yml).

| Model | Grain & PK | Columns | Key Business Logic & Code Reference |
| --- | --- | ---: | --- |
| [`dim_tenants`](./dbt_project/models/core/dim_tenants.sql) | 1 row per regional tenant (`tenant_id`, 4 rows) | 2 | Static union of `tenant_sf_north_west`, `tenant_sf_central`, `tenant_sf_south`, `tenant_sf_citywide` + `tenant_label`. |
| [`dim_time_spine`](./dbt_project/models/core/dim_time_spine.sql) | 1 row per calendar day (`date_day`) | 10 | Generated by `date_spine_days(sf_civic_spine_start, sf_civic_spine_end)` (`2023-12-01`..`2028-12-31`); adds `date_week` (Monday), `date_month`, `calendar_year`, `calendar_month`, `day_of_month`, and San Francisco fiscal-calendar columns (`fiscal_year` named for the year it ends in, `fiscal_quarter`, `fiscal_month_num`, `fiscal_year_start_date`; the year starts July 1). |
| [`dim_time_spine_hourly`](./dbt_project/models/core/dim_time_spine_hourly.sql) | 1 row per UTC hour (`date_hour`, `44,592` rows) | 3 | Cross-engine hourly time spine (`2023-12-01 00:00`..`2028-12-31 23:00` UTC) backing MetricFlow `hour`-granularity queries (`sq_mf_cov_hourly_ebikes_filtered`). |
| [`dim_geo_hierarchy`](./dbt_project/models/core/dim_geo_hierarchy.sql) | 1 row per distinct spatial tuple (`geo_id`) | 7 | Public spatial keys at five grains (block, neighborhood, police precinct, supervisor district or unknown). A block can also carry `election_precinct_id` when its voting precinct is unambiguous. See the field list in section 9. |
| [`dim_supervisor_districts`](./dbt_project/models/core/dim_supervisor_districts.sql) | 1 row per district (`supervisor_district_num`, 11 rows) | 3 | Deduplicates `stg_supervisor_districts` and maps Districts 1-11 -> `tenant_id` (`supname` omitted at ingest). |
| [`dim_police_precincts`](./dbt_project/models/core/dim_police_precincts.sql) | 1 row per SFPD precinct (surrogate PK `precinct_id`, 10 rows) | 4 | Deduplicates `stg_police_precincts` (`precinct_id`, display `precinct_name`, `company_code`, `shape_area`). |
| [`dim_neighborhoods`](./dbt_project/models/core/dim_neighborhoods.sql) | 1 row per SF Analysis Neighborhood (surrogate PK `neighborhood_id`, 41 rows) | 9 | Joins `stg_neighborhoods` with modal Supervisor District, `primary_precinct_id` (FK -> `dim_police_precincts`), `primary_tenant_id`, `neighborhood_geo_id` (FK -> `dim_geo_hierarchy` for `neighborhood_land_area` / `crashes_per_sq_mile`), and `boundary_effective_date` (`2023-12-01`). |
| [`dim_street_blocks`](./dbt_project/models/core/dim_street_blocks.sql) | 1 row per SF street block (`block_cnn`) | 38 | Central geospatial spine. Enriches blocks with highest-protection bike facility (`CLASS IV > CLASS I > CLASS II > CLASS III`), `has_bike_lane`, `has_protected_bike_lane`, `has_buffered_bike_lane`, `has_greenwave`, `bike_lane_length_ft`, deduplicated `parking_meter_count` & `active_parking_meter_count`, `geo_grid_lat`/`geo_grid_lon`, and validated surrogate FKs `neighborhood_id`, `precinct_id`, `supervisor_district_num`, `tenant_id`. `election_precinct_id` links unambiguous points to voting precincts. |
| [`dim_intersections`](./dbt_project/models/core/dim_intersections.sql) | 1 row per SF intersection (`intersection_cnn`) | 15 | Deterministic union of `dim_street_blocks` endpoints plus signal-only fallback nodes from `stg_traffic_signals` (zero fact dependencies). Carries surrogate FKs `neighborhood_id`, `precinct_id`, `supervisor_district_num`, `tenant_id`, `connected_block_legs`, and SFMTA signal/APS flags. |
| [`dim_addresses`](./dbt_project/models/core/dim_addresses.sql) | 1 row per EAS address (`eas_address_id`) | 15 | Validates `block_cnn` against `dim_street_blocks` and carries surrogate FKs `neighborhood_id`, `precinct_id`; tenant-scoped with address/parcel/coord PII nullify-masking. |
| [`dim_muni_stops`](./dbt_project/models/core/dim_muni_stops.sql) | 1 row per Muni stop (`muni_stop_id`) | 11 | Snaps every Muni stop to `geo_id` (FK -> `dim_geo_hierarchy`) via `int_muni_stops`; registered as standalone dimension semantic model `muni_stops`. Controller department MTA. |
| [`dim_muni_routes`](./dbt_project/models/core/dim_muni_routes.sql) | 1 row per route pattern (`route_object_id`) | 9 | Deduplicates `stg_muni_routes` (`route_name`, `line_abbr`, `direction`, `pattern_id`, `pattern_code`, `pattern_type`, `route_sub_type`); registered as standalone dimension semantic model `muni_routes`. Controller department MTA. |
| [`dim_parking_meters`](./dbt_project/models/core/dim_parking_meters.sql) | 1 row per meter post (`post_id`) | 17 | Active-first deduplication (`active_meter_flag = 'M'` prioritized), validated `block_cnn` & surrogate FKs `neighborhood_id`/`precinct_id`, `cap_color`, `meter_type`, `on_offstreet_type`, `pm_district_id`. Controller department MTA. |
| [`dim_businesses_scd2`](./dbt_project/models/core/dim_businesses_scd2.sql) | 1 row per business location (opaque SHA-256 `business_location_id`) | 19 | Real SCD2 validity windows (`dba_name` stripped at ingest; opaque SHA-256 `business_location_id` surrogate; `certificate_number` and `business_account_id` marked as personal data): separates raw nullable `source_start_date` (preserved prior to `1900-01-01` fallback or inverted-date clamping and used as `businesses_catalog.agg_time_dimension` so missing start dates stay in the `NULL` cohort rather than manufacturing Jan-1900 or clamped-date cohorts) from normalized SCD2 `valid_from_date`..`valid_to_date`, and exposes quality flags `has_missing_source_start_date` and `has_inverted_source_dates` alongside `is_currently_active`, `has_parking_tax`, `has_hotel_tax`, `is_admin_closed`. Linked to `dim_geo_hierarchy` via `geo_id`; registered as standalone SCD2 dimension model `businesses_scd2` plus measure-bearing companion `businesses_catalog` (`registered_businesses`, `currently_active_businesses` [`is_currently_active = 1` by nullable `source_start_date`, `= 101,858` on `dev`; use `monthly_active_businesses` for point-in-time SCD2 headcount], `parking_tax_businesses`, `hotel_tax_businesses`). |
| [`dim_weather_daily`](./dbt_project/models/core/dim_weather_daily.sql) | 1 row per calendar day (`weather_date`) | 8 | NOAA SFO Airport. Missing precipitation means `is_rainy_day` is null and `weather_regime` is `unknown`. At least 10 mm means `heavy_rain` and 2 to under 10 mm means `light_rain`. Drier days with at least 65% cloud cover are `foggy_overcast`, with less cloud `clear` and without a reading `unknown`. |
| [`dim_conformance_scd2`](./dbt_project/models/core/dim_conformance_scd2.sql) | 1 row per SCD2 version (`scd2_row_id`, natural key `biz_key`) | 7 | Deterministic multi-version SCD Type 2 conformance dimension (`biz_001`..`biz_004`) with mid-Q1 transitions (`2025-02-01`, `2025-02-15`, `2025-03-01`) exercising MetricFlow SCD2 temporal joins & entity-mart propagation. |
| [`dim_conformance_scd2_overlap`](./dbt_project/models/core/dim_conformance_scd2_overlap.sql) | 1 row per overlapping SCD2 version (`scd2_row_id`) | 7 | Deliberate overlapping-window SCD2 trap (`2025-01-01..2025-02-20` & `2025-02-10..NULL`) producing a 2x join fanout on `2025-02-15` for `key_probe` overlap detection. |

---

## 6. Core Facts (`sf_civic_core`: 10 Tables)

Every core fact table carries a non-null `tenant_id` (enforced by both dbt `accepted_values` tests and ClickHouse D12 row policies). All **9 civic domain core facts** left-join `dim_weather_daily` via a `weather_date` FK (cleanly allowing <=14 trailing custom-window NOAA lag days and 0-row weather-less light suites like `--suite housing`, where light suites build with `--indirect-selection cautious` so per-fact `relationships` tests pass directly on the selected suite models while `source_coverage.py` checks raw weather gaps on all runs and the 9-fact `assert_enrichment_integrity.sql` singular test runs on full-suite builds `dev`/`recent`/`full` to strictly fail on any interior weather gap, alongside 100% weather coverage enforcement on pinned presets) and carry a single normalized `geo_id` FK (`start_geo_id` + `end_geo_id` on `fct_bike_trips`) pointing to `dim_geo_hierarchy` instead of repeating `block_cnn`/`neighborhood_name`/`precinct_name`/`supervisor_district_num`. Synthetic `fct_conformance_edge_cases` carries `tenant_id` and `biz_key` (`dim_conformance_scd2`) and has **neither `geo_id` nor `weather_date`**.

| Fact Model | Grain & PK | Primary Time Column | Key Derived Columns & Business Logic |
| --- | --- | --- | --- |
| [`fct_traffic_crashes`](./dbt_project/models/core/fct_traffic_crashes.sql) | 1 row per Vision Zero injury crash (`crash_id`) | `collision_date` | Projects from `int_traffic_crashes`, which maps `raw_intersection_cnn` -> validated `intersection_cnn` and resolves `(block_cnn, neighborhood_id, precinct_id, supervisor_district_num)` via intersection leg + 3x3 geo into `geo_id` -> `dim_geo_hierarchy`; coalesces `updated_ts` (`data_updated_at -> collision_ts -> collision_date`) for `crashes_entity_mart`; derives `is_fatal_crash`, `involves_pedestrian`, `involves_cyclist`. |
| [`fct_sfpd_incidents`](./dbt_project/models/core/fct_sfpd_incidents.sql) | 1 row per offense code (`incident_row_id`); multi-row per `incident_id` | `incident_date` (also `report_date`) | Projects from `int_sfpd_incidents`, which computes UTC `report_delay_hours` (null if negative/missing) and resolves `raw_cnn` -> `intersection_cnn` + `geo_id` -> `dim_geo_hierarchy` (via street block, intersection leg, or 3x3 geo); canonical report count is `COUNT(DISTINCT incident_id)`. |
| [`fct_311_cases`](./dbt_project/models/core/fct_311_cases.sql) | 1 row per 311 service request (`case_id`) | `opened_date` (also `closed_date`, `updated_date`) | Projects in-window cases from `int_311_cases` (via `street_address`, the 3x3 grid or an unambiguous named crossing into `geo_id` -> `dim_geo_hierarchy`); derives `is_closed` (`closed_ts is not null`) and DST-safe UTC `resolution_hours` (`diff_seconds(opened_ts, closed_ts) / 3600.0`, null if inverted or open). |
| [`fct_311_open_backlog`](./dbt_project/models/core/fct_311_open_backlog.sql) | Dense daily snapshot at **`(snapshot_date, geo_id, tenant_id)`** (`backlog_snapshot_key`) | `snapshot_date` | `O(N + D*G)` sweep-line running sum in `int_311_open_backlog` over `(opened_date: +1, closed_date: -1)` excluding anomalous `closed_date < opened_date` cases (block-less `geo_id` grain). Left-joins `dim_weather_daily` so trailing NOAA publisher lag (up to 14 days) on custom windows leaves `weather_date` cleanly NULL without manufacturing weather rows (pinned presets enforce 100% weather coverage via `assert_311_backlog_recount` & `assert_enrichment_integrity`). **Semi-additive:** summable across geography on one `snapshot_date`, never across days. |
| [`fct_fire_ems_calls`](./dbt_project/models/core/fct_fire_ems_calls.sql) | 1 row per dispatched Fire/EMS unit (`dispatch_row_id`; shared `call_number`) | `call_date` | Projects from `int_fire_ems_calls` (3x3 geo snapping into `geo_id` -> `dim_geo_hierarchy`); computes UTC `dispatch_delay_seconds` (`received_ts -> dispatch_ts`) and `response_time_seconds` (`received_ts -> on_scene_ts`, null if negative/missing). |
| [`fct_parking_transactions`](./dbt_project/models/core/fct_parking_transactions.sql) | 1 row per meter payment (`txn_id`) | `session_date` | Projects from `int_parking_transactions`, joining `raw_post_id` -> `dim_parking_meters.post_id` -> `geo_id` -> `dim_geo_hierarchy`; derives UTC `paid_minutes` (`diff_seconds(session_start_ts, session_end_ts) / 60.0`) and `gross_paid_usd`. Note: `street_block_label` is an upstream display text label, NOT a spatial join key. |
| [`fct_building_permits`](./dbt_project/models/core/fct_building_permits.sql) | 1 row per DBI permit record (`permit_record_id`) | `filed_date` (also `approved_date`, `issued_date`) | Projects from `int_building_permits` (USPS `normalized_address` -> EAS + 3x3 geo into `geo_id` -> `dim_geo_hierarchy`); derives `is_issued`, `is_issued_within_30d` (`filed_date <= issued_date <= filed_date + 30d`), `effective_cost_usd` (`revised_cost_usd > 0 ? revised : estimated`), and DBI-type-aware `net_new_units` (types `1`/`2` new construction, type `6` demolition). |
| [`fct_evictions`](./dbt_project/models/core/fct_evictions.sql) | 1 row per Rent Board notice (`eviction_id`) | `file_date` | Projects from `int_evictions` (3x3 geo snapping into `geo_id` -> `dim_geo_hierarchy`); exposes 6 legal-ground flags (`is_non_payment`, `is_breach`, `is_nuisance`, `is_owner_move_in`, `is_ellis_act`, `is_capital_improvement`). |
| [`fct_bike_trips`](./dbt_project/models/core/fct_bike_trips.sql) | 1 row per Bay Wheels ride (`ride_id`) | `trip_date` (also `ended_date`) | Projects from `int_bike_trips`, snapping BOTH origin (`start_geo_id`) and destination (`end_geo_id`) -> `dim_geo_hierarchy` via 3x3 geo; derives `is_member_ride` and UTC `duration_seconds`; inherits `tenant_id` from origin location. |
| [`fct_conformance_edge_cases`](./dbt_project/models/core/fct_conformance_edge_cases.sql) | 1 row per boundary event (`edge_event_id`, 11 rows) | `event_date` | Synthetic conformance torture fixture (carries `tenant_id` and `biz_key`; **no `geo_id` or `weather_date`**): `NULL` vs `1970-01-01` (`is_null_date`), Date32 extremes (`1900-01-01`..`2299-12-31`), `>10^16` `DECIMAL(18,2)` overflow sum (`16,000,000,000,000,881.35`), escaping vectors (`O'Brien`, `C:\temp`, `50%_x!`), exact `2025-02-01` SCD2 transition with 2 same-day events (exposing 50.95ms naive AVG trap directly in `sq_conformance_edge_scd2_daily`), and `edge_10_cross_tenant_ref` RLS NULL test. |

---

## 7. Marts, Downstream Views, Exposures & Singular Tests (`sf_civic_marts`)

Documented natively in [`models/marts/schema.yml`](./dbt_project/models/marts/schema.yml) and [`models/marts/downstream/exposures.yml`](./dbt_project/models/marts/downstream/exposures.yml).

### Legacy Marts & Downstream View

| Model | Type | Grain | Source Core Models | Replacement saved query |
| --- | --- | --- | --- | --- |
| [`legacy_mart_block_safety_daily`](./dbt_project/models/marts/legacy/legacy_mart_block_safety_daily.sql) | `table` | `(metric_date, block_cnn, neighborhood_name, precinct_name, tenant_id)` | `fct_traffic_crashes`, `fct_sfpd_incidents`, `fct_311_cases`, `fct_fire_ems_calls`, `dim_geo_hierarchy`, `dim_neighborhoods`, `dim_police_precincts`, `dim_street_blocks`, `dim_weather_daily` | `block_safety_l1_daily` (`grain: aggregated`) |
| [`legacy_mart_transit_mobility_daily`](./dbt_project/models/marts/legacy/legacy_mart_transit_mobility_daily.sql) | `table` | `(metric_date, neighborhood_name, tenant_id)` | `fct_bike_trips`, `fct_parking_transactions`, `dim_geo_hierarchy`, `dim_neighborhoods`, `dim_weather_daily` | `transit_mobility_l1_daily` (`grain: aggregated`) |
| [`legacy_mart_311_sla_weekly`](./dbt_project/models/marts/legacy/legacy_mart_311_sla_weekly.sql) | `table` | `(metric_week, neighborhood_name, precinct_name, tenant_id)` | `fct_311_cases` (calendar-bounded 4-week rolling opens), `dim_geo_hierarchy`, `dim_neighborhoods`, `dim_police_precincts` | `sla_311_weekly` (`grain: aggregated`) |
| [`legacy_mart_open_backlog_monthly`](./dbt_project/models/marts/legacy/legacy_mart_open_backlog_monthly.sql) | `table` | `(metric_month, neighborhood_name, tenant_id)` | `fct_311_open_backlog` (month-end `max(snapshot_date)`), `dim_businesses_scd2` (point-in-time active), `dim_time_spine`, `dim_geo_hierarchy`, `dim_neighborhoods` | `sq_311_open_backlog_monthly` (semi-additive) |
| [`legacy_mart_crashes_enriched`](./dbt_project/models/marts/legacy/legacy_mart_crashes_enriched.sql) | `table` | `crash_id` | `fct_traffic_crashes`, `dim_geo_hierarchy`, `dim_neighborhoods`, `dim_police_precincts`, `dim_intersections`, `dim_street_blocks`, `dim_muni_stops`, `dim_weather_daily` | `crashes_entity_mart` (`grain: entity`) |
| [`legacy_mart_permit_conversion`](./dbt_project/models/marts/legacy/legacy_mart_permit_conversion.sql) | `table` | `(filed_month, neighborhood_name, tenant_id)` | `fct_building_permits`, `dim_geo_hierarchy`, `dim_neighborhoods` | Deliberate `full_rebuild_required` test |
| [`exec_city_pulse_weekly`](./dbt_project/models/marts/downstream/exec_city_pulse_weekly.sql) | `view` | `(report_week, neighborhood_name, tenant_id)` | `legacy_mart_block_safety_daily`, `legacy_mart_transit_mobility_daily`, `dim_neighborhoods` (pre-aggregated before join; zero fanout) | Consumed by exposure `sf_civic_executive_pulse_dashboard` |

### Singular dbt Tests (`19` tests in [`dbt_project/tests/`](./dbt_project/tests/))

- **Geo Hierarchy Integrity (2):** [`assert_geo_hierarchy_local_integrity.sql`](./dbt_project/tests/assert_geo_hierarchy_local_integrity.sql) (suite-safe local integrity check running on EVERY suite incl. `--suite muni`: verifies `dim_geo_hierarchy.geo_id` / `geo_grain` determinism & PK uniqueness, pure neighborhood-only `dim_neighborhoods.neighborhood_geo_id` rows `(NULL, neighborhood_id, NULL, NULL)`, and non-null `dim_neighborhoods.primary_precinct_id` -> `dim_police_precincts`) and [`assert_geo_hierarchy_consumer_parity.sql`](./dbt_project/tests/assert_geo_hierarchy_consumer_parity.sql) (full-suite consumer parity check verifying zero orphan `geo_id`s & exact 4-tuple equality across all 9 civic core facts incl. BOTH `start_geo_id` & `end_geo_id` on `fct_bike_trips`, `dim_businesses_scd2`, and `dim_muni_stops` vs their `int_*` sources, plus an independent `fct_fire_ems_calls` precinct attribution check).
- **Mart Parity (4):** [`assert_mart_parity_block_safety.sql`](./dbt_project/tests/assert_mart_parity_block_safety.sql), [`assert_mart_parity_transit_mobility.sql`](./dbt_project/tests/assert_mart_parity_transit_mobility.sql), [`assert_mart_parity_exec_pulse.sql`](./dbt_project/tests/assert_mart_parity_exec_pulse.sql), [`assert_mart_parity_crashes_enriched.sql`](./dbt_project/tests/assert_mart_parity_crashes_enriched.sql) — assert exact row-level & total agreement between marts/views and raw core facts.
- **Per-Fact Non-Negativity & Range Integrity (6):** `assert_nonneg_{311_cases, bike_trips, building_permits, fire_ems, parking_txns, traffic_crashes}.sql` — verify no negative counts, durations, revenues, or costs.
- **Reconciliation, Cast-Loss/Completeness/Monetary Plausibility, Time-Spine, Backlog, DST & Enrichment Integrity (5):** [`assert_raw_to_core_reconciliation.sql`](./dbt_project/tests/assert_raw_to_core_reconciliation.sql) (exact raw-to-core row counts, bidirectional key-set parity, and per-key value/attribute parity across all 8 real civic event facts + `int_311_cases`, paired with `verify_snapshot.py` cast-loss, completeness & fixed-point monetary plausibility checks), [`assert_311_backlog_recount.sql`](./dbt_project/tests/assert_311_backlog_recount.sql) (independent daily 311 open backlog recount & date-completeness check), [`assert_enrichment_integrity.sql`](./dbt_project/tests/assert_enrichment_integrity.sql) (runs on full-suite builds `dev`/`recent`/`full` — light suites build with `--indirect-selection cautious`, running per-fact `relationships` tests directly on selected suite models while `source_coverage.py` checks raw weather gaps on all runs — verifying zero NULL durations on valid timestamps, `weather_date IS NOT NULL` across all 9 civic domain facts for every row with `<event_date> <= max(dim_weather_daily.weather_date)` when `dim_weather_daily` is populated so interior weather gaps strictly fail while <=14 trailing custom-window lag days are cleanly allowed, and >=90% geo snapping coverage via `dim_geo_hierarchy`), [`assert_time_spine_complete.sql`](./dbt_project/tests/assert_time_spine_complete.sql) (exact 1,858-day time spine bounds & Monday week starts), and [`assert_dst_fallback_parity.sql`](./dbt_project/tests/assert_dst_fallback_parity.sql) (3-engine `America/Los_Angeles` fall-back DST parity on `2024-11-03` & `2025-11-02`).
- **SCD2 Validity & Non-Overlap (2):** [`assert_valid_business_scd2.sql`](./dbt_project/tests/assert_valid_business_scd2.sql) (`valid_from_date <= valid_to_date` across every row in `dim_businesses_scd2`) and [`assert_conformance_scd2_non_overlap.sql`](./dbt_project/tests/assert_conformance_scd2_non_overlap.sql) (zero overlapping windows in `dim_conformance_scd2`).

---

## 8. Semantic layer

Semantic definitions: [`sem_dimensions.yml`](./dbt_project/models/semantic/sem_dimensions.yml), [`sem_facts.yml`](./dbt_project/models/semantic/sem_facts.yml), [`sem_mf_coverage.yml`](./dbt_project/models/semantic/sem_mf_coverage.yml), [`metrics.yml`](./dbt_project/models/semantic/metrics.yml), [`metrics_mf_coverage.yml`](./dbt_project/models/semantic/metrics_mf_coverage.yml), [`saved_queries.yml`](./dbt_project/models/semantic/saved_queries.yml), [`saved_queries_exports.yml`](./dbt_project/models/semantic/saved_queries_exports.yml), [`saved_queries_mf_coverage.yml`](./dbt_project/models/semantic/saved_queries_mf_coverage.yml), [`time_spine.yml`](./dbt_project/models/semantic/time_spine.yml), [`time_spine_hourly.yml`](./dbt_project/models/semantic/time_spine_hourly.yml).

### 38 Semantic Models, 2-Hop `geo__*` Joins & Conformed Entities

- **16 Core Dimension Semantic Models (`sem_dimensions.yml`):** `tenants`, **`geo_hierarchy`** (`dim_geo_hierarchy`, primary entity `geo`, foreign entities `block`, `neighborhood`, `precinct`, `supervisor_district`), `street_blocks`, `intersections`, `neighborhoods`, **`neighborhood_land_area`** (`dim_neighborhoods.neighborhood_geo_id` = neighborhood-only tuple `(NULL, neighborhood_id, NULL, NULL)` -> `foreign: geo` for non-cyclic `crashes_per_sq_mile` density ratios with zero fabricated precinct/district denominators), `supervisor_districts`, `police_precincts`, `parking_meters`, `weather_daily`, `fiscal_calendar` (`dim_time_spine`, primary entity `fiscal_day`), standalone dimension models **`businesses_scd2`** (`natural: business_location`, `foreign: geo, tenant`), **`muni_stops`** (`primary: muni_stop`, `foreign: geo`), and **`muni_routes`** (`primary: muni_route`), measure-bearing **`businesses_catalog`** (`primary: business_catalog_record`, `foreign: geo, tenant`, `agg_time_dimension: source_start_date` — raw nullable source start date preventing manufactured Jan-1900 or clamped-date cohorts — exposing quality flags `has_missing_source_start_date` and `has_inverted_source_dates` alongside the 4 business catalog metrics over `dim_businesses_scd2`), and `conformance_scd2` (SCD Type II `primary_entity: conformance_biz`).
- **2-Hop `geo__*` Group-By Convention (9 Civic Domain Core Facts):** All **9 civic domain core facts** join through `geo_hierarchy` (`geo_id` / `start_geo_id`), exposing 2-hop MetricFlow group-by paths: `geo__neighborhood__neighborhood_name`, `geo__precinct__precinct_name`, `geo__block`, `geo__block__block_label`, `geo__block__street_name`, `geo__block__has_bike_lane`, and `geo__supervisor_district__district_label`. Synthetic `fct_conformance_edge_cases` (`conformance_edge_events`) has neither `geo_id` nor `weather_date` and joins only `conformance_scd2` and `tenants`.
- **11 Core Fact Semantic Models (`sem_facts.yml`):** `traffic_crashes`, `sfpd_incidents`, `cases_311`, `open_311_backlog`, `fire_ems_calls`, `parking_transactions`, `building_permits`, `permit_issuance_events`, `evictions`, `bike_trips`, `conformance_edge_events`.
- **11 Full-Coverage Extension Semantic Models (`sem_mf_coverage.yml`):** Covers `agg: median`, `agg: sum` of a condition, discrete percentile (`use_discrete_percentile: true`), `non_additive_dimension` with `window_choice: min` + `window_groupings: [geo]`, `offset_to_grain: month`, `fill_nulls_with: 0`, `join_to_timespine: true`, `is_partition: true` time dimensions, conversion metrics with `constant_properties: geo` & `calculation: conversions`, `type: unique` entity joins, `create_metric: true` shorthand (`evictions_non_payment_auto`), `hour`/`week`/`month` native granularities (`dim_time_spine_hourly`), 1- & 2-level nested derived-of-derived metrics, single- and dual-side filtered ratios, and saved-query `where:` filters.

Further features the definitions use:

| Feature | Example |
| --- | --- |
| Custom time grains | `metric_time__sf_fiscal_year` and `metric_time__sf_fiscal_quarter` group adopted spending budgets by year and daily parking revenue by quarter. Both return the start of the period. July 1, 2026 starts FY 2027. |
| Cumulative period average | `average_daily_311_backlog` averages end-of-day open 311 counts over the dates in each period. Daily snapshots include zero counts, even for lightly used locations. |
| Filtered derived input | `mobile_311_share` divides mobile submissions by all 311 submissions. Only the numerator has an input filter. |
| Native time grains | Property tax rolls use `year`. Development snapshots use `quarter`. |
| Ordered saved query with a limit | `sq_311_top_services` ranks ten service names by 311 cases and breaks ties alphabetically. The most common service in Q3 was Street and Sidewalk Cleaning with 11,039 requests. |

### Base metrics (91 manifest metrics and six generated from measures)

ehat compiles the discrete fire-response percentile on DuckDB, PostgreSQL and Snowflake. ClickHouse, Databricks and Redshift have no exact discrete percentile, so ehat refuses this metric there.

| Class | Metric Name | Formula / Measure | Backing Semantic Model | Rollup / Cache Semantics |
| --- | --- | --- | --- | --- |
| **Simple — Core Civic (22)** | `traffic_crashes` | `COUNT(crash_id)` | `traffic_crashes` | Fully additive |
| | `traffic_injuries` | `SUM(number_injured)` | `traffic_crashes` | Fully additive |
| | `traffic_fatalities` | `SUM(number_killed)` | `traffic_crashes` | Fully additive |
| | `pedestrian_crashes` | `SUM(involves_pedestrian)` | `traffic_crashes` | Fully additive |
| | `cyclist_crashes` | `SUM(involves_cyclist)` | `traffic_crashes` | Fully additive |
| | `sfpd_incidents` | `COUNT(DISTINCT incident_id)` | `sfpd_incidents` | Distinct-count (non-re-aggregatable without HLL/exact grain) |
| | `cases_311_opened` | `COUNT(case_id)` | `cases_311` | Fully additive |
| | `cases_311_closed` | `SUM(is_closed)` | `cases_311` | Fully additive |
| | `cases_311_resolution_seconds_total` | `SUM(resolution_seconds)` | `cases_311` | Exact elapsed time |
| | `cases_311_resolved_timed` | `COUNT(resolution_hours)` | `cases_311` | Additive denominator |
| | `fire_ems_dispatches` | `COUNT(dispatch_row_id)` | `fire_ems_calls` | Fully additive |
| | `fire_response_seconds_total` | `SUM(response_time_seconds)` | `fire_ems_calls` | Additive numerator |
| | `fire_response_timed` | `COUNT(response_time_seconds)` | `fire_ems_calls` | Additive denominator |
| | `parking_revenue_usd` | `SUM(gross_paid_usd)` | `parking_transactions` | Fully additive |
| | `parking_transactions` | `COUNT(txn_id)` | `parking_transactions` | Fully additive |
| | `bike_rides` | `COUNT(ride_id)` | `bike_trips` | Fully additive |
| | `electric_bike_rides` | `SUM(is_electric_bike)` | `bike_trips` | Fully additive |
| | `member_bike_rides` | `SUM(is_member_ride)` | `bike_trips` | Fully additive |
| | `permits_filed` | `COUNT(permit_record_id)` | `building_permits` | Fully additive |
| | `permits_issued_30d` | `SUM(is_issued_within_30d)` | `building_permits` | Fully additive |
| | `permit_effective_cost_usd` | `SUM(effective_cost_usd)` | `building_permits` | Fully additive |
| | `eviction_notices` | `COUNT(eviction_id)` | `evictions` | Fully additive |
| **Simple — Business Catalog (4)** | `registered_businesses` | `COUNT(business_location_id)` (`registered_businesses_count`) | `businesses_catalog` | Fully additive by nullable `source_start_date` (missing dates stay in `NULL`; exposes `has_missing_source_start_date`, `has_inverted_source_dates`) |
| | `currently_active_businesses` | `SUM(is_currently_active)` (`active_businesses_count`) | `businesses_catalog` | By nullable registration `source_start_date` (no Jan-1900/clamped-date cohort shifts); **NOT** point-in-time SCD2 headcount (use `monthly_active_businesses`) |
| | `parking_tax_businesses` | `SUM(has_parking_tax)` (`parking_tax_businesses_count`) | `businesses_catalog` | Fully additive by nullable `source_start_date` |
| | `hotel_tax_businesses` | `SUM(has_hotel_tax)` (`hotel_tax_businesses_count`) | `businesses_catalog` | Fully additive by nullable `source_start_date` |
| **Derived (3)** | `cases_311_resolution_hours_total` | `cases_311_resolution_seconds_total / 3600.0` | `cases_311` | Convert once per group to avoid floating-point summation errors |
| | `classic_bike_rides` | `bike_rides - electric_bike_rides` | `bike_trips` | Rollup-safe |
| | `cases_311_unclosed` | `cases_311_opened - cases_311_closed` | `cases_311` | Rollup-safe |
| **Ratio (7)** | `electric_bike_share` | `electric_bike_rides / bike_rides` | `bike_trips` | Decomposed sum/count (L1->L2 rollup-safe) |
| | `cases_311_closure_rate` | `cases_311_closed / cases_311_opened` | `cases_311` | Decomposed sum/count |
| | `avg_311_resolution_hours` | `cases_311_resolution_hours_total / cases_311_resolved_timed` | `cases_311` | Decomposed sum/count |
| | `avg_fire_response_seconds` | `fire_response_seconds_total / fire_response_timed` | `fire_ems_calls` | Decomposed sum/count |
| | `avg_parking_revenue_per_txn` | `parking_revenue_usd / parking_transactions` | `parking_transactions` | Decomposed sum/count |
| | `pedestrian_crash_share` | `pedestrian_crashes / traffic_crashes` | `traffic_crashes` | Decomposed sum/count |
| | `permit_30d_issuance_rate` | `permits_issued_30d / permits_filed` | `building_permits` | Decomposed sum/count (inclusive `<= 30d`) |
| **Bounded Cumulative (2)** | `rolling_7d_cases_311` | `cases_311_opened_count` (`window: 7 days`, `period_agg: last`) | `cases_311` | Bounded time-spine dependency (`summable: false`) |
| | `rolling_28d_bike_rides` | `bike_ride_count` (`window: 28 days`, `period_agg: last`) | `bike_trips` | Bounded time-spine dependency (`summable: false`) |
| **Period-to-Date (1)** | `mtd_parking_revenue_usd` | `parking_revenue_usd_sum` (`grain_to_date: month`, `period_agg: last`) | `parking_transactions` | Month-bounded incremental (`summable: false`) |
| **MoM Offset (2)** | `parking_revenue_prev_month` | `parking_revenue_usd` (`offset_window: 1 month`) | `parking_transactions` | Tests Feb 28 <-> Mar 31 calendar irreversibility |
| | `parking_revenue_mom_change` | `parking_revenue_usd - prev_month_rev` | `parking_transactions` | Calendar-offset derived |
| **Semi-Additive (1)** | `ending_open_311_backlog` | `open_311_cases_snapshot` (`non_additive_dimension: snapshot_date, max`) | `open_311_backlog` | Annotated with 12 `meta.ehat_server.non_additive_dims` (`metric_time*` + `backlog_snapshot__snapshot_date*`) |
| **Unbounded Cumulative (1)** | `all_time_parking_revenue_usd` | `parking_revenue_usd_sum` (`period_agg: last`, unbounded) | `parking_transactions` | Deliberately classified `full_rebuild_required` |
| **Rollup Traps & Percentile (5)** | `avg_fire_response_seconds_direct`, `min_fire_response_seconds`, `max_fire_response_seconds`, `fire_response_seconds_p90`, `max_bike_duration_seconds` | Direct `AVG`/`MIN`/`MAX` + exact continuous R-7 `P90` | `fire_ems_calls`, `bike_trips` | Direct `AVG` & `P90` non-rollup-safe |
| **Filtered & Mixed-Grain (4)** | `fatal_or_severe_crashes`, `rainy_day_bike_rides`, `neighborhood_area_sq_miles`, `crashes_per_sq_mile` | Filtered simple metrics + cumulative dim-measure (`neighborhood_area_sq_miles_base`) & neighborhood-only density ratio (`located_traffic_crashes / neighborhood_area_sq_miles`) | `traffic_crashes`, `bike_trips`, **`neighborhood_land_area`** | `crashes_per_sq_mile` numerator (`located_traffic_crashes`) excludes `citywide_unknown` so even NULL grouping buckets produce zero fabricated densities across unsupported grains (`precinct`, `supervisor_district`, `street_name`); declares `supported_group_by_dims: ["metric_time", "geo__neighborhood__neighborhood_name"]` over neighborhood-only `neighborhood_geo_id` |
| **Conversion & `Metric()` Filter (2)** | `permit_30d_conversion_rate`, `high_volume_geo_crashes` | 30d exclusive bounded conversion; `geo_grain != 'citywide_unknown' AND Metric('traffic_crashes', group_by=['geo']) >= 2` | `building_permits`, `permit_issuance_events`, `traffic_crashes` | Deliberately classified `full_rebuild_required` |
| **Conformance Edge & SCD2 (4)** | `edge_event_count`, `edge_amount_usd_total`, `edge_latency_ms_avg`, `edge_latency_ms_max` | SCD2 temporal join + `>10^16` Decimal overflow + direct AVG | `conformance_edge_events`, `conformance_scd2` | `store_rollup_states: false` on `sq_conformance_edge_scd2_daily` |
| **Upgrade 3 Coverage — Aggs & Percentiles (4)** | `median_fire_response_seconds`, `median_311_resolution_hours`, `cases_311_closed_bool`, `fire_response_seconds_p90_discrete` | `agg: median` (continuous R-7), `agg: sum` of a condition (`is_closed = 1`), `use_discrete_percentile: true` (`PERCENTILE_DISC`) | `fire_ems_calls_mf_ext`, `cases_311_mf_ext` | ClickHouse uses the same discrete rank as DuckDB and PostgreSQL for non-null inputs. |
| **Upgrade 3 Coverage — Semi-Additive, Offsets & Time-Spine Fill (6)** | `opening_open_311_backlog_by_geo`, `parking_revenue_month_start`, `parking_revenue_vs_month_start`, `eviction_notices_zero_filled`, `eviction_notices_timespine_filled`, `eviction_notices_2_days_earlier` | `window_choice: min` + `window_groupings: [geo]`; `offset_to_grain: month`; `fill_nulls_with: 0` & `join_to_timespine: true` | `open_311_backlog_mf_ext`, `parking_transactions`, `evictions` | Semi-additive, grain-offset & outer time-spine zero-fill |
| **Upgrade 3 Coverage — Conversion & Unique Entity (2)** | `permit_30d_conversions_same_geo`, `parking_txns_via_unique_meter` | Bounded 30d `calculation: conversions` with `constant_properties: geo` excluding `citywide_unknown`; `type: unique` entity join | `permit_filings_cov_ext`, `permit_issuances_cov_ext`, `parking_txns_unique_ext`, `parking_meters_unique_ext` | `permit_30d_conversions_same_geo` is `full_rebuild_required`; unique-entity join is additive |
| **Upgrade 3 Coverage — Non-Day Granularities (5)** | `hourly_bike_rides`, `hourly_bike_rides_timespine_filled`, `weekly_pulse_crashes`, `weekly_pulse_bike_rides`, `monthly_active_businesses` | Native `hour` (`dim_time_spine_hourly`), `week` (`exec_city_pulse_weekly`), and `month` (`legacy_mart_open_backlog_monthly` point-in-time active businesses) | `bike_trips_hourly`, `city_pulse_weekly_mf`, `open_backlog_monthly_mf` | Exercises non-day granularities & point-in-time SCD2 monthly headcount |
| **Upgrade 3 Coverage — Nested Derived & Filtered Ratios (5)** | `net_ebike_minus_classic_rides`, `safety_311_pressure_index`, `ebike_spread_per_classic_ride`, `rainy_day_bike_ride_share`, `severe_crash_share_of_dark_crashes` | 1- & 2-level derived-of-derived metrics + single- and dual-side filtered ratios | `bike_trips`, `cases_311`, `traffic_crashes`, `weather_daily` | Derived-of-derived & filtered-ratio compilation |
| **Running totals: other periods and distinct values (5)** | `rolling_7d_cases_311_average`, `rolling_7d_cases_311_first`, `mtd_bike_start_places`, `all_time_bike_start_places`, `rolling_7d_bike_start_places_first` | `period_agg: average` and `first`, and `COUNT(DISTINCT start_geo_id)` for known places | `cases_311`, `bike_trips` | `summable: false` |
| **Offsets by a fiscal quarter and of an offset (2)** | `permits_filed_prev_fiscal_quarter`, `parking_revenue_mom_change_prev_month` | `offset_window: 1 sf_fiscal_quarter`, and `1 month` for a metric with an offset | `building_permits`, `parking_transactions` | Calendar-offset derived |
| **Conversion between two tables (1)** | `permit_inspections_within_30d_same_geo` | Inspection lines less than 30 days after filing, with `constant_properties: geo` | `building_permits`, `dbi_inspection_lines` | Like `permit_30d_conversions_same_geo` |
| **`create_metric: true` Shorthand (1)** | `evictions_non_payment_auto` | `SUM(is_non_payment)` (`create_metric: true` on measure; included in the manifest) | `evictions_mf_ext` | Auto-generated manifest simple metric |
| **Daily backlog and intake mix (2)** | `average_daily_311_backlog`, `mobile_311_share` | Average of daily open-case snapshots, including zero days, and share of 311 requests from mobile devices | `open_311_backlog`, `cases_311` | Cumulative one-day window with average period aggregation and derived inputs with independent filters. Neither result is summable. |
| **Auto-Compiled Measure Metrics (6)** | `bike_ride_count`, `daily_311_backlog_count`, `neighborhood_area_sq_miles_base`, `permit_issued_conversion_count`, `permit_filing_cov_count`, `permit_issuance_cov_count` | Auto-compiled by MetricFlow `0.214.0` from unwrapped input measures | `bike_trips`, `open_311_backlog`, `neighborhood_land_area`, `permit_issuance_events`, `permit_filings_cov_ext`, `permit_issuances_cov_ext` | Generated from the measure |

### Base saved queries

In addition to the 9 core saved queries below, [`saved_queries_exports.yml`](./dbt_project/models/semantic/saved_queries_exports.yml) defines **6 `sq_export_*` mart-migration exports** (`sq_export_block_safety_daily`, `sq_export_transit_mobility_daily`, `sq_export_311_sla_weekly`, `sq_export_open_backlog_monthly`, `sq_export_permit_conversion_monthly`, `sq_export_neighborhood_pulse_monthly_view`), and [`saved_queries_mf_coverage.yml`](./dbt_project/models/semantic/saved_queries_mf_coverage.yml) defines **4 `sq_mf_cov_*` filtered coverage saved queries** (`sq_mf_cov_hourly_ebikes_filtered`, `sq_mf_cov_weekly_pulse_filtered`, `sq_mf_cov_monthly_businesses_filtered`, `sq_mf_cov_advanced_metrics_filtered`).

| Saved query | Grain |
| --- | --- |
| `sq_block_safety_l1_daily` | day |
| `sq_transit_mobility_l1_daily` | day |
| `sq_311_sla_weekly` | week |
| `sq_311_open_backlog_monthly` | Semi-additive month-end |
| `sq_neighborhood_pulse_l2_monthly` | month |
| `sq_san_francisco_civic_neighborhood_mobility_and_safety_executive_summary_rollup` | Monthly executive rollup |
| `sq_311_top_services` | Ten most common service requests |
| `sq_sfpd_precinct_daily` | day |
| `sq_conformance_edge_scd2_daily` | day |

---

## 9. Point-in-time loads and suites

### Loading the data as of an earlier date (`--as-of`)

When loaded with `--as-of YYYY-MM-DD`, [`arrow_io.py`](./scripts/arrow_io.py) applies strict point-in-time masking in DuckDB before inserting into ClickHouse/DuckDB:

- **`raw_311_cases`**: filters `requested_datetime <= as_of`; nulls post-`as_of` `closed_date`, reverts `status_description` to `'Open'`, clamps `updated_datetime`.
- **`raw_sfpd_incidents`**: filters `coalesce(report_datetime, incident_datetime) <= as_of` (reproduces real late-filed police reports).
- **`raw_traffic_crashes`**: filters `collision_datetime <= as_of`; clamps post-`as_of` `data_updated_at` to `collision_datetime`.
- **`raw_fire_ems_calls`**: filters `received_dttm <= as_of`; nulls post-`as_of` `entry/dispatch/response/on_scene/transport/hospital/available_dttm`.
- **`raw_parking_transactions`**: filters `session_start_dt <= as_of`; nulls post-`as_of` `session_end_dt`.
- **`raw_building_permits`**: filters `filed_date <= as_of`; masks post-`as_of` `status`, `status_date`, `approved_date`, `issued_date`, `last_permit_activity_date`, and `revised_cost`.
- **`raw_bike_trips`**: filters `started_at <= as_of`; nulls post-`as_of` `ended_at` and destination station/coordinates.
- **`raw_businesses`**: filters `greatest(location_start_date, dba_start_date) <= as_of`; masks post-`as_of` `dba_end_date`, `location_end_date`, and `administratively_closed`.
- **`raw_evictions`** / **`raw_weather_daily`**: filters `file_date <= as_of` / `weather_date <= as_of`.

### Modular Suites & Source Aliases (`scripts/suite_registry.py`)

Each `--suite` or `--sources` selection expands its raw dependencies. The geographic spine loads street blocks, neighborhoods, supervisor districts and police precincts. Street blocks also load the 2022 voting precincts. The loader creates typed empty tables for excluded sources and marks them as `stub_excluded_by_suite` in `_sf_civic_source_coverage`. Read the coverage table before interpreting a zero count. Light suites run checks only for active models.

| Suite (`--suite`) | Populated Raw Tables | Scope |
| --- | ---: | --- |
| `muni` | 7 | SFMTA Muni stops & routes + street/neighborhood/district/precinct spine |
| `baywheels` | 7 | Bay Wheels bike trips + SF daily weather + street/precinct spine |
| `transit` | 12 | Muni, Bay Wheels, bike network, SFMTA parking meters & revenue, weather + street/precinct spine |
| `safety` | 15 | Crashes, SFPD, 311 + backlog, Fire/EMS, signals, addresses, precincts, bike network, Muni, businesses, weather + spine |
| `housing` | 10 | Building permits, evictions, SCD2 registered businesses, addresses + street/precinct spine |
| `finance` | 4 | Budget, actuals, payments and compensation |
| `bart` | 8 | Station data, hourly OD and geographic spine |
| `property` | 12 | Parcel locations and rolls, pipelines, production and geography |
| `enforcement` | 19 | Building, street and health enforcement with shared dependencies |
| `environment` | 8 | SFO, trees and geographic dependencies |
| `elections_events` | 9 | Precincts, local measures, California results, street permits, earthquakes and geography |
| `full` | 46 | Every source and all six packs |

Individual aliases accepted by `--sources`: `muni`, `muni_stops`, `muni_routes`, `baywheels`, `bikes`, `bike_network`, `bike_lanes`, `parking`, `parking_meters`, `weather`, `crashes`, `sfpd`, `311`, `cases_311`, `fire`, `ems`, `permits`, `evictions`, `businesses`, `signals`, `addresses`, `blocks`, `neighborhoods`, `precincts`, `districts`.

## 10. Source Packs (26 Tables, 6 Packs)

The first nine sections describe the original civic data and shared warehouse infrastructure. The six packs below add 26 raw tables to the same warehouse, on the same three engines. Each pack is registered in [`packs/`](./packs/), which lists its models, access rules and saved queries.

**The warehouse contains** 46 raw tables, 168 dbt models, 2 seeds, 1,134 data tests, 92 semantic models, 398 metrics in the manifest and 50 saved queries. Pinned snapshot rows by preset are `dev` 1,253,389, `full` 10,706,956, `recent` 1,909,311.

### Cross-domain joins

Choose a shared dimension for a MetricFlow query. Let each measure aggregate at its own grain before the results are combined. For example:

| Question | Metrics | Group by |
|---|---|---|
| How do spending, payments and airport traffic compare by fiscal year? | `actual_spending_usd`, `vendor_paid_usd`, `sfo_passengers`, `sfo_landings` | `city_department__department_name`, `fiscal_day__fiscal_year` |
| Which permits reached inspections or completed housing? | `dbi_inspection_lines_total`, `completed_housing_permits` | `permit__permit_status` |
| How many violations followed complaints? | `dbi_violation_items` | `dbi_complaint__complaint_status` |
| How do assessments and inspections compare by Assembly district? | `assessed_parcels`, `dbi_inspection_lines_total` | `parcel__election_precinct__assembly_district_num` |

**Parcels and permits.** The `parcel` entity combines tenant and normalized assessor block/lot. Block `0000` is a placeholder and never identifies a parcel. The [parcel dimension](./dbt_project/models/core/property/dim_parcels.sql) unifies addresses, assessment rolls, both pipelines, completed housing, building permits, inspection lines, complaints, violations and the permit funnel. Evictions have no block/lot. Keep identifiers out of logs and metric dimensions. The inspection funnel links to a parcel only when all the permit’s records in that tenant identify the same parcel. It checks for complaints on every known lot. A permit number can repeat. The `permit` join uses the unique building permit record, leaving ambiguous or cross-tenant links null. The complaint link follows the same tenant boundary.

**Departments and calendars.** The Controller codes are POL for police, FIR for Fire/EMS, MTA for SFMTA, DBI for building inspection, DPH for public health, DPW for Public Works, AIR for SFO, ASR for assessments, CPC for development, MYR for affordable housing and REG for elections. These represent a reporting assignment. For example, 311 uses DPW regardless of which agency resolved a particular case. Fiscal years end June 30. Compare annual finance amounts to volumes only when periods and sampling align. Calendar-day links add weather to operational activity. BART origin, destination and station each have their own geographic path.

**Voting geography.** [Point-in-polygon lookup](./scripts/precinct_geography.py) runs in Python before the three engines load. It uses the 2022 DataSF polygons, including holes, with a one-millionth degree boundary tolerance. On a shared boundary, the published supervisor district must identify exactly one candidate. The lookup records unresolved ties and points outside the map with a null precinct. Neither uses a coarser fallback. In the pinned block map 13,085 points have one candidate, 460 more resolve by district, 3,490 remain tied and 141 fall outside. A block uses its midpoint or available endpoints. A parcel uses its official centroid first. Without one, only addresses in the same tenant can supply its precinct. If those points disagree the precinct stays unknown. A single known block is the last resort when there is no address point. The geo hierarchy inherits a block’s assignment. A broader area, an offshore segment or a parcel without a usable point or block may have no single precinct.

**Election totals.** Join `dim_election_precincts` to `dim_supervisor_districts` or to `dim_sov_districts` through the appropriate map-year key. Group precinct activity by district before combining it with results. Use one geographic level per measure, such as `sov_supervisorial_yes_share` grouped by election, proposition and district. Adding totals across levels counts the same votes repeatedly. `OPTION_n` identifies a choice only within its contest and election. [Coverage and boundaries](./PROVENANCE.md#election-results-and-geographic-coverage) vary by election.

#### District votes alongside blocks and parcels

Run this on the full suite as the citywide analyst. Count each block and tenant-parcel once in its assigned precinct’s district, then join the two summaries to the official votes. Rows without a precinct stay out of these counts. The same counts repeat for each proposition. A district result says nothing about how a particular block voted.

```sql
with blocks as (
    select e.supervisor_district_num as district_id, count(*) as block_count
    from sf_civic_core.dim_street_blocks b
    join sf_civic_core.dim_election_precincts e
        on e.election_precinct_id = b.election_precinct_id
    group by e.supervisor_district_num
),
parcels as (
    select e.supervisor_district_num as district_id, count(*) as parcel_count
    from sf_civic_core.dim_parcels p
    join sf_civic_core.dim_election_precincts e
        on e.election_precinct_id = p.election_precinct_id
    group by e.supervisor_district_num
)
select v.election_date, v.contest_code, d.district_label,
       b.block_count, p.parcel_count, sum(v.yes_votes) as yes_votes, sum(v.votes) as total_votes
from sf_civic_core.fct_sov_district_results v
join sf_civic_core.dim_supervisor_districts d
    on d.supervisor_district_num = v.supervisor_district_num
join blocks b on b.district_id = v.supervisor_district_num
join parcels p on p.district_id = v.supervisor_district_num
where v.district_type = 'supervisorial' and v.contest_type = 'ballot_measure'
group by v.election_date, v.contest_code, d.district_label, b.block_count, p.parcel_count
```

For the 12 propositions with a district supplement, the 11 districts give 132 rows. For example, across the 11 rows for November 4, 2025, Proposition 50 has 251,058 yes votes out of 294,346. Include the election date in every comparison because the state reuses proposition numbers.

### Finance (`finance`)

| Raw table | Source | License | `dev` rows | `full` rows | `recent` rows | Contents |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `raw_city_budget` | DataSF [`xdgd-c79v`](https://data.sf.gov/resource/xdgd-c79v.json) | PDDL-1.0 | 52,104 | 85,638 | 52,104 | SF Annual Appropriation Ordinance budget by fiscal year and chart-of-accounts line (whole dollars; Revenue and Spending). |
| `raw_city_spending_revenue` | DataSF [`bpnb-jwfb`](https://data.sf.gov/resource/bpnb-jwfb.json) | PDDL-1.0 | 47,740 | 80,386 | 47,740 | SF actual spending and revenue by fiscal year and chart-of-accounts line (weekly snapshot of amounts posted by the download date). |
| `raw_vendor_payments_monthly` | DataSF [`n9pm-xkyq`](https://data.sf.gov/resource/n9pm-xkyq.json) | PDDL-1.0 | 34,062 | 70,817 | 34,062 | SF vendor vouchers aggregated server-side to fiscal year x month of last voucher activity (not a payment date) x chart-of-accounts line; no vendor names, voucher numbers or contract titles downloaded. |
| `raw_employee_compensation_agg` | DataSF [`88g8-5mnd`](https://data.sf.gov/resource/88g8-5mnd.json) | PDDL-1.0 | 1,325 | 3,962 | 1,325 | SF employee compensation aggregated server-side to fiscal year x department x union x job family x job class; groups under 5 distinct people are pooled on the server and labelled SUPPRESSED; headcount counts distinct employee names in the row and job_assignment_count the person and job pairs behind it, counted before pooling. |

| Model | Access | Grain and limits |
| --- | --- | --- |
| [`stg_city_budget`](./dbt_project/models/staging/finance/stg_city_budget.sql) | not granted to tenants | Typed budget lines from the Annual Appropriation Ordinance. It is the adopted budget: later changes during the year and money carried forward are not in it. |
| [`stg_city_spending_revenue`](./dbt_project/models/staging/finance/stg_city_spending_revenue.sql) | not granted to tenants | Typed actual spending and revenue lines. No date column exists, only fiscal year. |
| [`stg_employee_compensation_agg`](./dbt_project/models/staging/finance/stg_employee_compensation_agg.sql) | not granted to tenants | Typed compensation aggregates. Job groups under 5 people are pooled on the publisher's server before download, into pools of at least 10 within a department and otherwise citywide, and labelled SUPPRESSED. |
| [`stg_vendor_payments_monthly`](./dbt_project/models/staging/finance/stg_vendor_payments_monthly.sql) | not granted to tenants | Typed voucher payments, aggregated on the publisher's server; vendor names and voucher numbers are never downloaded. The publisher leaves out payments to employees, judgments and claims, and some human services payments. |
| [`int_city_budget_vs_actual`](./dbt_project/models/intermediate/finance/int_city_budget_vs_actual.sql) | not granted to tenants | Budget and actuals each summed to fiscal year x department x character, then stacked and summed. Both sides keep related_govt_units = 'NO' only. |
| [`dim_city_character`](./dbt_project/models/core/finance/dim_city_character.sql) | public | Characters, the top of the character > object > sub-object hierarchy. |
| [`dim_city_department`](./dbt_project/models/core/finance/dim_city_department.sql) | public | Departments and their organization group, from all four sources. Labels and parent come from the first source that names the code (budget, actuals, vouchers, pay), and within it from the latest fiscal year loaded; the codes on the facts are as published for each year. `SUPPRESSED` stands for compensation pooled across departments. |
| [`dim_city_fund`](./dbt_project/models/core/finance/dim_city_fund.sql) | public | Funds and their fund type. Labels and parent come from the first source that names the code (budget, actuals, vouchers), and within it from the latest fiscal year loaded; the codes on the facts are as published for each year. |
| [`dim_city_fund_category`](./dbt_project/models/core/finance/dim_city_fund_category.sql) | public | Fund categories (flat). |
| [`dim_city_object`](./dbt_project/models/core/finance/dim_city_object.sql) | public | Objects and their character. Labels and parent come from the first source that names the code (budget, actuals, vouchers), and within it from the latest fiscal year loaded; the codes on the facts are as published for each year. |
| [`dim_city_program`](./dbt_project/models/core/finance/dim_city_program.sql) | public | Programs: citywide activity types shared by departments (flat). |
| [`dim_city_sub_object`](./dbt_project/models/core/finance/dim_city_sub_object.sql) | public | Sub-objects and their object (Budget and Spending/Revenue only). Labels and parent come from the first source that names the code (budget, actuals), and within it from the latest fiscal year loaded; the codes on the facts are as published for each year. |
| [`fct_city_budget`](./dbt_project/models/core/finance/fct_city_budget.sql) | public | Adopted budget by chart-of-accounts line and fiscal year. Revenue and Spending rows must not be added together. |
| [`fct_city_budget_vs_actual`](./dbt_project/models/core/finance/fct_city_budget_vs_actual.sql) | public | Budget and actuals at fiscal year x department x character, both without fiduciary funds and component units. The budget is the adopted ordinance, without later changes or money carried forward, so more than 100% use is common and is not by itself overspending. |
| [`fct_city_employee_compensation`](./dbt_project/models/core/finance/fct_city_employee_compensation.sql) | public | Compensation by fiscal year, department, union, job family and job. Groups under 5 people are pooled and labelled SUPPRESSED; about 9% of pay is in pooled rows. headcount is not additive, there is no pay distribution within a group, and the total does not equal salary and fringe actuals. |
| [`fct_city_spending_revenue`](./dbt_project/models/core/finance/fct_city_spending_revenue.sql) | public | Actuals by chart-of-accounts line and fiscal year. Fiscal year is the finest time unit. An open year shows the amounts posted at download. |
| [`fct_city_vendor_payments`](./dbt_project/models/core/finance/fct_city_vendor_payments.sql) | public | Voucher payments by fiscal year, month of last voucher activity and chart line. Not spending: compare with actuals only on Spending characters. |
| [`legacy_mart_finance_department_year`](./dbt_project/models/marts/finance/legacy_mart_finance_department_year.sql) | not granted to tenants | Analyst-style department x fiscal year table: budget, actuals, vendor payments and pay side by side. Budget and actuals leave out fiduciary funds and component units. |

The pack exposes 12 semantic models, 37 metrics ([`metrics_finance.yml`](./dbt_project/models/semantic/finance/metrics_finance.yml)) and saved queries `sq_export_finance_department_year`, `sq_finance_budget_vs_actual_by_department`, `sq_finance_vendor_payments_by_fund_type`.

### BART (`bart`)

| Raw table | Source | License | `dev` rows | `full` rows | `recent` rows | Contents |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `raw_bart_od_hourly` | [ridership.bart.gov](https://ridership.bart.gov/data/hourly-od/) | CC-BY | 55,326 | 1,216,134 | 182,116 | BART trips by exit hour, origin and destination station for selected SF station pairs. Exact for every kept pair; not total BART ridership. |
| `raw_bart_station_hourly` | [ridership.bart.gov](https://ridership.bart.gov/data/hourly-od/) | CC-BY | 15,807 | 769,220 | 51,800 | Exact entries and exits per BART station and exit hour, grouped locally from every row of the same files before the pair rule. |
| `raw_bart_stations` | [www.bart.gov](https://www.bart.gov/dev/schedules/google_transit.zip) | BART-Developer-License-Agreement | 50 | 50 | 50 | 50 BART stations; stop_id is the same 4-letter code used in the ridership files. County and SF geography come from an authored seed. |

| Model | Access | Grain and limits |
| --- | --- | --- |
| [`stg_bart_od_hourly`](./dbt_project/models/staging/bart/stg_bart_od_hourly.sql) | not granted to tenants | Typed BART station-pair rows with at least one trip. The hour is the exit hour: a trip is dated and counted when it ended, at both of its stations. |
| [`stg_bart_station_hourly`](./dbt_project/models/staging/bart/stg_bart_station_hourly.sql) | not granted to tenants | Typed station-hour totals with at least one entry or exit. The hour is the exit hour: a trip is dated and counted when it ended, at both of its stations. |
| [`stg_bart_stations`](./dbt_project/models/staging/bart/stg_bart_stations.sql) | not granted to tenants | Typed BART station list. |
| [`int_bart_stations`](./dbt_project/models/intermediate/bart/int_bart_stations.sql) | not granted to tenants | BART stations with San Francisco geography and tenant. Stations outside the city (including Daly City and SFO airport) get the citywide_unknown geography and the citywide tenant. |
| [`dim_bart_stations`](./dbt_project/models/core/bart/dim_bart_stations.sql) | public | 50 BART stations with San Francisco neighborhood, district and geography where the station is in the city. Public reference data shared by both BART facts. |
| [`fct_bart_od_hourly`](./dbt_project/models/core/bart/fct_bart_od_hourly.sql) | by tenant | Trips between station pairs by exit hour. Holds only selected San Francisco pairs: use it for flows between stations and neighborhoods, never for total BART or station ridership (use fct_bart_station_hourly). dev and recent keep downtown <-> outer-SF pairs, medium all pairs among the 8 SF stations, full adds SFO airport and 12th Street Oakland. |
| [`fct_bart_station_hourly`](./dbt_project/models/core/bart/fct_bart_station_hourly.sql) | by tenant | Exact entries and exits per station and exit hour, over every origin and destination. Use it for station, downtown or system ridership; it cannot say where trips went. dev and recent hold the 8 SF stations only, other presets all 50. |
| [`legacy_mart_bart_station_daily`](./dbt_project/models/marts/bart/legacy_mart_bart_station_daily.sql) | not granted to tenants | Wide daily BART station table in the shape an analyst team would build: ridership, peak and weekend splits with station attributes. Calendar days of exit. 2025-01-01 00:00-02:59 is missing from the publisher files. |

The pack exposes 7 semantic models, 33 metrics ([`metrics_bart.yml`](./dbt_project/models/semantic/bart/metrics_bart.yml)) and saved queries `sq_bart_sf_flows_monthly`, `sq_bart_station_daily`.

### Property and housing (`property`)

| Raw table | Source | License | `dev` rows | `full` rows | `recent` rows | Contents |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `raw_parcel_locations` | DataSF [`acdm-wktn`](https://data.sf.gov/resource/acdm-wktn.json) | PDDL-1.0 | 236,582 | 236,582 | 236,582 | Active and retired parcel centroids, map lots and published areas. |
| `raw_property_tax_rolls` | DataSF [`wv5m-vpq2`](https://data.sf.gov/resource/wv5m-vpq2.json) | PDDL-1.0 | 40,999 | 1,058,655 | 40,999 | SF Assessor secured property tax roll, one row per parcel per roll year (assessed values, characteristics, most recent recorded transfer date; exact address omitted at ingest). |
| `raw_development_pipeline` | DataSF [`6jgi-cpb4`](https://data.sf.gov/resource/6jgi-cpb4.json) | CC0-1.0 | 1,920 | 1,920 | 1,920 | SF Planning development pipeline, current quarterly snapshot, one row per planning case or building permit (contact, phone, planner, sponsor, address and free-text descriptions omitted at ingest). |
| `raw_affordable_housing_pipeline` | DataSF [`aaxw-2cb8`](https://data.sf.gov/resource/aaxw-2cb8.json) | PDDL-1.0 | 100 | 100 | 100 | MOHCD/OCII affordable housing pipeline, current snapshot, one row per project (sponsor, owner, address and project names omitted at ingest; several names are street addresses). |
| `raw_housing_production` | DataSF [`xdht-4php`](https://data.sf.gov/resource/xdht-4php.json) | US-Government-Works | 6,211 | 6,211 | 6,211 | Completed housing units per building permit, 2005 to present, with authorization, issue and completion dates and affordability mix (address and description omitted at ingest; permit labels outside the permit-number format can name a site and are left blank). |

| Model | Access | Grain and limits |
| --- | --- | --- |
| [`stg_affordable_housing_pipeline`](./dbt_project/models/staging/property/stg_affordable_housing_pipeline.sql) | not granted to tenants | Typed affordable housing pipeline snapshot; empty with an as-of date before the snapshot. |
| [`stg_development_pipeline`](./dbt_project/models/staging/property/stg_development_pipeline.sql) | not granted to tenants | Typed development pipeline snapshot; empty with an as-of date before the snapshot. |
| [`stg_housing_production`](./dbt_project/models/staging/property/stg_housing_production.sql) | not granted to tenants | Typed housing completions, up to the as-of date if one is set. |
| [`stg_parcel_locations`](./dbt_project/models/staging/property/stg_parcel_locations.sql) | not granted to tenants | One row per normalized assessor parcel, with its map lot and centroid. |
| [`stg_property_tax_rolls`](./dbt_project/models/staging/property/stg_property_tax_rolls.sql) | not granted to tenants | Typed assessment roll rows; with an as-of date, only rolls that had started. |
| [`int_affordable_housing_pipeline`](./dbt_project/models/intermediate/property/int_affordable_housing_pipeline.sql) | not granted to tenants | Affordable pipeline with geography and overlap flags. |
| [`int_development_pipeline`](./dbt_project/models/intermediate/property/int_development_pipeline.sql) | not granted to tenants | Development pipeline snapped to geography. |
| [`int_housing_production`](./dbt_project/models/intermediate/property/int_housing_production.sql) | not granted to tenants | Housing completions with geography. |
| [`int_property_tax_rolls`](./dbt_project/models/intermediate/property/int_property_tax_rolls.sql) | not granted to tenants | Assessment rolls with geography, turnover and reassessment flags. |
| [`dim_parcels`](./dbt_project/models/core/property/dim_parcels.sql) | by tenant | One row per tenant and parcel across addresses and the parcel-bearing facts. Parcel numbers and join keys are protected. |
| [`dim_property_class`](./dbt_project/models/core/property/dim_property_class.sql) | public | Assessor property classes and use categories (public reference data with no parcel or geography). |
| [`fct_affordable_housing_pipeline`](./dbt_project/models/core/property/fct_affordable_housing_pipeline.sql) | by tenant | One overwritten MOHCD/OCII snapshot, one row per affordable project. There is no history, no completed project, and many dates are plans. |
| [`fct_affordable_income_tiers`](./dbt_project/models/core/property/fct_affordable_income_tiers.sql) | by tenant | Affordable pipeline units by income tier, one row per project and tier; tiers without units are left out. With an as-of date before the snapshot the table is empty. |
| [`fct_development_pipeline`](./dbt_project/models/core/property/fct_development_pipeline.sql) | by tenant | One overwritten SF Planning snapshot, dated the end of the quarter before its publication, one row per planning case or permit. There is no history, so change over time cannot be measured, and with an as-of date before the snapshot the table is empty. |
| [`fct_housing_production`](./dbt_project/models/core/property/fct_housing_production.sql) | by tenant | One row per building permit with a recorded completion since 2005, dated by latest completion; permits that removed units are negative. Recent periods can still be filled in by the publisher. |
| [`fct_parcel_roll_years`](./dbt_project/models/core/property/fct_parcel_roll_years.sql) | by tenant | One row per parcel per assessment roll. The warehouse uses integer indexes for distinct counts across rolls. D12 masks both `parcel_key` and `parcel_roll_key` because public records can reveal their order. |
| [`fct_property_exemptions`](./dbt_project/models/core/property/fct_property_exemptions.sql) | by tenant | Exemptions and net assessed value by roll, tenant and area for groups of at least five parcels. |
| [`fct_property_tax_rolls`](./dbt_project/models/core/property/fct_property_tax_rolls.sql) | by tenant | One row per parcel per annual assessment roll; roll 2025 covers July 2025 to June 2026. Assessed value is a tax base limited by Proposition 13, not market value. |
| [`legacy_mart_assessment_roll_neighborhood`](./dbt_project/models/marts/property/legacy_mart_assessment_roll_neighborhood.sql) | not granted to tenants | Wide pre-aggregated roll table by year, neighborhood, use category and tenant. Stocks: never add across roll years. |

Completions appear only for periods with source records. `affordable_completion_share` is an upper bound on the affordable share of positive net additions. The source does not identify which homes replaced existing units.

The pack exposes 10 semantic models, 53 metrics ([`metrics_property.yml`](./dbt_project/models/semantic/property/metrics_property.yml)) and saved queries `sq_property_assessment_roll_by_neighborhood`, `sq_property_turnover_by_use`, `sq_property_pipeline_by_status`, `sq_property_export_assessment_roll`.

### Enforcement (`enforcement`)

| Raw table | Source | License | `dev` rows | `full` rows | `recent` rows | Contents |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `raw_building_inspections` | DataSF [`vckc-dh2h`](https://data.sf.gov/resource/vckc-dh2h.json) | PDDL-1.0 | 14,038 | 124,507 | 46,644 | DBI building-division inspections, one row per scheduled inspection line, linked to a building permit or complaint number (inspector and staff names, notes and street address omitted at ingest). |
| `raw_dbi_complaints` | DataSF [`gm2e-bten`](https://data.sf.gov/resource/gm2e-bten.json) | PDDL-1.0 | 4,276 | 26,522 | 14,305 | DBI complaints for all divisions, one row per complaint, with notice of violation, hearing, abatement and closing dates (free-text description and street address omitted at ingest). |
| `raw_dbi_violations` | DataSF [`nbtm-fbw5`](https://data.sf.gov/resource/nbtm-fbw5.json) | PDDL-1.0 | 3,474 | 26,618 | 12,026 | DBI notice of violation line items, one row per cited item, child of raw_dbi_complaints on complaint_number (all inspector free text and street address omitted at ingest). |
| `raw_parking_citations` | DataSF [`ab4h-6ztd`](https://data.sf.gov/resource/ab4h-6ztd.json) | PDDL-1.0 | 32,685 | 1,244,679 | 104,568 | SFMTA, police and sheriff parking citations, one row per citation, deterministic sample by the second-to-last character of the citation number (licence plate omitted; citation number cut to its last two characters, street address to its hundred-block and side, coordinates to a 0.0005 degree grid; Muni fare citations, numbers ending in T, excluded). |
| `raw_speed_camera_citations` | DataSF [`d5uh-bk84`](https://data.sf.gov/resource/d5uh-bk84.json) | PDDL-1.0 | 5,142 | 12,696 | 15,038 | SFMTA automated speed enforcement, one row per camera direction per day with warnings, citations, average speed and over-limit buckets (program data starts 2025-04-01). |
| `raw_health_inspections` | DataSF [`tvy3-wexg`](https://data.sf.gov/resource/tvy3-wexg.json) | PDDL-1.0 | 909 | 19,661 | 3,256 | SF Public Health facility inspections since 2024, one row per inspection record with pass, conditional pass or closure outcome and violation count (permits held by one person or run from a home share one facility type and carry no location; inspector, business name, address, coordinates, permit number and all violation text omitted at ingest). |

| Model | Access | Grain and limits |
| --- | --- | --- |
| [`stg_building_inspections`](./dbt_project/models/staging/enforcement/stg_building_inspections.sql) | not granted to tenants | Typed DBI inspection lines with a row id. |
| [`stg_dbi_complaints`](./dbt_project/models/staging/enforcement/stg_dbi_complaints.sql) | not granted to tenants | Typed DBI complaints. |
| [`stg_dbi_violations`](./dbt_project/models/staging/enforcement/stg_dbi_violations.sql) | not granted to tenants | Typed violation line items with a row id. |
| [`stg_health_inspections`](./dbt_project/models/staging/enforcement/stg_health_inspections.sql) | not granted to tenants | Typed health inspections without facility identity. |
| [`stg_parking_citations`](./dbt_project/models/staging/enforcement/stg_parking_citations.sql) | not granted to tenants | Typed parking citations, Muni fare citations excluded. Only citations whose number has certain second-to-last characters are loaded (1 in 10 on dev and recent, 3 in 10 on medium, 5 in 10 on full and full_through_2026; a custom window follows the preset it was fetched with), so counts and fines are sample totals, not city totals. |
| [`stg_speed_camera_citations`](./dbt_project/models/staging/enforcement/stg_speed_camera_citations.sql) | not granted to tenants | Typed speed camera site-days. Empty in medium. |
| [`int_building_inspections`](./dbt_project/models/intermediate/enforcement/int_building_inspections.sql) | not granted to tenants | Inspection lines with geography and tenant. |
| [`int_dbi_complaints`](./dbt_project/models/intermediate/enforcement/int_dbi_complaints.sql) | not granted to tenants | Complaints with geography, durations and violation item counts. |
| [`int_dbi_violations`](./dbt_project/models/intermediate/enforcement/int_dbi_violations.sql) | not granted to tenants | Violation items with their complaint geography. Items carry no date of their own: with sf_civic_as_of only items whose complaint has a first notice dated by that day are kept, so items under an undated notice are missing. |
| [`int_health_inspections`](./dbt_project/models/intermediate/enforcement/int_health_inspections.sql) | not granted to tenants | Health inspections with neighborhood and district geography. |
| [`int_parking_citations`](./dbt_project/models/intermediate/enforcement/int_parking_citations.sql) | not granted to tenants | Sampled citations with geography. Only citations whose number has certain second-to-last characters are loaded (1 in 10 on dev and recent, 3 in 10 on medium, 5 in 10 on full and full_through_2026; a custom window follows the preset it was fetched with), so counts and fines are sample totals, not city totals. |
| [`int_permit_inspection_funnel`](./dbt_project/models/intermediate/enforcement/int_permit_inspection_funnel.sql) | not granted to tenants | One row per permit number and tenant filed in the window: first inspection and same-parcel follow-ups. |
| [`int_speed_camera_daily`](./dbt_project/models/intermediate/enforcement/int_speed_camera_daily.sql) | not granted to tenants | Camera site-days with geography and derived counts. |
| [`dim_speed_camera_sites`](./dbt_project/models/core/enforcement/dim_speed_camera_sites.sql) | by tenant | Camera directions seen in the loaded window. Empty in medium. |
| [`fct_building_inspections`](./dbt_project/models/core/enforcement/fct_building_inspections.sql) | by tenant | DBI building inspections, one row per scheduled inspection line. A line is a visit on the calendar; only a PASSED or FAILED result shows that it took place. |
| [`fct_crash_camera_blocks`](./dbt_project/models/core/enforcement/fct_crash_camera_blocks.sql) | by tenant | Injury crashes in the loaded window, split by whether they happened at an end of a block with a speed camera. The flag describes the place, not a time or an effect: crashes from before the cameras started carry it too, and cameras were put on streets that already had many crashes. |
| [`fct_dbi_complaint_backlog_daily`](./dbt_project/models/core/enforcement/fct_dbi_complaint_backlog_daily.sql) | by tenant | Daily open complaints by tenant and division (semi-additive), with a row of 0 on days when nothing is open. Complaints filed before the window are not counted, so the early days understate the backlog. |
| [`fct_dbi_complaints`](./dbt_project/models/core/enforcement/fct_dbi_complaints.sql) | by tenant | DBI complaints, one row per complaint filed in the window. End dates are known up to the download date, not the window end. days_to_end covers ended complaints only, so medians make recent periods look faster than they are; the 90-day flags count open complaints too. |
| [`fct_dbi_violations`](./dbt_project/models/core/enforcement/fct_dbi_violations.sql) | by tenant | Notice of violation line items, one row per cited item, dated by the parent complaint's filing date. The source has no key: identical rows are kept and numbered. |
| [`fct_health_inspections`](./dbt_project/models/core/enforcement/fct_health_inspections.sql) | by tenant | Health inspections without facility identity, so there are no per-facility or reinspection measures. From 2025-07-01 the publisher lists about 80% fewer rows and almost never leaves the outcome blank: never trend counts or rates across that date. |
| [`fct_parking_citations`](./dbt_project/models/core/enforcement/fct_parking_citations.sql) | by tenant | Parking citations, one row per sampled citation. Only citations whose number has certain second-to-last characters are loaded (1 in 10 on dev and recent, 3 in 10 on medium, 5 in 10 on full and full_through_2026; a custom window follows the preset it was fetched with), so counts and fines are sample totals, not city totals. |
| [`fct_permit_inspection_funnel`](./dbt_project/models/core/enforcement/fct_permit_inspection_funnel.sql) | by tenant | Permits filed in the window, one row per permit number and tenant, and what followed. Only visits with a recorded result count as inspections, known up to the end of the window, so later filings have had less time. |
| [`fct_speed_camera_daily`](./dbt_project/models/core/enforcement/fct_speed_camera_daily.sql) | by tenant | Speed camera activity, one row per camera direction and day. Data starts 2025-04-01, not all cameras were live until June 2025, and only warnings were issued before 2025-08-05. |
| [`legacy_mart_enforcement_monthly`](./dbt_project/models/marts/enforcement/legacy_mart_enforcement_monthly.sql) | not granted to tenants | Enforcement activity per month, neighborhood and tenant. Parking columns are sample totals, not city totals. |

The pack exposes 11 semantic models, 74 metrics ([`metrics_enforcement.yml`](./dbt_project/models/semantic/enforcement/metrics_enforcement.yml)) and saved queries `sq_enforcement_dbi_daily`, `sq_enforcement_parking_daily`, `sq_enforcement_speed_camera_daily`, `sq_enforcement_violations_monthly`, `sq_enforcement_permit_funnel_monthly`, `sq_enforcement_backlog_monthly`, `sq_enforcement_complaint_durations_monthly`, `sq_enforcement_parking_block_index`, `sq_enforcement_camera_block_crashes_monthly`, `sq_export_enforcement_monthly`.

### Airport and trees (`environment`)

| Raw table | Source | License | `dev` rows | `full` rows | `recent` rows | Contents |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `raw_sfo_passengers` | DataSF [`rkru-6vcg`](https://data.sf.gov/resource/rkru-6vcg.json) | PDDL-1.0 | 353 | 4,075 | 1,393 | Monthly SFO passenger counts by operating/published airline, region, activity type, terminal and boarding area. |
| `raw_sfo_landings` | DataSF [`fpux-q53t`](https://data.sf.gov/resource/fpux-q53t.json) | PDDL-1.0 | 325 | 3,930 | 1,296 | Monthly SFO aircraft landings and landed weight (lb) by operating/published airline, region and aircraft model. |
| `raw_street_trees` | DataSF [`tkzw-k3nq`](https://data.sf.gov/resource/tkzw-k3nq.json) | PDDL-1.0 | 144,782 | 144,783 | 144,783 | Current SF Public Works street tree inventory (overwritten daily, no history) with species, diameter, CNN, neighborhood and district. |

| Model | Access | Grain and limits |
| --- | --- | --- |
| [`stg_sfo_landings`](./dbt_project/models/staging/environment/stg_sfo_landings.sql) | not granted to tenants | Typed SFO landing rows, still with repeated dimension rows. With an as-of date, a month appears only once it has ended. |
| [`stg_sfo_passengers`](./dbt_project/models/staging/environment/stg_sfo_passengers.sql) | not granted to tenants | Typed SFO passenger rows. With an as-of date, a month appears only once it has ended. |
| [`stg_street_trees`](./dbt_project/models/staging/environment/stg_street_trees.sql) | not granted to tenants | Typed street tree inventory records. With an as-of date, trees planted later are left out; trees without a planting date stay, and removed trees cannot be restored, so this is not the inventory of that day. |
| [`int_sfo_landings`](./dbt_project/models/intermediate/environment/int_sfo_landings.sql) | not granted to tenants | Landings summed to one row per dimension combination. With an as-of date, a month appears only once it has ended. |
| [`int_street_trees`](./dbt_project/models/intermediate/environment/int_street_trees.sql) | not granted to tenants | Street trees with block, neighborhood, precinct, district and tenant resolved. With an as-of date, trees planted later are left out; trees without a planting date stay, and removed trees cannot be restored, so this is not the inventory of that day. |
| [`dim_sfo_airlines`](./dbt_project/models/core/environment/dim_sfo_airlines.sql) | public | Published airlines seen in SFO passenger or landing data. |
| [`dim_sfo_markets`](./dbt_project/models/core/environment/dim_sfo_markets.sql) | public | SFO market summary (domestic or international), shared by passenger and landing facts. |
| [`fct_sfo_landings`](./dbt_project/models/core/environment/fct_sfo_landings.sql) | public | Monthly SFO landings and landed weight, summed to one row per dimension combination. Reported by the airlines. |
| [`fct_sfo_passengers`](./dbt_project/models/core/environment/fct_sfo_passengers.sql) | public | Monthly SFO passengers. Reported by the airlines. |
| [`fct_street_trees`](./dbt_project/models/core/environment/fct_street_trees.sql) | by tenant | Current Public Works street tree inventory, one row per record. A snapshot with no history: counts must not be added across snapshot dates, park trees are mostly absent, and nothing here measures canopy. |
| [`legacy_mart_sfo_airline_month`](./dbt_project/models/marts/environment/legacy_mart_sfo_airline_month.sql) | not granted to tenants | Legacy wide table of SFO passengers and landings by month, published airline and market. Missing feed values stay null. Passenger-to-landing ratios use sums from months published in both feeds. |

The pack exposes 5 semantic models, 36 metrics ([`metrics_sfo.yml`](./dbt_project/models/semantic/environment/metrics_sfo.yml), [`metrics_street_trees.yml`](./dbt_project/models/semantic/environment/metrics_street_trees.yml)) and saved queries `sq_sfo_airline_month`, `sq_street_tree_neighborhood`.

### Elections, street permits and earthquakes (`elections_events`)

DataSF row IDs distinguish citywide measures without downloading titles that can contain names. Precincts are a separate reference geography. Assigning the citywide totals to individual precincts would double-count them.

| Raw table | Source | License | `dev` rows | `full` rows | `recent` rows | Contents |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `raw_ca_election_results` | [California Secretary of State](./PROVENANCE.md#election-results-and-geographic-coverage) | State-created public tallies | 2,560 | 2,560 | 2,560 | Votes for each choice at one published geographic level in one of five 2024–2026 elections. |
| `raw_election_precincts` | DataSF [`d6x4-hefw`](https://data.sf.gov/resource/d6x4-hefw.json) | PDDL-1.0 | 514 | 514 | 514 | San Francisco voting precincts defined in 2022 with published supervisor district and neighborhood. |
| `raw_ballot_propositions` | DataSF [`88s2-6ua9`](https://data.sf.gov/resource/88s2-6ua9.json) | PDDL-1.0 | 1,998 | 1,998 | 1,998 | Local San Francisco ballot measures 1907 to March 2024 with citywide yes/no votes, threshold and outcome. |
| `raw_street_use_permits` | DataSF [`b6tj-gt35`](https://data.sf.gov/resource/b6tj-gt35.json) | PDDL-1.0 | 7,437 | 59,617 | 25,430 | Public Works street and sidewalk permits, mostly construction, one row per permit and street segment or intersection CNN. Not events or closures: Temporary Street Closures (8x25-yybr) is left out because it lists only current and upcoming closures, so past windows cannot be loaded or reproduced. |
| `raw_earthquakes` | [earthquake.usgs.gov](https://earthquake.usgs.gov/fdsnws/event/1/query) | US-Public-Domain | 278 | 2,004 | 1,057 | Seismic events of magnitude 1.0 and above in a Bay Area box, including quarry blasts and explosions. |

| Model | Access | Grain and limits |
| --- | --- | --- |
| [`stg_ballot_propositions`](./dbt_project/models/staging/elections_events/stg_ballot_propositions.sql) | not granted to tenants | Typed ballot measures. Local San Francisco measures only, 1907-11-05 to 2024-03-05, with citywide totals. |
| [`stg_earthquakes`](./dbt_project/models/staging/elections_events/stg_earthquakes.sql) | not granted to tenants | Typed seismic events with the San Francisco calendar date. |
| [`stg_election_precincts`](./dbt_project/models/staging/elections_events/stg_election_precincts.sql) | not granted to tenants | Typed 2022 election precincts. |
| [`stg_sov_district_results`](./dbt_project/models/staging/elections_events/stg_sov_district_results.sql) | not granted to tenants | Typed result counts and district identifiers. |
| [`stg_street_use_permits`](./dbt_project/models/staging/elections_events/stg_street_use_permits.sql) | not granted to tenants | Typed street-use permit segments. Public Works street and sidewalk permits, mostly construction (excavation and temporary occupancy). |
| [`int_election_precincts`](./dbt_project/models/intermediate/elections_events/int_election_precincts.sql) | not granted to tenants | Precincts joined to analysis neighborhoods. Precincts nest exactly in current supervisor districts but not in neighborhoods, so the neighborhood is an approximate roll-up. |
| [`int_sov_district_results`](./dbt_project/models/intermediate/elections_events/int_sov_district_results.sql) | not granted to tenants | District keys include map year. The as-of filter applies to the certificate date of the statement or supplement. |
| [`int_street_use_permits`](./dbt_project/models/intermediate/elections_events/int_street_use_permits.sql) | not granted to tenants | Permit segments with geography and tenant. Under `--as-of`, later approval and end dates are masked; `permit_status` cannot be rewound and shows the status at fetch time. |
| [`dim_ballot_propositions`](./dbt_project/models/core/elections_events/dim_ballot_propositions.sql) | public | One local ballot measure per election (public reference with its own dates, mostly before the daily time spine, so cumulative, period-over-period and time-spine-filled metrics are not offered). Local San Francisco measures only, 1907-11-05 to 2024-03-05, with citywide totals. |
| [`dim_election_precincts`](./dbt_project/models/core/elections_events/dim_election_precincts.sql) | public | San Francisco's 2022 voting precincts (public reference). They nest in supervisor districts; the neighborhood is an approximate roll-up because about one precinct in five straddles a neighborhood boundary. |
| [`dim_sov_districts`](./dbt_project/models/core/elections_events/dim_sov_districts.sql) | public | One row per political district and map year. Includes all districts referenced by precincts or results. |
| [`fct_earthquakes`](./dbt_project/models/core/elections_events/fct_earthquakes.sql) | public | One seismic event (public table). Events of magnitude 1.0 and above in a Bay Area box (latitude 37.2 to 38.2, longitude -122.9 to -121.6), mostly outside San Francisco city limits. |
| [`fct_seismic_days`](./dbt_project/models/core/elections_events/fct_seismic_days.sql) | public | One row per complete local day. A zero means the catalog recorded no such event in the area that day. With no complete days, the observed day count is zero and the daily median is null. |
| [`fct_sov_district_results`](./dbt_project/models/core/elections_events/fct_sov_district_results.sql) | public | One election, district, contest and choice. Values cover the SF portion of the district. |
| [`fct_street_use_permit_active_daily`](./dbt_project/models/core/elections_events/fct_street_use_permit_active_daily.sql) | by tenant | Approved permit blocks per day of their scheduled period, by neighborhood and category (tenant table, semi-additive: never sum across days). A permit counts on every loaded day from its start date to its end date, also when it was approved after the start; days after the window are cut. |
| [`fct_street_use_permits`](./dbt_project/models/core/elections_events/fct_street_use_permits.sql) | by tenant | One row per permit and CNN (tenant table). Public Works street and sidewalk permits, mostly construction (excavation and temporary occupancy). |
| [`legacy_mart_street_permits_monthly`](./dbt_project/models/marts/elections_events/legacy_mart_street_permits_monthly.sql) | not granted to tenants | Analyst-style monthly rollup of street-use permits by neighborhood, tenant and category. `permits_started` is a distinct count and must not be summed across rows, because one permit can span neighborhoods. Public Works street and sidewalk permits, mostly construction (excavation and temporary occupancy). |

The pack exposes 9 semantic models, 74 metrics ([`metrics_elections_events.yml`](./dbt_project/models/semantic/elections_events/metrics_elections_events.yml), [`metrics_sov.yml`](./dbt_project/models/semantic/elections_events/metrics_sov.yml)) and saved queries `sq_ee_ballot_outcomes_by_year`, `sq_export_street_permits_monthly`, `sq_ee_seismic_monthly`, `sq_sov_county_measures`, `sq_sov_measures_by_supervisor_district` and `sq_sov_congressional_votes_by_district`.
