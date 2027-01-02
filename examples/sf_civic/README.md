# SF Civic: the ehat example

A dbt project that turns San Francisco's open data into a warehouse with a semantic layer. It covers 311 cases, crashes,
bike trips, permits, parking, budgets, BART, property and elections: 46 source tables, 92 semantic models and 398 metrics.

ehat uses it in two ways:

- **Tests.** [`tests_ehat/sf_civic`](../../tests_ehat/sf_civic) compiles every metric and checks query results against
  known answers. Those tests use a few made-up rows per table, so they need neither the downloaded data nor this build.
- **Real data.** Build the warehouse below to try queries at a realistic size.

No downloaded data is stored in this repository, only two small mappings that we wrote, in `dbt_project/seeds`: the police
precinct of each neighborhood, and the place of each BART station. The build downloads the data from the publishers, and
[PROVENANCE.md](./PROVENANCE.md)
lists each source and its license. Some sources, such as Bay Wheels, don't allow their files to be redistributed, so
don't commit anything from `data/`.

## Build it

You need [uv](https://docs.astral.sh/uv/). From this directory:

```bash
uv run python scripts/build.py                  # every table, July to September 2026
uv run python scripts/build.py --suite transit  # only the transit tables, a faster start
uv run python scripts/build.py --offline        # rebuild from files you already downloaded
```

The result is `data/sf_civic.duckdb`. dbt runs its data tests as part of the build. City agencies revise their data, so
a test can fail on a new download after a publisher changes something; the test's first comment says what it assumes.

The models also run on ClickHouse and Postgres. Load them with `scripts/load_clickhouse.py` or
`scripts/load_postgres.py`, then follow [Running individual builds](./DATA_DICTIONARY.md#running-individual-builds).

## Change a metric or model

The tests read a compact copy of the semantic manifest. After changing anything in `dbt_project`, update that copy:

```bash
uv run dbt parse --project-dir dbt_project --profiles-dir dbt_project --target duckdb
uv run python scripts/export_semantic_manifest.py
```

Add `--check` to the second command to see whether the copy is current without changing it.

## Where things are

| Path | Contents |
| --- | --- |
| `sources_manifest.yml` | Every source, its license, and the date ranges and suites you can build |
| `dbt_project/models/semantic/` | Semantic models, metrics and saved queries |
| `roles.yml` | Semantic models that link to the same table more than once, or to themselves. dbt doesn't know these |
| `default_paths.yml` | Which joins a short name such as `supervisor_district` uses when there are several ways to get there |
| `calculated_dimensions.yml` | Dimensions that are calculated from many rows, such as whether a permit ever failed an inspection, and metrics that only use some rows, such as the cost of the last permit |
| `top_level_dimensions.yml` | Dimensions that are calculated from other dimensions and metrics, such as the state of a permit |
| `packs/` | Tables added after the original 20 |
| `snapshots/` | Row counts and checksums used to check a download |
| `metricflow_v2/` | Compiles the test cases with MetricFlow v2, to track where its results differ |
| [DATA_DICTIONARY.md](./DATA_DICTIONARY.md) | Every table and metric in detail |
| [LOCAL_SOV.md](./LOCAL_SOV.md) | Optional: load precinct election results you already have |
