# Contributing to ehat

Use the [architecture guide](ARCHITECTURE.md) to find the component that owns your change, and its tests.

## Set up

1. Install Python 3.15.
2. Install [Hatch](https://github.com/pypa/hatch) with `make install-hatch`. It creates the test environments when you
   first use them.
3. Install Docker if you want to run the PostgreSQL or ClickHouse tests. See
   [local-data-warehouses](local-data-warehouses/README.md).

Run all commands from the root of the repository.

## Test

| To run | Use |
| --- | --- |
| All tests except the slow ones, on DuckDB | `make test` |
| All tests | `make test-include-slow` |
| One file | `hatch run dev-env:pytest <path>` |
| Tests on another engine | `make test-<engine>`, with `EHAT_SQL_ENGINE_URL` and `EHAT_SQL_ENGINE_PASSWORD` set |
| Black, Ruff and mypy | `make lint` |

Some tests compare their output with a saved snapshot. If a change to a snapshot is intended, rerun the test with
`--overwrite-snapshots` and check the difference. Don't edit snapshots by hand. SQL engines have separate snapshots, and
`make regenerate-test-snapshots ENGINE=<engine>` updates one engine.

Pull requests aren't tested on BigQuery, Snowflake and Redshift, because those cost money. `main` is tested on BigQuery
each day, and on Snowflake and Redshift each week. Maintainers can also start a run: open "BigQuery, Snowflake and
Redshift Tests" in the Actions tab, select "Run workflow" on `main`, and choose all or some of the tests. BigQuery has a
limit of about one run of all tests per day.

To run them with your own account, set `EHAT_SQL_ENGINE_PASSWORD` to the JSON key of a service account for BigQuery, to
the Base64 text of an unencrypted private key for Snowflake, or to the password of the database user for Redshift.

The query tests in [tests_ehat/integration/test_cases](tests_ehat/integration/test_cases/) compare the result of a query
with the result of handwritten SQL on the same [test data](tests_ehat/fixtures/source_table_snapshots/).

### End-to-end tests

[tests_ehat/sf_civic](tests_ehat/sf_civic/) tests ehat against a realistic project, the [SF Civic example](examples/sf_civic/README.md).
The goal is that it covers every code path, so a pull request that changes what ehat returns, including errors and lists,
needs a test here that fails without the change. Show that in the pull request.

- Each file in `cases/` has the queries for one topic and the rows they must return for the made-up rows in `tables/`.
  Work out the rows yourself or with separate SQL. Don't copy them from ehat's output.
- For errors and lists, add a Python test next to the others.
- CI runs the queries on DuckDB, PostgreSQL, ClickHouse and Spark (for Databricks). If an engine can't compute a metric, ehat must refuse it.
  A change for only one engine needs a case that runs on that engine.
- Every metric and saved query must compile on all seven engines, apart from listed exceptions.
- If MetricFlow v2 returns something else for the same query, `metricflow_v2` in the case says what and why.
- CI fails if more lines of ehat than before aren't run by these tests. If a query can't run a line, add the reason:
  `# sf-civic: <reason>`. To check it yourself:

  ```bash
  git worktree add ../before $(git merge-base origin/main HEAD)
  hatch run dev-env:python scripts/ci_tests/check_sf_civic_coverage.py ../before
  ```

After adding a case or changing a definition, update the files that come from them. This needs [uv](https://docs.astral.sh/uv/):

```bash
(cd examples/sf_civic && uv run dbt parse --project-dir dbt_project --profiles-dir dbt_project --target duckdb && uv run python scripts/export_semantic_manifest.py)
uv run --project examples/sf_civic/metricflow_v2 python examples/sf_civic/metricflow_v2/compile_cases.py
```

### Persistent source schema

Many tests generate and execute SQL that depend on tables containing test data. By default, a
pytest fixture creates a temporary schema and populates it with the tables that are required by
the tests. This schema is referred to as the source schema. Creating the source schema (and
the associated tables) can be a slow process for some SQL engines. Since these tables generally
do not change often, functionality was added to use a source schema that is assumed to already
exist when running tests and persists between runs (a persistent source schema). In addition,
functionality was added to create the persistent source schema based on table definitions in the
repo. Because the name of the source schema is generated based on the hash of the data that's
supposed to be in the schema, the creating and populating the persistent source schema should
not be done concurrently as there are race conditions when creating tables and inserting data.

## Open a pull request

- Do one thing in each pull request.
- Include tests for new behavior and fixes.
- Add a line to the first section of [CHANGELOG.md](CHANGELOG.md) if the change affects users.
- Run `make lint` first.
