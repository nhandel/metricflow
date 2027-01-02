# Local Data Warehouses

This folder includes utilities to run data warehouses for local development. See the [Contributing guide](../CONTRIBUTING.md)
to ensure your environment is setup properly.

## DuckDB

By default, tests will run with DuckDB.

## PostgreSQL

We assume that you have PostgreSQL and Docker installed in your environment.

In a separate terminal window, run PostgreSQL in the background. Note - you MUST have Docker running on localhost in order for the PostgreSQL container to spin up.

```sh
make postgres
```

Then, when running `pytest`, ensure that `EHAT_SQL_ENGINE_URL` and `EHAT_SQL_ENGINE_PASSWORD` are setup
to access the PostgreSQL instance.

```sh
export EHAT_SQL_ENGINE_URL="postgresql://ehat@localhost:5432/ehat"
export EHAT_SQL_ENGINE_PASSWORD="ehat"

make test-postgres
```

## ClickHouse

ClickHouse support is **experimental**. Compiled SQL carries `SETTINGS join_use_nulls = 1`
so unmatched outer-join cells are SQL NULL rather than ClickHouse's type defaults (`0`, `''`).
A total without a group checks `COUNT(*) > 0`, so it is NULL over no rows, as in other engines. To keep such totals fast,
include `COUNT(*)` in projections.
`FINAL` for ReplacingMergeTree tables is not emitted. Every pull request runs the tests on ClickHouse.

We assume that you have Docker installed in your environment.

In a separate terminal window, run ClickHouse in the background. Note - you MUST have Docker running on localhost in order for the ClickHouse container to spin up.

```sh
make clickhouse
```

Then run the ClickHouse suite:

```sh
export EHAT_SQL_ENGINE_URL="clickhouse://ehat@localhost:8123/ehat"
export EHAT_SQL_ENGINE_PASSWORD="ehat"

make test-clickhouse
```

The Hatch environment uses these values when present and otherwise defaults to
`localhost:8123` with the password `ehat`.

The ClickHouse container exposes:

- Port 8123: HTTP interface
- Port 9000: Native protocol interface

Default credentials:

- Database: `ehat`
- User: `ehat`
- Password: `ehat`

## Spark, for Databricks

Databricks has no local version, but its SQL is built on open-source Spark SQL. Every pull request runs the SQL for
Databricks on Spark, which finds most SQL that Databricks would reject. It doesn't cover what only Databricks has, such as
Unity Catalog and Photon.

Spark runs in the test process, so there is no server to start. It needs Java 17 or later.

```sh
make test-spark
```
