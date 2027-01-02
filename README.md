<img src="assets/icon.svg" alt="ehat icon" width="96">

# ehat

**ehat is a package aimed at bringing residual denormalization to 0.**

It is a trimmed fork of [MetricFlow](https://github.com/dbt-labs/metricflow) that writes better, faster and more accurate
SQL, designed for dynamic querying from agents.

In statistics, *ê* ("e-hat") is the residual: what is left over. Here, that is the wide, pre-joined tables that teams
still build because the SQL generated from their models is too slow or can't be trusted. An agent can ask for any metric
by any dimension, so nobody can build those tables in advance. The better the generated SQL, the fewer of them are left.

## What it does

A semantic manifest and a metric query go in, and SQL for the chosen engine comes out. ehat reads the same metric
definitions as MetricFlow: the manifest that dbt generates (`target/semantic_manifest.json`), or MetricFlow YAML.

It writes SQL for BigQuery, ClickHouse, Databricks, DuckDB, PostgreSQL, Redshift and Snowflake.

## How it differs from MetricFlow

- **More accurate:** fixes for queries that returned wrong numbers or failed, such as time offsets, date ranges, rolling
  totals and conversion metrics. The [changelog](CHANGELOG.md) lists each one.
- **Faster:** optional optimizers, such as one that adds up each day once in rolling metrics.
- **Smaller:** only the compiler is left. The dbt command line, warehouse adapters, telemetry and release tooling are gone.

The packages have new names, so ehat and MetricFlow can be installed side by side to compare their results.

## Choose between join paths

If events have an order and a subscription, and both have a customer, then `customer__country` could be either one. ehat
never guesses. The semantic model says which one it is, or that there is no default:

```yaml
semantic_model:
  name: events
  # `product__name` is an error that lists the full names to choose from.
  no_default_path_to: [product]
  entities:
    - name: order
      type: foreign
      expr: order_id
      # For metrics in this semantic model, `customer__country` is `order__customer__country`.
      default_path_to: [customer, region]
    - name: subscription
      type: foreign
      expr: subscription_id
```

- The validation of the manifest fails if a name with several paths isn't in one of these lists, and the error has the
  line to add. So run it in CI.
- A name with one path needs no setting, and neither does the semantic model's own `customer`, which is always used first.
- Other paths are available with their full names. The result of a query lists them as `other_paths`.
- The column in the result has the name from the query, e.g. `customer__country`.
- A simple metric can have a different path with `default_paths: {customer: subscription}`. A query can't change that, but
  it can use the full name.
- Each metric in a query uses its own path. `customer__country` can be the customer of the order for events, and the one of
  the subscription for refunds. `other_paths` has the path for each metric. For the same path in all metrics, use the full
  name. This also applies to the inputs of a derived metric, and the validation warns if they have both paths and
  different defaults.
- If an order has a customer with the role `buyer` and another one with the role `seller`, `customer__country` fails with
  `buyer__country` and `seller__country` to choose from. With `default_path_to: [customer]` for the buyer, it's
  `buyer__country`.

## Use it

ehat needs Python 3.15 and isn't on PyPI yet. Install it from a commit:

```sh
pip install "ehat @ git+https://github.com/ehat-dev/ehat.git@<commit>"
```

Compile a query to SQL. This doesn't need a connection to a warehouse:

```python
from pathlib import Path

from ehat import EhatCompiler

compiler = EhatCompiler.from_manifest_json(Path("target/semantic_manifest.json").read_text(), "duckdb")
result = compiler.compile(["revenue"], group_by=["metric_time__month"], where=["{{ Dimension('user__country') }} = 'US'"])
print(result.sql)
```

[`EhatCompiler`](ehat/compiler.py) also validates a manifest, lists its names and saved queries, and returns the tables
that a query reads. To run the SQL too, use [`EhatEngine.query`](ehat/engine/ehat_engine.py) with a
[`SqlClient`](ehat/protocols/sql_client.py) for your warehouse.

## Check the keys

ehat compiles queries without looking at the rows, so it relies on the keys in the manifest. If two rows of `customers` have
the same primary key, the orders of that customer count twice, without an error.
[`data_checks`](ehat/validation/data_checks.py) writes queries that look for this. Each returns the rows that break a rule, and
no rows if all is well. ehat never runs them by itself, so run them where you have a connection, for example after each load:

```python
from ehat.validation.data_checks import data_checks

for check in data_checks(compiler):
    rows = connection.execute(check.sql).fetchall()
    if rows:
        print(check.level.value, check.description, rows)
```

With two rows for customer 1, this prints:

```
fail No two rows of main.customers have the same `customer_id`. [(1, 2)]
```

| A query returns | `level` | What happens in queries |
| --- | --- | --- |
| Primary or unique keys that several rows have, and dates that are in a calendar twice | `fail` | Rows count more than once |
| Rows with the same natural key that are valid at the same time, each with the start of the next one | `fail` | Rows count more than once |
| The number of rows where a primary key, or the date of a calendar, is NULL | `fail` | No join finds these rows |
| The number of rows where a unique or natural key is NULL | `report` | No join finds these rows, which can be on purpose |
| Foreign keys without a row in a table that they can be joined to, and how many rows have them | `report` | The rows are in a group without a name |
| The number of rows where the date of a metric is NULL | `report` | The rows are in the total, but in no time range |
| Dates that aren't in a calendar with custom periods, and how many rows have them | `report` | The rows are in a period without a name, or in none if the metric has `join_to_timespine` |

- A key is checked in the way that metrics join it. If the tables have the same partition, the key has to be unique in each
  partition. If a table has validity dates, a foreign key needs a row that is valid at the date of the metric.
- NULL in a unique key is a `fail` if `min_by` or `max_by` uses the key to choose between rows with the same `order_by`.
- If all metrics with a date are from measures with a `where`, only those rows need the date. A `filter` of a metric makes no
  difference, so a check can report rows that the metric doesn't use.
- Semantic models that have the same key of the same table share a check. `checked_columns` lists all of them.
- A `description` has names and SQL from the manifest, and never a value from the rows.

These aren't checked:

- Days that are missing in a calendar. Metrics with an `offset_window` or `offset_to_grain`, cumulative metrics and
  `join_to_timespine` look up dates there, so a missing day can leave out rows or change a number.
- Foreign keys that are NULL, as that often means that there is none, and a `primary_entity`, as it has no column.
- The dates and partitions of a longer path. If an order gets the tier of its customer through `customers`, the check looks the
  tier up at the dates of the metrics about customers, or at any date if there are none, and not at the date of the order. In
  the same way, it doesn't compare a partition that only the orders and the tiers have.
- Keys with different types in two tables. Some warehouses find the text `'01'` and the text `'1'` for the number 1.
- Dates with a `measure`, as they're calculated in the query.

## Filter by rows in another table

An order can have many tags. Joining them would count an order once per tag, so `order__tag_name` can't be used like a
normal field. Use `EXISTS` in a filter instead, or [`EACH`](#group-by-rows-in-another-table) in a group-by:

```
EXISTS(order__tags WHERE tag_name = 'gift')
```

This is true if the order has at least one tag that meets the whole condition. An order with three gift tags counts once.
Everything else is normal SQL, so `NOT`, `AND`, `OR` and `CASE` work, also with other fields:

| Orders that | Filter |
| --- | --- |
| have a gift tag | `EXISTS(order__tags WHERE tag_name = 'gift')` |
| don't have a gift tag, or have no tags | `NOT EXISTS(order__tags WHERE tag_name = 'gift')` |
| have a tag other than gift | `EXISTS(order__tags WHERE tag_name <> 'gift')` |
| have only gift tags | `EXISTS(order__tags) AND NOT EXISTS(order__tags WHERE tag_name <> 'gift' OR tag_name IS NULL)` |
| have no tags | `NOT EXISTS(order__tags)` |
| have a tag that is both gift and heavy | `EXISTS(order__tags WHERE tag_name = 'gift' AND weight > 2)` |
| have a gift tag and a sale tag | `EXISTS(order__tags WHERE tag_name = 'gift') AND EXISTS(order__tags WHERE tag_name = 'sale')` |
| have a gift tag or are open | `EXISTS(order__tags WHERE tag_name = 'gift') OR {{ Dimension('order__status') }} = 'open'` |

`order__tags` is the entity `order`, and the name of the rows that belong to it. A model with the foreign entity `order`
has such rows. They're called by the name of the model, or by `related_name`:

```yaml
semantic_model:
  name: order_tags
  entities:
    - {name: order, type: foreign, expr: order_id, related_name: tags}
    - {name: product, type: foreign, expr: product_id}
```

A model can also link to itself. With `{name: employee, role: manager, type: foreign, related_name: reports}` in
`employees`, `EXISTS(employee__reports)` is for managers with at least one report. If the table has employees who are their
own manager, they count as their own report. Leave them out with `expr: NULLIF(manager_id, employee_id)`.

If a model links to the same entity twice, such as the buyer and the seller of a sale, each link needs its own
`related_name`.

In the condition, write the fields of a tag by their name, without braces. Fields of a model that the tag links to work
too, such as `product__category`. Other names are an error that lists the fields, so a condition can't compare a tag with a
field of its order. The time range of a query is about the metric, and not about the tags.

`EhatEngine.list_collections(metric_names)` returns the names and fields that can be used. Not available: models with
validity windows or partitions, and an `EXISTS` in another one. `EXISTS (SELECT ...)` goes to the warehouse unchanged.

To filter by a number of rows, use a [dimension with `agg: count`](#calculate-one-value-for-each-order), or a metric:
`{{ Metric('tag_count', ['order']) }} >= 3`.

## Group by rows in another table

There are two ways. A dimension such as `is_gift` splits the orders into two groups that add up to the total, and `EACH` has a
row for each tag, where an order can be in many of them.

### Calculate one value for each order

Put the calculation in a measure of the model that has the rows. Then point a dimension of the same model to it: `measure` is
the calculation, and `entity` is what gets the value:

```yaml
semantic_model:
  name: order_tags
  entities:
    - {name: order_tag, type: primary, expr: id}
    - {name: order, type: foreign, expr: order_id, related_name: tags}
  measures:
    - {name: gift_tags, agg: any, expr: tag_name = 'gift'}
    - {name: tag_count, agg: count}
  dimensions:
    - {name: is_gift, type: categorical, measure: gift_tags, entity: order}
    - {name: number_of_tags, type: categorical, measure: tag_count, entity: order}
---
semantic_model:
  name: shipments
  entities:
    - {name: shipment, type: primary, expr: shipment_id}
    - {name: order, type: foreign, expr: order_id}
  measures:
    - name: last_status
      agg: max_by
      expr: status
      where: status <> 'cancelled'
      agg_params: {order_by: shipped_at}
  dimensions:
    - {name: latest_status, type: categorical, measure: last_status, entity: order}
---
semantic_model:
  name: orders
  entities:
    - {name: order, type: primary, expr: order_id}
    - {name: customer, type: foreign, expr: customer_id}
  measures:
    - {name: first_ordered, agg: min, expr: ordered_at}
  dimensions:
    - name: first_order_at
      type: time
      type_params: {time_granularity: day}
      measure: first_ordered
      entity: customer
    - {name: status, type: categorical}
```

Then `order__is_gift`, `order__latest_status` and `customer__first_order_at__month` work like any other field, in a group-by and in
a filter. They're for everything that has the key of an order or customer, such as items with an `order_id`. This doesn't need
a model of the orders, and it makes no difference if there is one.

| `agg` | Value for an order | Without any rows |
| --- | --- | --- |
| `any` | Whether `expr` is true for at least one row | false |
| `count` | The number of rows, or with an `expr`, the number of values that aren't NULL | 0 |
| `count_distinct` | The number of different values | 0 |
| `sum` | The sum, or NULL if all values are NULL | 0 |
| `average`, `median` | The average or median, with decimals. NULL values don't count | NULL |
| `percentile` | The exact percentile, such as `agg_params: {percentile: 0.9}`. If it's between two values, so is the result | NULL |
| `stddev` | The sample standard deviation, or NULL if there are fewer than two values. NULL values don't count | NULL |
| `min`, `max` | The lowest or highest value | NULL |
| `min_by`, `max_by` | The value in the row with the lowest or highest `order_by`, also if it's NULL | NULL |

- `type: categorical` also fits numbers, such as `number_of_tags`.
- `expr`, `order_by` and the optional `where` are SQL for the columns of the table with the rows. `where` selects the rows to
  use. `order_by` is for `min_by` and `max_by`.
- `entity` can also be the `role` of an entity. A dimension without `measure` and `entity` describes the primary entity, as
  always.
- A metric can use the same measure, so the formula is only there once. Only such a measure needs a date
  (`agg_time_dimension`). Metrics can't use `any`, as true or false isn't a number. See "Use some rows in a metric".
- The measure and the dimension need different names.
- Is something true for every row? Use `any` with the opposite condition, such as `status IS NULL OR status <> 'delivered'`, and
  `NOT` in the filter. An order without any rows is included too.
- To count the rows with a condition, use `count` with `where`. It's the only `agg` that doesn't use the column with the name
  of the measure if there's no `expr`.
- Averages, medians, percentiles and standard deviations are floating-point numbers, so don't compare them with `=`. Very
  close values can differ in the last digit.
- For `min_by` and `max_by`, rows without an `order_by` come last. If several have the same one, the lowest or highest key of the
  table decides.
- Filters and time ranges of a query never change the value. The first order of a customer stays the same if the query is
  about March.
- In a row without an order, `any` is false and everything else is NULL. So `NOT order__is_gift` keeps an item that was sold
  without an order, like `NOT EXISTS(...)`. Only the months that `join_to_timespine` adds have NULL for `any`, as for every other
  field.
- A query without a metric lists the orders of the model where `order` is the primary entity. If there is none or more than one,
  that's an error, and the query needs a metric. Other fields can add rows as usual, e.g. `item` adds the items.
- The name has one definition. If the model of the orders also has an `is_gift`, that's an error.

Not available: models with validity windows or partitions, fields of other models in `expr`, and metrics that use such a
dimension as their date. `EXISTS(order__tags ...)` is only for filters, and can't be in an `expr`. `non_additive_dimension`,
`use_discrete_percentile` and `use_approximate_percentile` aren't available in a measure that a dimension uses.

### Calculate a dimension from other dimensions

SQL on the columns of a table goes in the model of that table. SQL on dimensions goes top-level, like a metric:

```yaml
dimension:
  name: order_kind
  entity: order
  type: categorical
  dimensions: [is_gift, status]
  expr: "CASE WHEN is_gift THEN 'gift' ELSE status END"
---
dimension:
  name: tag_count_group
  entity: order
  type: categorical
  dimensions: [number_of_tags]
  expr: "CASE WHEN number_of_tags = 0 THEN '0' WHEN number_of_tags <= 2 THEN '1-2' ELSE '3+' END"
```

Here, `status` is a dimension in the model of the orders, and `is_gift` and `number_of_tags` are calculated from the tags. A
column has to be a dimension before `expr` can use it. Then `order__order_kind` works like any other field, also as
`item__order__order_kind`, for a role such as `first_order__order_kind`, and in the filter of a metric.

- `dimensions` lists the names that `expr` uses, next to the [metrics](#use-a-metric-in-a-dimension). They're categorical dimensions of the same entity, from any semantic model, and
  each of them has one definition. A name can't be an input if a warehouse reads it as something else, such as `true` and
  `user`, or if it always needs quotes, such as `group`. A word that only some warehouses reserve is allowed, and can fail on
  those, such as `type` on Redshift.
- An input with values that are valid for a period needs a metric in the query, as its date says which value to use.
- `expr` can use functions that return one value for one row, also with the unit of a date, such as `DATE_TRUNC(signup, MONTH)`
  on BigQuery. Aggregations, window functions, functions that return many rows such as `unnest`, and `COLUMNS` and `IDENTIFIER`
  are errors when the manifest is checked. So are subqueries, a table in front of a name, and a name that isn't listed, unless
  it can be the unit of a date. The check only sees what the SQL parser sees, so the warehouse can still refuse an `expr`.
- The name has to be new for the entity. It can't be the name of another entity or a role either, as `order__customer` can
  already be the key of the customer.
- In a row without an order, the value is NULL. An order without tags has the `tag_count_group` `'0'`. An item with an order that
  isn't in `orders` still gets a calculated value, where `status` is NULL.
- As in the section above, a query without a metric lists the orders of the model where `order` is the primary entity. The
  tables of the inputs don't add any. For a role such as `first_order__order_kind`, such a query only works if all inputs are
  metrics or have a `measure`.

Not available yet: times, other top-level dimensions and dimensions of other entities in `dimensions`, `type: time`, and the use
of such a dimension inside of `EXISTS` or `EACH`.

#### Use a metric in a dimension

List the metrics in `metrics`, for example to group customers by their revenue:

```yaml
dimension:
  name: customer_group
  entity: customer
  type: categorical
  dimensions: [region]
  metrics: [revenue]
  expr: "CASE WHEN revenue > 1000 AND region = 'eu' THEN 'big eu' ELSE 'other' END"
```

`revenue` is what a query of `revenue` by `customer` returns, over all time. A date or a filter in the query that uses
`customer__customer_group` doesn't change it, so a customer is in the same group in every month. A filter in the definition of the
metric counts.

- It's always about the entity itself. `seller__customer_group` is from what the seller bought as a customer, and
  `manager__pay_group` from the manager's own pay.
- With only `metrics`, the dimension works wherever the key of the customer is, also if no semantic model has a row for each
  customer. Without a metric in the query, there has to be one, as it has the customers to list.
- A customer without orders has the `revenue` 0. A count is 0 too, other aggregations are NULL, and `fill_nulls_with` comes first.
  If a customer has orders and all amounts are NULL, the `revenue` is NULL. For a ratio or a derived metric, a customer that isn't
  in the result of its query has NULL. To get a 0 for its inputs, list those instead and write the formula in the `expr`.
- Simple, ratio and derived metrics work. Cumulative and conversion metrics and offsets need a date, so they're errors, also
  further inside and in the filter of a metric.
- Each simple metric needs a path to the customer, or a [default](#choose-between-join-paths) if there are several. A role only
  counts if it's the default.
- A dimension can't use a metric that depends on the dimension itself, for example in its filter, or one with the name of the
  entity.
- A new order can change the group of a customer in every month. So `map_affected_buckets` asks for a full rebuild if a table that
  the metric reads has changed.

### One row for each tag

For the revenue of the orders with each tag, use `EACH` in the group-by. It needs nothing in the manifest:

```python
engine.query(EhatQueryRequest.create(metric_names=["revenue"], group_by_names=["EACH(order__tags.tag_name)"]))
```

| each_order__tags__tag_name | revenue |
| --- | --- |
| gift | 30 |
| sale | 60 |
| NULL | 240 |

- The row for `gift` is the same query with the filter `EXISTS(order__tags WHERE tag_name = 'gift')`. An order with three
  gift tags counts once.
- The row with NULL has the orders that are in no other row. They have no tags, or only tags without a name. A row without
  an order is there too, such as an item that was sold without one.

A metric that fills missing dates works as in other group-bys: a tag has no row for a date without orders with that tag, and
a date without any orders is 0 in the row with NULL.

An order with a gift tag and a sale tag is in both rows, so **the rows can add up to more than the total**. Here, they're
330 and the total is 310. `overlapping_group_bys` in the result has the names of these columns, so that an app knows not to
show the rows as parts of a whole. It's empty if nothing can overlap.

To use only some of the tags, add a condition: `EACH(order__tags.tag_name WHERE weight > 2)`. It works like the one in
`EXISTS`. Orders without such a tag are in the row with NULL. A filter of the query is different, as it selects orders: with
`EXISTS(order__tags WHERE tag_name = 'gift')`, the result still has a row for the other tags of these orders.

The fields are the same as in `EXISTS`, so those of models with validity windows or partitions aren't available.

`EACH` works together with other group-bys, several metrics and in saved queries. To order by it, repeat it in the order-by,
such as `-EACH(order__tags.tag_name)`.

`list_group_bys(metric_names)` also returns the `EACH(...)` that these metrics can use. The name is the text for the query, and
`groups_can_overlap` is true for those.

It can't group by a date of the tags yet. Every metric needs the order, and can't be about the tags themselves. Group the
number of tags by `tag__tag_name`, in a separate query.

### More than one `EACH`

With two tables, there's a row for each combination that an order has, and the order counts once in each:

```
EACH(order__tags.tag_name), EACH(order__items.product__category)
```

The row for `gift` and `toys` is the same query with both filters: `EXISTS(order__tags WHERE tag_name = 'gift')` and
`EXISTS(order__items WHERE product__category = 'toys')`. NULL in one column means that the order has no value there.

Two fields of the same table are about the same tag:

```
EACH(order__tags.tag_name), EACH(order__tags.color)
```

The row for `gift` and `red` has the orders with a red gift tag: `EXISTS(order__tags WHERE tag_name = 'gift' AND color = 'red')`.
An order with a blue gift tag and a red sale tag isn't in it.

This needs the same rows and the same condition. Two paths to the same entity have the same rows, such as
`order__customer__visits` and `tag__order__customer__visits`. The exception is a longer name through a role: use
`buyer__inviter__notes` for both fields, not `buyer__user__inviter__notes` for one of them. Write the condition the same way
each time: `weight > 2` and `2 < weight` are different conditions, and it's an error if two only differ in spaces or in upper
and lower case. This includes texts in quotes, such as `'Gift'` and `'gift'`. With different conditions, the tags can be
different ones, as with two tables.

If a field is used with two conditions, the second column is called `each_order__tags__tag_name__2`. The condition can be left
out in the order-by if only one of them is possible.

PostgreSQL cuts column names after 63 characters, as for any group-by. A long name in `overlapping_group_bys` is then longer
than the column in the result. Two long names that start the same, such as one field with two conditions, are an error there,
or two columns with the same name.

### Split an amount instead

If a deal has two owners, `EACH` counts the full amount for both. To give each of them a share, the shares have to be data.
Make a table with one row for each owner of a deal, and a row without an owner for what's left:

```yaml
semantic_model:
  name: deal_shares
  defaults: {agg_time_dimension: closed_at}
  entities:
    - {name: deal_share, type: primary, expr: id}
    - {name: deal, type: foreign, expr: deal_id}
  measures:
    - {name: allocated_amount, agg: sum, create_metric: true}
  dimensions:
    - {name: person, type: categorical}
    - {name: closed_at, type: time, type_params: {time_granularity: day}}
```

`allocated_amount` by `deal_share__person` adds up to the total.

## Use some rows in a metric

A measure can have a `where`, and it can take its value from one row with `min_by` or `max_by`. Metrics use it like any other
measure:

```yaml
measures:
  - {name: shipped_orders, agg: count, where: status = 'shipped', create_metric: true}
  - {name: last_price, agg: max_by, expr: price, agg_params: {order_by: ordered_at}, create_metric: true}
```

`shipped_orders` by month next to `revenue` still has the revenue of the months without a shipped order. The count is empty
there, or its `fill_nulls_with`, as for a metric with a `filter`. The `where` is SQL for the columns of the table, and removes
rows before anything else. The `filter` of a metric is for declared dimensions, also of other tables. A metric can have both,
and a metric on a measure with a `where` can't turn that off.

`last_price` by month is the price of the last order in each month. By region and month, it's the last one in that region and
month, and in a cumulative metric, the last one up to that day.

- Filters, joins and `EACH` come before the choice. So with a filter on open orders, it's the last open order.
- Rows without an `order_by` come last. If several rows have the same one, the lowest key of the table decides for `min_by`, and
  the highest for `max_by`. If the value in the row is NULL, the result is NULL.
- It's one row for each group, and not a balance. For the sum of the last row of each account, use `agg: sum` with a
  `non_additive_dimension`.
- A metric with its own `agg` can use `min_by` and `max_by` as well, with the `order_by` in `agg_params`. It can't have a
  `where`. Use a `filter`.
- These are errors with `min_by` and `max_by`: models without a primary or unique entity, models with validity windows or
  partitions, `non_additive_dimension`, `fill_nulls_with`, `period_agg: average`, and conversion metrics. A conversion metric
  can count the rows of a measure with a `where`.
- PostgreSQL has no `MAX` for true or false. For a metric that works in every warehouse, use
  `expr: CASE WHEN is_paid THEN 1 ELSE 0 END`.
- BigQuery can't group a window function by a floating-point number. If you get an error for such a dimension, cast it in its
  `expr`.
- The optimizer never combines metrics with a different `where` or `order_by` in one step, so each of them reads the table. A
  cumulative `min_by` or `max_by` is slower than a cumulative sum, as it can't add up the days first.

## Standard deviation

`agg: stddev` is the sample standard deviation, in a measure or in a metric with its own `agg`:

```yaml
measures:
  - {name: price_spread, agg: stddev, expr: price, create_metric: true}
```

For the prices 2, 4, 4, 4, 5, 5, 7 and 9, it's 2.138. It's a floating-point number in every warehouse.

- NULL values don't count. With no value or only one, the result is NULL.
- It can't be added up from parts. A cumulative metric calculates it from all rows in the window, so that's slower than a
  cumulative sum.
- `fill_nulls_with` is an error, as 0 would say that all values are the same. Conversion metrics can't use it, as they need a
  number of events.
- A NaN or an infinity in the values isn't supported. It can stop the whole query on DuckDB, also for the other groups. If it's
  the only value in its group, the result is NULL.
- Values become floating-point first, so for numbers with more than about 15 digits, differences in the last digits are lost.

## Count the rows with a condition

There are two ways, which differ if a group has no such row:

| Measure | A group without an open order |
| --- | --- |
| `{name: open_orders, agg: sum, expr: CASE WHEN status = 'open' THEN 1 ELSE 0 END}` | 0 |
| `{name: open_orders, agg: count, where: status = 'open'}` | No row, or empty next to other metrics |

A metric with its own `agg` uses `agg: count`, `expr: "1"` and a `filter` for the second way. With a `non_additive_dimension`,
use the first way. The second one only chooses from the days that have an open order, so it can give the count of another day.
Which day it is depends on the `window_choice`.

MetricFlow's `sum_boolean` was the first way. It doesn't exist in ehat, and the error has the replacement.

## Divide in a derived metric

The `expr` of a derived metric goes to the warehouse as you wrote it, so the warehouse's rules for `/` apply:

| `expr: revenue / orders` | Result |
| --- | --- |
| ClickHouse, decimals `1.59` and `2.00` | `0.79`, as it keeps the two decimal places of `revenue` |
| PostgreSQL, whole numbers `3` and `2` | `1` |

To keep the decimal places, use a metric of type `ratio`, or write `revenue * 1.0 / orders`.

## Work on it

[ARCHITECTURE.md](ARCHITECTURE.md) shows where a change belongs. [CONTRIBUTING.md](CONTRIBUTING.md) covers setup and
tests.

## License and credit

ehat is built on [MetricFlow](https://github.com/dbt-labs/metricflow) by [dbt Labs](https://www.getdbt.com/) and its
contributors, forked at commit
[`4dd212bd`](https://github.com/dbt-labs/metricflow/commit/4dd212bdeac462b70c968410666d0f3ffc815ce8). Both are under the
[Apache 2.0 license](LICENSE). ehat is not affiliated with or endorsed by dbt Labs. See [NOTICE](NOTICE) and
[ATTRIBUTION.md](ATTRIBUTION.md).

MetricFlow versions before 0.209.0 were released under other licenses (Affero GPL up to 0.140.0, then BSL). ehat was
forked after the change to Apache 2.0.
