test_name: test_query_with_cumulative_metric_in_where_filter
test_filename: test_metric_filter_rendering.py
docstring:
  Tests a query with a cumulative metric in the query-level where filter.

  Note this cumulative metric has no window / grain to date.
sql_engine: Postgres
---
WITH dim_listings_latest_rows AS (
  -- Read Elements From Semantic Model 'listings_latest'
  SELECT
    user_id AS "user"
    , 1 AS __listings
  FROM ***************************.dim_listings_latest
)

, revenue_all_time_by_user AS (
  -- Read Elements From Semantic Model 'revenue'
  SELECT
    user_id AS "user"
    , SUM(revenue) AS user__revenue_all_time
  FROM ***************************.fct_revenue
  GROUP BY user_id
)

SELECT
  SUM(dim_listings_latest_rows.__listings) AS listings
FROM dim_listings_latest_rows
LEFT OUTER JOIN revenue_all_time_by_user
  ON dim_listings_latest_rows."user" = revenue_all_time_by_user."user"
WHERE COALESCE(revenue_all_time_by_user.user__revenue_all_time, CASE
  WHEN dim_listings_latest_rows."user" IS NULL
    THEN NULL
  WHEN revenue_all_time_by_user."user" IS NULL
    THEN 0
END) > 1
