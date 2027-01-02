test_name: test_metric_with_metric_in_where_filter
test_filename: test_metric_filter_rendering.py
docstring:
  Tests a query with a metric in the metric-level where filter.
sql_engine: Databricks
---
WITH dim_listings_latest_rows AS (
  -- Read Elements From Semantic Model 'listings_latest'
  SELECT
    DATE_TRUNC('day', created_at) AS metric_time__day
    , listing_id AS listing
    , 1 AS __active_listings
  FROM ***************************.dim_listings_latest
)

, bookings_by_listing AS (
  -- Read Elements From Semantic Model 'bookings_source'
  SELECT
    listing_id AS listing
    , SUM(1) AS listing__bookings
  FROM ***************************.fct_bookings
  GROUP BY listing_id
)

SELECT
  dim_listings_latest_rows.metric_time__day
  , SUM(dim_listings_latest_rows.__active_listings) AS active_listings
FROM dim_listings_latest_rows
LEFT OUTER JOIN bookings_by_listing
  ON dim_listings_latest_rows.listing = bookings_by_listing.listing
WHERE COALESCE(bookings_by_listing.listing__bookings, CASE
  WHEN dim_listings_latest_rows.listing IS NULL
    THEN NULL
  WHEN bookings_by_listing.listing IS NULL
    THEN 0
END) > 2
GROUP BY dim_listings_latest_rows.metric_time__day
