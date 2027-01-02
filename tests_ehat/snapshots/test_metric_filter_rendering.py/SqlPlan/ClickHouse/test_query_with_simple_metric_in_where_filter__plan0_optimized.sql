test_name: test_query_with_simple_metric_in_where_filter
test_filename: test_metric_filter_rendering.py
docstring:
  Tests a query with a simple metric in the query-level where filter.
sql_engine: ClickHouse
---
WITH dim_listings_latest_rows AS (
  SELECT
    listing_id AS listing
    , 1 AS __listings
  FROM ***************************.dim_listings_latest
)

, bookings_by_listing AS (
  SELECT
    listing_id AS listing
    , SUM(1) AS listing__bookings
  FROM ***************************.fct_bookings
  GROUP BY listing_id
)

SELECT
  CASE WHEN COUNT(*) > 0 THEN SUM(dim_listings_latest_rows.__listings) END AS listings
FROM dim_listings_latest_rows
LEFT OUTER JOIN bookings_by_listing
  ON dim_listings_latest_rows.listing = bookings_by_listing.listing
WHERE COALESCE(bookings_by_listing.listing__bookings, CASE
  WHEN dim_listings_latest_rows.listing IS NULL
    THEN NULL
  WHEN bookings_by_listing.listing IS NULL
    THEN 0
END) > 2
SETTINGS join_use_nulls = 1
