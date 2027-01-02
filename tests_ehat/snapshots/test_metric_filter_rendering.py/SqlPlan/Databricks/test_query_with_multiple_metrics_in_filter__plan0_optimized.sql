test_name: test_query_with_multiple_metrics_in_filter
test_filename: test_metric_filter_rendering.py
docstring:
  Tests a query with 2 simple metrics in the query-level where filter.
sql_engine: Databricks
---
WITH dim_listings_latest_rows AS (
  -- Read Elements From Semantic Model 'listings_latest'
  SELECT
    listing_id AS listing
    , 1 AS __listings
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

, bookers_by_listing AS (
  -- Read Elements From Semantic Model 'bookings_source'
  SELECT
    listing_id AS listing
    , COUNT(DISTINCT guest_id) AS listing__bookers
  FROM ***************************.fct_bookings
  GROUP BY listing_id
)

SELECT
  SUM(dim_listings_latest_rows.__listings) AS listings
FROM dim_listings_latest_rows
LEFT OUTER JOIN bookings_by_listing
  ON dim_listings_latest_rows.listing = bookings_by_listing.listing
LEFT OUTER JOIN bookers_by_listing
  ON dim_listings_latest_rows.listing = bookers_by_listing.listing
WHERE COALESCE(bookings_by_listing.listing__bookings, CASE
  WHEN dim_listings_latest_rows.listing IS NULL
    THEN NULL
  WHEN bookings_by_listing.listing IS NULL
    THEN 0
END) > 2 AND COALESCE(bookers_by_listing.listing__bookers, CASE
  WHEN dim_listings_latest_rows.listing IS NULL
    THEN NULL
  WHEN bookers_by_listing.listing IS NULL
    THEN 0
END) > 1
