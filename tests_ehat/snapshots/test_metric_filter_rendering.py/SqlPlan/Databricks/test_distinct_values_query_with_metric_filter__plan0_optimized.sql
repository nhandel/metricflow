test_name: test_distinct_values_query_with_metric_filter
test_filename: test_metric_filter_rendering.py
docstring:
  Tests a distinct values query with a metric in the query-level where filter.
sql_engine: Databricks
---
SELECT
  COALESCE(dim_lux_listing_id_mapping.listing_id, bookings_by_listing.listing) AS listing
FROM ***************************.dim_lux_listing_id_mapping
FULL OUTER JOIN (
  -- Read Elements From Semantic Model 'bookings_source'
  SELECT
    listing_id AS listing
    , SUM(1) AS listing__bookings
  FROM ***************************.fct_bookings
  GROUP BY listing_id
) bookings_by_listing
  ON dim_lux_listing_id_mapping.listing_id = bookings_by_listing.listing
WHERE COALESCE(bookings_by_listing.listing__bookings, CASE
  WHEN COALESCE(dim_lux_listing_id_mapping.listing_id, bookings_by_listing.listing) IS NULL
    THEN NULL
  WHEN bookings_by_listing.listing IS NULL
    THEN 0
END) > 2
GROUP BY COALESCE(dim_lux_listing_id_mapping.listing_id, bookings_by_listing.listing)
