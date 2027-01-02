test_name: test_metric_filtered_by_itself
test_filename: test_metric_filter_rendering.py
docstring:
  Tests a query for a metric that filters by the same metric.
sql_engine: Databricks
---
SELECT
  COUNT(DISTINCT fct_bookings.guest_id) AS bookers
FROM ***************************.fct_bookings
LEFT OUTER JOIN (
  -- Read Elements From Semantic Model 'bookings_source'
  SELECT
    listing_id AS listing
    , COUNT(DISTINCT guest_id) AS listing__bookers
  FROM ***************************.fct_bookings
  GROUP BY listing_id
) bookers_by_listing
  ON fct_bookings.listing_id = bookers_by_listing.listing
WHERE COALESCE(bookers_by_listing.listing__bookers, CASE
  WHEN fct_bookings.listing_id IS NULL
    THEN NULL
  WHEN bookers_by_listing.listing IS NULL
    THEN 0
END) > 1.00
