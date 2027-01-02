test_name: test_filter_by_metric_in_same_semantic_model_as_queried_metric
test_filename: test_metric_filter_rendering.py
docstring:
  Tests a query with a simple metric in the query-level where filter.
sql_engine: Databricks
---
SELECT
  COUNT(DISTINCT fct_bookings.guest_id) AS bookers
FROM ***************************.fct_bookings
LEFT OUTER JOIN (
  -- Read Elements From Semantic Model 'bookings_source'
  SELECT
    guest_id AS guest
    , SUM(booking_value) AS guest__booking_value
  FROM ***************************.fct_bookings
  GROUP BY guest_id
) booking_value_by_guest
  ON fct_bookings.guest_id = booking_value_by_guest.guest
WHERE COALESCE(booking_value_by_guest.guest__booking_value, CASE
  WHEN fct_bookings.guest_id IS NULL
    THEN NULL
  WHEN booking_value_by_guest.guest IS NULL
    THEN 0
END) > 1.00
