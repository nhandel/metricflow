test_name: test_inner_query_single_hop
test_filename: test_metric_filter_rendering.py
docstring:
  Tests rendering for a metric filter using a one-hop join in the inner query.
sql_engine: BigQuery
---
SELECT
  COUNT(DISTINCT third_hop_table.customer_third_hop_id) AS third_hop_count
FROM ***************************.third_hop_table
LEFT OUTER JOIN (
  -- Read Elements From Semantic Model 'customer_other_data'
  SELECT
    customer_third_hop_id AS customer_id__customer_third_hop_id
    , SUM(1) AS customer_id__customer_third_hop_id__paraguayan_customers
  FROM ***************************.customer_other_data
  WHERE country = 'paraguay'
  GROUP BY customer_id__customer_third_hop_id
) paraguayan_customers_by_customer_third_hop_id
  ON third_hop_table.customer_third_hop_id = paraguayan_customers_by_customer_third_hop_id.customer_id__customer_third_hop_id
WHERE COALESCE(paraguayan_customers_by_customer_third_hop_id.customer_id__customer_third_hop_id__paraguayan_customers, CASE
  WHEN third_hop_table.customer_third_hop_id IS NULL
    THEN NULL
  WHEN paraguayan_customers_by_customer_third_hop_id.customer_id__customer_third_hop_id IS NULL
    THEN 0
END) > 0
