test_name: test_inner_query_multi_hop
test_filename: test_metric_filter_rendering.py
docstring:
  Tests rendering for a metric filter using a two-hop join in the inner query.
sql_engine: ClickHouse
---
WITH bridge_table_with_customer_other_data AS (
  SELECT
    toStartOfDay(bridge_table.ds_partitioned) AS ds_partitioned__day
    , bridge_table.account_id AS account_id
    , customer_other_data.customer_third_hop_id AS customer_id__customer_third_hop_id
  FROM ***************************.bridge_table
  LEFT OUTER JOIN ***************************.customer_other_data
    ON bridge_table.customer_id = customer_other_data.customer_id
)

, txn_count_by_customer_third_hop_id AS (
  SELECT
    bridge_table_with_customer_other_data.customer_id__customer_third_hop_id AS account_id__customer_id__customer_third_hop_id
    , SUM(account_month_txns.txn_count) AS account_id__customer_id__customer_third_hop_id__txn_count
  FROM ***************************.account_month_txns
  LEFT OUTER JOIN bridge_table_with_customer_other_data
    ON account_month_txns.account_id = bridge_table_with_customer_other_data.account_id
      AND toStartOfDay(account_month_txns.ds_partitioned) = bridge_table_with_customer_other_data.ds_partitioned__day
  GROUP BY bridge_table_with_customer_other_data.customer_id__customer_third_hop_id
)

SELECT
  COUNT(DISTINCT third_hop_table.customer_third_hop_id) AS third_hop_count
FROM ***************************.third_hop_table
LEFT OUTER JOIN txn_count_by_customer_third_hop_id
  ON third_hop_table.customer_third_hop_id = txn_count_by_customer_third_hop_id.account_id__customer_id__customer_third_hop_id
WHERE COALESCE(txn_count_by_customer_third_hop_id.account_id__customer_id__customer_third_hop_id__txn_count, CASE
  WHEN third_hop_table.customer_third_hop_id IS NULL
    THEN NULL
  WHEN txn_count_by_customer_third_hop_id.account_id__customer_id__customer_third_hop_id IS NULL
    THEN 0
END) > 2
SETTINGS join_use_nulls = 1
