{{ config(materialized='incremental', unique_key='permit_record_id') }}
-- depends_on: {{ ref('dim_geo_hierarchy') }}

-- SF Building Permits with multi-date lifecycle (filed -> approved -> issued), normalized to
-- surrogate geo_id -> dim_geo_hierarchy and tenant_id.
select
    permit_record_id,
    permit_number,
    permit_type_code,
    permit_type_desc,
    permit_status,
    filed_date,
    weather_date,
    approved_date,
    issued_date,
    status_date,
    last_activity_date,
    is_issued,
    is_issued_within_30d,
    days_to_issue,
    estimated_cost_usd,
    effective_cost_usd,
    existing_use,
    proposed_use,
    existing_units,
    proposed_units,
    net_new_units,
    normalized_address,
    parcel_number,
    geo_id,
    tenant_id,
    zip_code,
    latitude,
    longitude,
    'DBI' as department_code
from {{ ref('int_building_permits') }}
