{{ config(materialized='incremental', unique_key='permit_record_id') }}

-- SF Building Permits with multi-date lifecycle (filed -> approved -> issued), EAS + 3x3 nearest-block
-- snapping, validated surrogate geo_id, and neighborhood-first precinct hierarchy.
with dedup as (
    select *
    from (
        select
            *,
            row_number() over (
                partition by permit_record_id
                order by
                    status_date desc nulls last,
                    last_activity_date desc nulls last,
                    issued_date desc nulls last,
                    permit_number asc nulls last,
                    permit_record_id asc
            ) as rn
        from {{ ref('stg_building_permits') }}
    ) t
    where rn = 1
),
addr_lookup as (
    select
        normalized_address,
        min(block_cnn) as mapped_block_cnn
    from {{ ref('dim_addresses') }}
    where normalized_address is not null
      and block_cnn is not null
    group by normalized_address
),
{{ nearest_block_by_geo('dedup', 'latitude', 'longitude', 'geo_nearest') }},
enriched as (
    select
        p.permit_record_id as permit_record_id,
        p.permit_number as permit_number,
        p.permit_type_code as permit_type_code,
        p.permit_type_desc as permit_type_desc,
        p.permit_status as permit_status,
        p.filed_date as filed_date,
        p.approved_date as approved_date,
        p.issued_date as issued_date,
        p.status_date as status_date,
        p.last_activity_date as last_activity_date,
        p.estimated_cost_usd as estimated_cost_usd,
        p.revised_cost_usd as revised_cost_usd,
        p.existing_use as existing_use,
        p.proposed_use as proposed_use,
        p.existing_units as existing_units,
        p.proposed_units as proposed_units,
        p.normalized_address as normalized_address,
        p.parcel_number as parcel_number,
        coalesce(a.mapped_block_cnn, gb.mapped_block_cnn) as block_cnn,
        coalesce(nh_own.neighborhood_id, b.neighborhood_id) as neighborhood_id,
        b.precinct_id as block_precinct_id,
        coalesce(p.supervisor_district_num, b.supervisor_district_num) as supervisor_district_num,
        b.tenant_id as block_tenant_id,
        p.zip_code as zip_code,
        p.latitude as latitude,
        p.longitude as longitude
    from dedup p
    left join addr_lookup a
        on p.normalized_address = a.normalized_address
    left join geo_nearest gb
        on p.latitude = gb.src_lat
       and p.longitude = gb.src_lon
    left join {{ ref('dim_street_blocks') }} b
        on coalesce(a.mapped_block_cnn, gb.mapped_block_cnn) = b.block_cnn
    left join {{ ref('dim_neighborhoods') }} nh_own
        on p.neighborhood_name = nh_own.neighborhood_name
),
resolved as (
    select
        e.permit_record_id as permit_record_id,
        e.permit_number as permit_number,
        e.permit_type_code as permit_type_code,
        e.permit_type_desc as permit_type_desc,
        e.permit_status as permit_status,
        e.filed_date as filed_date,
        w.weather_date as weather_date,
        e.approved_date as approved_date,
        e.issued_date as issued_date,
        e.status_date as status_date,
        e.last_activity_date as last_activity_date,
        {{ bool_flag('e.issued_date is not null') }} as is_issued,
        {{ bool_flag("e.issued_date is not null and e.issued_date >= e.filed_date and e.issued_date <= " ~ add_days('e.filed_date', 30)) }} as is_issued_within_30d,
        case when e.issued_date >= e.filed_date then {{ days_between('e.filed_date', 'e.issued_date') }} end as days_to_issue,
        coalesce(e.estimated_cost_usd, {{ dec_zero(18, 2) }}) as estimated_cost_usd,
        -- Ignore zero revised_cost placeholders on filed/withdrawn permits when estimated_cost is positive
        case
            when e.revised_cost_usd is not null and e.revised_cost_usd > {{ dec_zero(18, 2) }} then e.revised_cost_usd
            else coalesce(e.estimated_cost_usd, {{ dec_zero(18, 2) }})
        end as effective_cost_usd,
        e.existing_use as existing_use,
        e.proposed_use as proposed_use,
        e.existing_units as existing_units,
        e.proposed_units as proposed_units,
        -- Use SF DBI permit_type_code (1/2 = new construction, 6 = demolition) when one side is null
        case
            when e.proposed_units is not null and e.existing_units is not null then e.proposed_units - e.existing_units
            when e.permit_type_code in ('1', '2') and e.proposed_units is not null then e.proposed_units
            when e.permit_type_code = '6' and e.existing_units is not null then -e.existing_units
            else 0
        end as net_new_units,
        e.normalized_address as normalized_address,
        e.parcel_number as parcel_number,
        e.block_cnn as block_cnn,
        e.neighborhood_id as neighborhood_id,
        coalesce(nh.primary_precinct_id, e.block_precinct_id) as precinct_id,
        e.supervisor_district_num as supervisor_district_num,
        coalesce(
            nullif(nullif(sd.tenant_id, ''), 'tenant_sf_citywide'),
            nullif(nullif(nh.primary_tenant_id, ''), 'tenant_sf_citywide'),
            nullif(nullif(e.block_tenant_id, ''), 'tenant_sf_citywide'),
            'tenant_sf_citywide'
        ) as tenant_id,
        e.zip_code as zip_code,
        e.latitude as latitude,
        e.longitude as longitude
    from enriched e
    left join {{ ref('dim_neighborhoods') }} nh
        on e.neighborhood_id = nh.neighborhood_id
    left join {{ ref('dim_supervisor_districts') }} sd
        on e.supervisor_district_num = sd.supervisor_district_num
    left join {{ ref('dim_weather_daily') }} w
        on e.filed_date = w.weather_date
)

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
    block_cnn,
    neighborhood_id,
    precinct_id,
    supervisor_district_num,
    {{ geo_surrogate_id('block_cnn', 'neighborhood_id', 'precinct_id', 'supervisor_district_num') }} as geo_id,
    tenant_id,
    zip_code,
    latitude,
    longitude
from resolved
