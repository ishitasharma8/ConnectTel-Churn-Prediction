-- Stage 3 creates derived tables only. raw_telecom_churn is not modified.
DROP TABLE IF EXISTS prepared_churn_features;

CREATE TABLE prepared_churn_features AS
SELECT
    gender,
    age,
    region_circle,
    connection_type,
    plan_type,
    contract_type,
    base_plan_category,
    tenure_months,
    monthly_charges,
    total_charges,
    avg_data_gb_month,
    avg_voice_mins_month,
    sms_count_month,
    overage_charges,
    is_family_plan,
    is_multi_service,
    network_issues_3m,
    dropped_call_rate,
    avg_data_speed_mbps,
    num_complaints_3m,
    num_complaints_12m,
    call_center_interactions_3m,
    last_complaint_resolution_days,
    app_logins_30d,
    selfcare_transactions_30d,
    auto_pay_enrolled,
    late_payment_flag_3m,
    avg_payment_delay_days,
    arpu,
    segment_value,
    nps_score,
    service_rating_last_6m,
    CASE
        WHEN tenure_months = 0 THEN NULL
        ELSE total_charges * 1.0 / tenure_months
    END AS avg_charge_per_tenure_month,
    CASE
        WHEN monthly_charges = 0 THEN NULL
        ELSE overage_charges * 1.0 / monthly_charges
    END AS overage_to_monthly_charge_ratio,
    num_complaints_12m - num_complaints_3m AS complaints_prior_9m,
    CASE
        WHEN num_complaints_12m = 0 THEN 0.0
        ELSE num_complaints_3m * 1.0 / num_complaints_12m
    END AS recent_complaint_share_12m,
    app_logins_30d + selfcare_transactions_30d AS digital_activity_30d,
    is_churn
FROM raw_telecom_churn;

DROP TABLE IF EXISTS conditional_competitor_feature;

CREATE TABLE conditional_competitor_feature AS
SELECT
    'prediction_time_not_verified' AS availability_status,
    received_competitor_offer_flag,
    is_churn
FROM raw_telecom_churn;
