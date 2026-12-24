-- name: target_distribution
SELECT
    is_churn,
    COUNT(*) AS customer_count,
    ROUND(COUNT(*) * 1.0 / (SELECT COUNT(*) FROM raw_telecom_churn), 6) AS customer_share
FROM raw_telecom_churn
GROUP BY is_churn
ORDER BY is_churn;

-- name: plan_type_churn
SELECT plan_type, COUNT(*) AS customer_count, SUM(is_churn) AS churned_customers,
       ROUND(AVG(is_churn), 6) AS churn_rate
FROM raw_telecom_churn
GROUP BY plan_type
ORDER BY plan_type;

-- name: contract_type_churn
SELECT contract_type, COUNT(*) AS customer_count, SUM(is_churn) AS churned_customers,
       ROUND(AVG(is_churn), 6) AS churn_rate
FROM raw_telecom_churn
GROUP BY contract_type
ORDER BY contract_type;

-- name: connection_type_churn
SELECT connection_type, COUNT(*) AS customer_count, SUM(is_churn) AS churned_customers,
       ROUND(AVG(is_churn), 6) AS churn_rate
FROM raw_telecom_churn
GROUP BY connection_type
ORDER BY connection_type;

-- name: region_churn
SELECT region_circle, COUNT(*) AS customer_count, SUM(is_churn) AS churned_customers,
       ROUND(AVG(is_churn), 6) AS churn_rate
FROM raw_telecom_churn
GROUP BY region_circle
ORDER BY region_circle;

-- name: gender_churn
SELECT gender, COUNT(*) AS customer_count, SUM(is_churn) AS churned_customers,
       ROUND(AVG(is_churn), 6) AS churn_rate
FROM raw_telecom_churn
GROUP BY gender
ORDER BY gender;

-- name: base_plan_category_churn
SELECT base_plan_category, COUNT(*) AS customer_count, SUM(is_churn) AS churned_customers,
       ROUND(AVG(is_churn), 6) AS churn_rate
FROM raw_telecom_churn
GROUP BY base_plan_category
ORDER BY base_plan_category;

-- name: family_plan_churn
SELECT is_family_plan, COUNT(*) AS customer_count, SUM(is_churn) AS churned_customers,
       ROUND(AVG(is_churn), 6) AS churn_rate
FROM raw_telecom_churn
GROUP BY is_family_plan
ORDER BY is_family_plan;

-- name: multi_service_churn
SELECT is_multi_service, COUNT(*) AS customer_count, SUM(is_churn) AS churned_customers,
       ROUND(AVG(is_churn), 6) AS churn_rate
FROM raw_telecom_churn
GROUP BY is_multi_service
ORDER BY is_multi_service;

-- name: auto_pay_churn
SELECT auto_pay_enrolled, COUNT(*) AS customer_count, SUM(is_churn) AS churned_customers,
       ROUND(AVG(is_churn), 6) AS churn_rate
FROM raw_telecom_churn
GROUP BY auto_pay_enrolled
ORDER BY auto_pay_enrolled;

-- name: late_payment_churn
SELECT late_payment_flag_3m, COUNT(*) AS customer_count, SUM(is_churn) AS churned_customers,
       ROUND(AVG(is_churn), 6) AS churn_rate
FROM raw_telecom_churn
GROUP BY late_payment_flag_3m
ORDER BY late_payment_flag_3m;

-- name: value_segment_churn
SELECT segment_value, COUNT(*) AS customer_count, SUM(is_churn) AS churned_customers,
       ROUND(AVG(is_churn), 6) AS churn_rate
FROM raw_telecom_churn
GROUP BY segment_value
ORDER BY segment_value;

-- name: numeric_means_by_churn
SELECT
    is_churn,
    COUNT(*) AS customer_count,
    AVG(age) AS avg_age,
    AVG(tenure_months) AS avg_tenure_months,
    AVG(monthly_charges) AS avg_monthly_charges,
    AVG(total_charges) AS avg_total_charges,
    AVG(avg_data_gb_month) AS avg_data_gb_month,
    AVG(avg_voice_mins_month) AS avg_voice_mins_month,
    AVG(sms_count_month) AS avg_sms_count_month,
    AVG(overage_charges) AS avg_overage_charges,
    AVG(network_issues_3m) AS avg_network_issues_3m,
    AVG(dropped_call_rate) AS avg_dropped_call_rate,
    AVG(avg_data_speed_mbps) AS avg_data_speed_mbps,
    AVG(num_complaints_3m) AS avg_num_complaints_3m,
    AVG(num_complaints_12m) AS avg_num_complaints_12m,
    AVG(call_center_interactions_3m) AS avg_call_center_interactions_3m,
    AVG(last_complaint_resolution_days) AS avg_last_complaint_resolution_days,
    AVG(app_logins_30d) AS avg_app_logins_30d,
    AVG(selfcare_transactions_30d) AS avg_selfcare_transactions_30d,
    AVG(avg_payment_delay_days) AS avg_payment_delay_days,
    AVG(arpu) AS avg_arpu,
    AVG(nps_score) AS avg_nps_score,
    AVG(service_rating_last_6m) AS avg_service_rating_last_6m
FROM raw_telecom_churn
GROUP BY is_churn
ORDER BY is_churn;

-- name: competitor_offer_churn_conditional
SELECT received_competitor_offer_flag, COUNT(*) AS customer_count,
       SUM(is_churn) AS churned_customers, ROUND(AVG(is_churn), 6) AS churn_rate
FROM raw_telecom_churn
GROUP BY received_competitor_offer_flag
ORDER BY received_competitor_offer_flag;
