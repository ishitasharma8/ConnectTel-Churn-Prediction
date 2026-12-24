-- SQL provides reproducible source audits. Split, learned transformations and
-- random oversampling remain in Python so fit/transform order is explicit.

-- name: preprocessing_source_profile
SELECT
    COUNT(*) AS row_count,
    COUNT(*) - COUNT(is_churn) AS target_null_count,
    SUM(CASE WHEN is_churn NOT IN (0, 1) THEN 1 ELSE 0 END) AS invalid_target_count
FROM prepared_churn_features;

-- name: preprocessing_source_target_distribution
SELECT
    is_churn,
    COUNT(*) AS customer_count,
    COUNT(*) * 1.0 / (SELECT COUNT(*) FROM prepared_churn_features) AS share
FROM prepared_churn_features
GROUP BY is_churn
ORDER BY is_churn;

-- name: preprocessing_engineered_feature_nulls
SELECT
    SUM(CASE WHEN avg_charge_per_tenure_month IS NULL THEN 1 ELSE 0 END)
        AS avg_charge_per_tenure_month_nulls,
    SUM(CASE WHEN overage_to_monthly_charge_ratio IS NULL THEN 1 ELSE 0 END)
        AS overage_to_monthly_charge_ratio_nulls,
    SUM(CASE WHEN complaints_prior_9m IS NULL THEN 1 ELSE 0 END)
        AS complaints_prior_9m_nulls,
    SUM(CASE WHEN recent_complaint_share_12m IS NULL THEN 1 ELSE 0 END)
        AS recent_complaint_share_12m_nulls,
    SUM(CASE WHEN digital_activity_30d IS NULL THEN 1 ELSE 0 END)
        AS digital_activity_30d_nulls
FROM prepared_churn_features;
