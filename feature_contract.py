"""Stage 3 feature contract.

Only source columns present in the validated ConnectTel files are listed here.
Categorical encoding is deliberately deferred until after a future data split so
that learned preprocessing is fitted on training data only.
"""

TARGET_COLUMN = "is_churn"

SAFE_SOURCE_FEATURES = [
    "gender",
    "age",
    "region_circle",
    "connection_type",
    "plan_type",
    "contract_type",
    "base_plan_category",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "avg_data_gb_month",
    "avg_voice_mins_month",
    "sms_count_month",
    "overage_charges",
    "is_family_plan",
    "is_multi_service",
    "network_issues_3m",
    "dropped_call_rate",
    "avg_data_speed_mbps",
    "num_complaints_3m",
    "num_complaints_12m",
    "call_center_interactions_3m",
    "last_complaint_resolution_days",
    "app_logins_30d",
    "selfcare_transactions_30d",
    "auto_pay_enrolled",
    "late_payment_flag_3m",
    "avg_payment_delay_days",
    "arpu",
    "segment_value",
    "nps_score",
    "service_rating_last_6m",
]

CONDITIONAL_FEATURES = ["received_competitor_offer_flag"]

EXCLUDED_COLUMNS = {
    "customer_id": "unique_identifier",
    "is_churn": "supervised_target_not_predictor",
    "retention_offer_accepted_flag": "post_treatment_leakage_risk",
    "received_competitor_offer_flag": "prediction_time_availability_unverified",
}

ENGINEERED_FEATURES = {
    "avg_charge_per_tenure_month": {
        "formula": "total_charges / tenure_months",
        "inputs": ["total_charges", "tenure_months"],
        "business_justification": (
            "Normalizes cumulative charges by relationship length so customers "
            "with different tenure can be compared on an average monthly basis."
        ),
        "zero_denominator_rule": "NULL when tenure_months = 0",
    },
    "overage_to_monthly_charge_ratio": {
        "formula": "overage_charges / monthly_charges",
        "inputs": ["overage_charges", "monthly_charges"],
        "business_justification": (
            "Expresses overage charges relative to the supplied monthly bill "
            "amount without imposing an arbitrary high-overage threshold."
        ),
        "zero_denominator_rule": "NULL when monthly_charges = 0",
    },
    "complaints_prior_9m": {
        "formula": "num_complaints_12m - num_complaints_3m",
        "inputs": ["num_complaints_12m", "num_complaints_3m"],
        "business_justification": (
            "Separates complaints in the earlier nine months from complaints in "
            "the recent three-month window already supplied by ConnectTel."
        ),
        "precondition": "num_complaints_3m <= num_complaints_12m",
    },
    "recent_complaint_share_12m": {
        "formula": "num_complaints_3m / num_complaints_12m",
        "inputs": ["num_complaints_3m", "num_complaints_12m"],
        "business_justification": (
            "Measures what share of the supplied 12-month complaint history "
            "occurred in the most recent three months, without defining a cutoff."
        ),
        "zero_denominator_rule": "0 when num_complaints_12m = 0",
    },
    "digital_activity_30d": {
        "formula": "app_logins_30d + selfcare_transactions_30d",
        "inputs": ["app_logins_30d", "selfcare_transactions_30d"],
        "business_justification": (
            "Combines the two supplied 30-day digital engagement counts into one "
            "overall recent digital-activity measure."
        ),
    },
}

FINAL_PREDICTORS = SAFE_SOURCE_FEATURES + list(ENGINEERED_FEATURES)

CATEGORICAL_PREDICTORS = [
    "gender",
    "region_circle",
    "connection_type",
    "plan_type",
    "contract_type",
    "base_plan_category",
    "segment_value",
]

BINARY_PREDICTORS = [
    "is_family_plan",
    "is_multi_service",
    "auto_pay_enrolled",
    "late_payment_flag_3m",
]

NUMERIC_PREDICTORS = [
    column
    for column in FINAL_PREDICTORS
    if column not in CATEGORICAL_PREDICTORS + BINARY_PREDICTORS
]