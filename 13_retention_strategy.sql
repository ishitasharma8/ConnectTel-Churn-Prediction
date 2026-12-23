DROP TABLE IF EXISTS retention_action_catalog;
DROP TABLE IF EXISTS retention_review_queue;

CREATE TABLE retention_action_catalog (
    feature TEXT PRIMARY KEY,
    review_domain TEXT NOT NULL,
    review_queue TEXT NOT NULL,
    proposed_review TEXT NOT NULL,
    business_justification TEXT NOT NULL,
    governance_status TEXT NOT NULL
);

CREATE TABLE retention_review_queue (
    customer_id INTEGER PRIMARY KEY,
    calibrated_churn_probability REAL NOT NULL,
    primary_review_driver TEXT NOT NULL,
    driver_effect TEXT NOT NULL,
    driver_shap REAL,
    review_domain TEXT NOT NULL,
    review_queue TEXT NOT NULL,
    proposed_review TEXT NOT NULL,
    decision_status TEXT NOT NULL
);
