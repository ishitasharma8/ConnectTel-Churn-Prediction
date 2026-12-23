DROP TABLE IF EXISTS customer_churn_scores;

CREATE TABLE customer_churn_scores (
    customer_id INTEGER PRIMARY KEY,
    churn_probability REAL NOT NULL,
    segment_value TEXT NOT NULL,
    arpu REAL NOT NULL,
    monthly_charges REAL NOT NULL,
    plan_type TEXT NOT NULL,
    contract_type TEXT NOT NULL,
    probability_rank INTEGER NOT NULL,
    probability_percentile REAL NOT NULL
);
