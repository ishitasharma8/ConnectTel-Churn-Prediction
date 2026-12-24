DROP TABLE IF EXISTS customer_churn_explanations;

CREATE TABLE customer_churn_explanations (
    customer_id INTEGER PRIMARY KEY,
    calibrated_churn_probability REAL NOT NULL,
    driver_1 TEXT NOT NULL,
    driver_1_effect TEXT NOT NULL,
    driver_1_shap REAL NOT NULL,
    driver_2 TEXT NOT NULL,
    driver_2_effect TEXT NOT NULL,
    driver_2_shap REAL NOT NULL,
    driver_3 TEXT NOT NULL,
    driver_3_effect TEXT NOT NULL,
    driver_3_shap REAL NOT NULL
);
