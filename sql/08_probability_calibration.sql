DROP TABLE IF EXISTS probability_calibration_results;

CREATE TABLE probability_calibration_results (
    probability_version TEXT NOT NULL,
    threshold REAL NOT NULL,
    brier_score REAL NOT NULL,
    log_loss REAL NOT NULL,
    pr_auc REAL NOT NULL,
    roc_auc REAL NOT NULL,
    precision REAL NOT NULL,
    recall REAL NOT NULL,
    f1 REAL NOT NULL
);
