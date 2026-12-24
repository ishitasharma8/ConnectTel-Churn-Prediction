DROP TABLE IF EXISTS tuned_model_evaluation;

CREATE TABLE tuned_model_evaluation (
    model TEXT NOT NULL,
    threshold REAL NOT NULL,
    test_rows INTEGER NOT NULL,
    accuracy REAL NOT NULL,
    precision REAL NOT NULL,
    recall REAL NOT NULL,
    f1 REAL NOT NULL,
    pr_auc REAL NOT NULL,
    roc_auc REAL NOT NULL,
    true_negative INTEGER NOT NULL,
    false_positive INTEGER NOT NULL,
    false_negative INTEGER NOT NULL,
    true_positive INTEGER NOT NULL
);
