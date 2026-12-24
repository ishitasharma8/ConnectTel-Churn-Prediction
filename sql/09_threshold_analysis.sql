DROP TABLE IF EXISTS threshold_comparison_results;

CREATE TABLE threshold_comparison_results (
    threshold_label TEXT NOT NULL,
    threshold REAL NOT NULL,
    precision REAL NOT NULL,
    recall REAL NOT NULL,
    f1 REAL NOT NULL,
    customers_flagged INTEGER NOT NULL,
    flagged_share REAL NOT NULL,
    true_negative INTEGER NOT NULL,
    false_positive INTEGER NOT NULL,
    false_negative INTEGER NOT NULL,
    true_positive INTEGER NOT NULL
);
