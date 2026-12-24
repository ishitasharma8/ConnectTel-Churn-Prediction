DROP TABLE IF EXISTS model_evaluation_results;

CREATE TABLE model_evaluation_results (
    pr_auc_rank INTEGER NOT NULL,
    model TEXT NOT NULL,
    threshold REAL NOT NULL,
    accuracy REAL NOT NULL,
    precision REAL NOT NULL,
    recall REAL NOT NULL,
    f1 REAL NOT NULL,
    pr_auc REAL NOT NULL,
    roc_auc REAL NOT NULL,
    true_negative INTEGER NOT NULL,
    false_positive INTEGER NOT NULL,
    false_negative INTEGER NOT NULL,
    true_positive INTEGER NOT NULL,
    training_seconds REAL NOT NULL
);

-- name: model_ranking_by_pr_auc
SELECT
    pr_auc_rank,
    model,
    pr_auc,
    recall,
    precision,
    f1,
    roc_auc
FROM model_evaluation_results
ORDER BY pr_auc_rank;

-- name: model_confusion_matrix_results
SELECT
    model,
    true_negative,
    false_positive,
    false_negative,
    true_positive
FROM model_evaluation_results
ORDER BY pr_auc_rank;
