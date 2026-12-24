DROP TABLE IF EXISTS model_tuning_results;

CREATE TABLE model_tuning_results (
    cv_pr_auc_rank INTEGER NOT NULL,
    model TEXT NOT NULL,
    mean_cv_pr_auc REAL NOT NULL,
    std_cv_pr_auc REAL NOT NULL,
    mean_cv_recall REAL NOT NULL,
    mean_cv_precision REAL NOT NULL,
    mean_cv_f1 REAL NOT NULL,
    mean_cv_roc_auc REAL NOT NULL,
    search_seconds REAL NOT NULL,
    best_parameters_json TEXT NOT NULL
);

-- name: tuned_model_cv_ranking
SELECT
    cv_pr_auc_rank,
    model,
    mean_cv_pr_auc,
    std_cv_pr_auc,
    mean_cv_recall,
    mean_cv_precision,
    mean_cv_f1,
    mean_cv_roc_auc
FROM model_tuning_results
ORDER BY cv_pr_auc_rank;

-- name: tuned_model_parameters
SELECT
    model,
    best_parameters_json
FROM model_tuning_results
ORDER BY cv_pr_auc_rank;
