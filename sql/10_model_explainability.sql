DROP TABLE IF EXISTS model_feature_importance;

CREATE TABLE model_feature_importance (
    method TEXT NOT NULL,
    rank INTEGER NOT NULL,
    feature TEXT NOT NULL,
    importance REAL NOT NULL,
    importance_std REAL NOT NULL
);
