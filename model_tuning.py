from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.feature_contract import (
    BINARY_PREDICTORS,
    CATEGORICAL_PREDICTORS,
    FINAL_PREDICTORS,
    NUMERIC_PREDICTORS,
    TARGET_COLUMN,
)


RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
PRIMARY_SCORING = "average_precision"


class RandomOversamplingClassifier(ClassifierMixin, BaseEstimator):
    """Fit a cloned classifier after duplicating minority rows in one CV fold."""

    def __init__(self, estimator: Any, random_state: int = 42):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, x: Any, y: Any) -> "RandomOversamplingClassifier":
        y_array = np.asarray(y, dtype=np.int64)
        classes, counts = np.unique(y_array, return_counts=True)
        if len(classes) != 2:
            raise ValueError("Oversampling requires the verified binary target.")
        majority_count = int(counts.max())
        rng = np.random.default_rng(self.random_state)
        selected_parts: list[np.ndarray] = []
        for class_value, class_count in zip(classes, counts):
            indices = np.flatnonzero(y_array == class_value)
            additional_count = majority_count - int(class_count)
            if additional_count:
                indices = np.concatenate(
                    [indices, rng.choice(indices, size=additional_count, replace=True)]
                )
            selected_parts.append(indices)
        selected = rng.permutation(np.concatenate(selected_parts))
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(x[selected], y_array[selected])
        self.classes_ = self.estimator_.classes_
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, x: Any) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict(x)

    def predict_proba(self, x: Any) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(x)


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                CATEGORICAL_PREDICTORS,
            ),
            ("numeric", StandardScaler(), NUMERIC_PREDICTORS),
            ("binary", "passthrough", BINARY_PREDICTORS),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


def _pipeline(model: Any) -> Pipeline:
    # Every CV training fold independently fits preprocessing and oversampling.
    return Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor()),
            (
                "model",
                RandomOversamplingClassifier(
                    estimator=model, random_state=RANDOM_STATE
                ),
            ),
        ]
    )


def _load_training_partition(prepared_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    if not prepared_path.exists():
        raise FileNotFoundError("Stage 3 prepared feature file is missing.")
    df = pd.read_csv(prepared_path)
    expected = FINAL_PREDICTORS + [TARGET_COLUMN]
    if df.columns.tolist() != expected:
        raise ValueError("Stage 5 source columns do not match the feature contract.")
    x_train, _, y_train, _ = train_test_split(
        df[FINAL_PREDICTORS],
        df[TARGET_COLUMN],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[TARGET_COLUMN],
    )
    return x_train, y_train


def _searches(cv: StratifiedKFold) -> dict[str, Any]:
    scoring = {
        "average_precision": "average_precision",
        "recall": "recall",
        "precision": "precision",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    logistic = GridSearchCV(
        estimator=_pipeline(
            LogisticRegression(max_iter=2000, solver="lbfgs", random_state=RANDOM_STATE)
        ),
        param_grid={"model__estimator__C": [0.01, 0.1, 1.0, 10.0, 100.0]},
        scoring=scoring,
        refit=PRIMARY_SCORING,
        cv=cv,
        n_jobs=-1,
        return_train_score=False,
    )
    forest = RandomizedSearchCV(
        estimator=_pipeline(
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)
        ),
        param_distributions={
            "model__estimator__n_estimators": [100, 200, 400],
            "model__estimator__max_depth": [None, 8, 16, 24],
            "model__estimator__min_samples_leaf": [1, 2, 5, 10],
            "model__estimator__max_features": ["sqrt", 0.5],
        },
        n_iter=6,
        scoring=scoring,
        refit=PRIMARY_SCORING,
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        return_train_score=False,
    )
    catboost = RandomizedSearchCV(
        estimator=_pipeline(
            CatBoostClassifier(
                random_seed=RANDOM_STATE,
                verbose=False,
                allow_writing_files=False,
                thread_count=1,
            )
        ),
        param_distributions={
            "model__estimator__iterations": [200, 400],
            "model__estimator__depth": [4, 6],
            "model__estimator__learning_rate": [0.03, 0.1],
            "model__estimator__l2_leaf_reg": [3.0, 7.0],
        },
        n_iter=6,
        scoring=scoring,
        refit=PRIMARY_SCORING,
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        return_train_score=False,
    )
    return {
        "logistic_regression": logistic,
        "random_forest": forest,
        "catboost": catboost,
    }


def _json_safe_params(params: dict[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in params.items():
        if value is None or isinstance(value, (str, int, float, bool)):
            safe[key] = value
        else:
            safe[key] = str(value)
    return safe


def _persist_sql_results(
    database_path: Path,
    sql_path: Path,
    comparison: pd.DataFrame,
    output_dir: Path,
) -> None:
    sql_text = sql_path.read_text(encoding="utf-8")
    schema_lines: list[str] = []
    queries: dict[str, str] = {}
    current_name: str | None = None
    current_lines: list[str] = []
    for line in sql_text.splitlines():
        if line.startswith("-- name:"):
            if current_name:
                queries[current_name] = "\n".join(current_lines).strip().rstrip(";")
            current_name = line.split(":", 1)[1].strip()
            current_lines = []
        elif current_name:
            current_lines.append(line)
        else:
            schema_lines.append(line)
    if current_name:
        queries[current_name] = "\n".join(current_lines).strip().rstrip(";")

    output_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as connection:
        connection.executescript("\n".join(schema_lines))
        comparison.to_sql(
            "model_tuning_results", connection, if_exists="append", index=False
        )
        for name, query in queries.items():
            pd.read_sql_query(query, connection).to_csv(
                output_dir / f"{name}.csv", index=False
            )


def run_model_tuning(
    prepared_path: Path,
    preprocessing_manifest_path: Path,
    database_path: Path,
    sql_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if not preprocessing_manifest_path.exists():
        raise FileNotFoundError("Stage 3B preprocessing manifest is missing.")
    preprocessing_manifest = json.loads(
        preprocessing_manifest_path.read_text(encoding="utf-8")
    )
    if preprocessing_manifest.get("split", {}).get("random_state") != RANDOM_STATE:
        raise RuntimeError("Stage 5 split configuration differs from Stage 3B.")

    x_train, y_train = _load_training_partition(prepared_path)
    expected_counts = preprocessing_manifest.get("split", {}).get("train_class_counts")
    actual_counts = {
        str(int(key)): int(value)
        for key, value in y_train.value_counts().sort_index().items()
    }
    if actual_counts != expected_counts:
        raise RuntimeError("Recreated training partition does not match Stage 3B.")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = output_dir / "artifacts"
    search_results_dir = output_dir / "search_results"
    artifacts_dir.mkdir(exist_ok=True)
    search_results_dir.mkdir(exist_ok=True)

    comparison_rows: list[dict[str, Any]] = []
    best_parameters: dict[str, Any] = {}
    for model_name, search in _searches(cv).items():
        started = time.perf_counter()
        search.fit(x_train, y_train)
        elapsed = time.perf_counter() - started
        results = pd.DataFrame(search.cv_results_)
        selected_columns = [
            "rank_test_average_precision",
            "mean_test_average_precision",
            "std_test_average_precision",
            "mean_test_recall",
            "std_test_recall",
            "mean_test_precision",
            "std_test_precision",
            "mean_test_f1",
            "std_test_f1",
            "mean_test_roc_auc",
            "std_test_roc_auc",
            "mean_fit_time",
            "params",
        ]
        results[selected_columns].sort_values("rank_test_average_precision").to_csv(
            search_results_dir / f"{model_name}_cv_results.csv", index=False
        )
        best_index = int(search.best_index_)
        params = _json_safe_params(search.best_params_)
        best_parameters[model_name] = params
        comparison_rows.append(
            {
                "model": model_name,
                "mean_cv_pr_auc": float(results.loc[best_index, "mean_test_average_precision"]),
                "std_cv_pr_auc": float(results.loc[best_index, "std_test_average_precision"]),
                "mean_cv_recall": float(results.loc[best_index, "mean_test_recall"]),
                "mean_cv_precision": float(results.loc[best_index, "mean_test_precision"]),
                "mean_cv_f1": float(results.loc[best_index, "mean_test_f1"]),
                "mean_cv_roc_auc": float(results.loc[best_index, "mean_test_roc_auc"]),
                "search_seconds": float(elapsed),
                "best_parameters_json": json.dumps(params, sort_keys=True),
            }
        )
        joblib.dump(search.best_estimator_, artifacts_dir / f"tuned_{model_name}.joblib")

    comparison = pd.DataFrame(comparison_rows).sort_values(
        ["mean_cv_pr_auc", "mean_cv_recall", "mean_cv_f1"], ascending=False
    )
    comparison.insert(0, "cv_pr_auc_rank", range(1, len(comparison) + 1))
    comparison.to_csv(output_dir / "tuned_model_comparison.csv", index=False)
    (output_dir / "best_parameters.json").write_text(
        json.dumps(best_parameters, indent=2), encoding="utf-8"
    )
    _persist_sql_results(
        database_path, sql_path, comparison, output_dir / "sql_reports"
    )

    leader = comparison.iloc[0]
    manifest = {
        "stage": "Stage 5 - Training-only cross-validated hyperparameter tuning",
        "training_rows": int(len(x_train)),
        "test_rows_used": 0,
        "cross_validation": {
            "method": "StratifiedKFold",
            "folds": CV_FOLDS,
            "shuffle": True,
            "random_state": RANDOM_STATE,
            "primary_metric": "PR-AUC (average precision)",
        },
        "fold_safe_pipeline": [
            "Fit one-hot encoder on each CV training fold.",
            "Fit numeric scaler on each CV training fold.",
            "Apply random oversampling only inside each CV training fold.",
            "Score on the corresponding untouched validation fold.",
        ],
        "leading_tuned_candidate": str(leader["model"]),
        "leading_mean_cv_pr_auc": float(leader["mean_cv_pr_auc"]),
        "leading_std_cv_pr_auc": float(leader["std_cv_pr_auc"]),
        "ranking_rule": "Mean CV PR-AUC first, then mean recall, then mean F1",
        "important_note": (
            "The Stage 4 test set was not reused. Final holdout evaluation and "
            "business-threshold selection remain deferred."
        ),
        "deferred": [
            "Final holdout evaluation",
            "Probability calibration",
            "Business-cost threshold selection",
            "Explainability and retention strategy",
            "Deployment and monitoring",
        ],
    }
    (output_dir / "tuning_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest