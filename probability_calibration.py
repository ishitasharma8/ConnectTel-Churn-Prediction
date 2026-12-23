from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.feature_contract import FINAL_PREDICTORS, TARGET_COLUMN


RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
CLASSIFICATION_THRESHOLD = 0.50


def _load_partitions(
    prepared_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    dataframe = pd.read_csv(prepared_path)
    expected = FINAL_PREDICTORS + [TARGET_COLUMN]
    if dataframe.columns.tolist() != expected:
        raise ValueError("Prepared data does not match the Stage 3 feature contract.")
    return train_test_split(
        dataframe[FINAL_PREDICTORS],
        dataframe[TARGET_COLUMN],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=dataframe[TARGET_COLUMN],
    )


def _probability_metrics(
    label: str,
    y_true: pd.Series,
    probability: np.ndarray,
) -> dict[str, Any]:
    prediction = (probability >= CLASSIFICATION_THRESHOLD).astype(np.int64)
    return {
        "probability_version": label,
        "threshold": CLASSIFICATION_THRESHOLD,
        "brier_score": float(brier_score_loss(y_true, probability)),
        "log_loss": float(log_loss(y_true, probability, labels=[0, 1])),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
    }


def _save_calibration_plot(
    y_test: pd.Series,
    raw_probability: np.ndarray,
    calibrated_probability: np.ndarray,
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(7, 5.5))
    for label, probability in {
        "Raw tuned CatBoost": raw_probability,
        "Sigmoid calibrated": calibrated_probability,
    }.items():
        observed, predicted = calibration_curve(
            y_test, probability, n_bins=10, strategy="quantile"
        )
        axis.plot(predicted, observed, marker="o", label=label)
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    axis.set_xlabel("Mean predicted churn probability")
    axis.set_ylabel("Observed churn rate")
    axis.set_title("ConnectTel probability calibration")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _write_sql_results(
    database_path: Path,
    sql_path: Path,
    comparison: pd.DataFrame,
    output_path: Path,
) -> None:
    with sqlite3.connect(database_path) as connection:
        connection.executescript(sql_path.read_text(encoding="utf-8"))
        comparison.to_sql(
            "probability_calibration_results",
            connection,
            if_exists="append",
            index=False,
        )
        pd.read_sql_query(
            "SELECT * FROM probability_calibration_results ORDER BY brier_score",
            connection,
        ).to_csv(output_path, index=False)


def run_probability_calibration(
    prepared_path: Path,
    tuned_model_path: Path,
    database_path: Path,
    sql_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if not tuned_model_path.exists():
        raise FileNotFoundError("Run Stage 5 before probability calibration.")
    x_train, x_test, y_train, y_test = _load_partitions(prepared_path)
    tuned_model = joblib.load(tuned_model_path)

    calibration_cv = StratifiedKFold(
        n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    calibrated_model = CalibratedClassifierCV(
        estimator=tuned_model,
        method="sigmoid",
        cv=calibration_cv,
        n_jobs=-1,
        ensemble=True,
    )
    calibrated_model.fit(x_train, y_train)

    raw_probability = tuned_model.predict_proba(x_test)[:, 1]
    calibrated_probability = calibrated_model.predict_proba(x_test)[:, 1]
    comparison = pd.DataFrame(
        [
            _probability_metrics("raw", y_test, raw_probability),
            _probability_metrics("sigmoid_calibrated", y_test, calibrated_probability),
        ]
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_dir / "calibration_comparison.csv", index=False)
    pd.DataFrame(
        {
            "actual_is_churn": y_test.to_numpy(),
            "raw_probability": raw_probability,
            "calibrated_probability": calibrated_probability,
        }
    ).to_csv(output_dir / "calibrated_test_probabilities.csv", index=False)
    _save_calibration_plot(
        y_test,
        raw_probability,
        calibrated_probability,
        output_dir / "calibration_curve.png",
    )
    joblib.dump(calibrated_model, output_dir / "calibrated_catboost.joblib")
    _write_sql_results(
        database_path,
        sql_path,
        comparison,
        output_dir / "sql_calibration_results.csv",
    )

    raw_brier = float(comparison.loc[comparison["probability_version"] == "raw", "brier_score"].iloc[0])
    calibrated_brier = float(
        comparison.loc[
            comparison["probability_version"] == "sigmoid_calibrated", "brier_score"
        ].iloc[0]
    )
    summary = {
        "stage": "Stage 7 - Probability calibration",
        "method": "sigmoid",
        "calibration_cv_folds": CV_FOLDS,
        "training_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "raw_brier_score": raw_brier,
        "calibrated_brier_score": calibrated_brier,
        "brier_score_improved": calibrated_brier < raw_brier,
        "threshold": CLASSIFICATION_THRESHOLD,
        "threshold_optimized": False,
        "test_set_status": "Existing Stage 4 comparison test set.",
        "deferred": [
            "Business-cost threshold selection",
            "Model explainability",
            "Retention strategy",
            "Deployment and monitoring",
        ],
    }
    (output_dir / "calibration_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
