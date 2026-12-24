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
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.feature_contract import FINAL_PREDICTORS, TARGET_COLUMN


RANDOM_STATE = 42
TEST_SIZE = 0.20
CLASSIFICATION_THRESHOLD = 0.50


def _load_test_partition(prepared_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    dataframe = pd.read_csv(prepared_path)
    expected = FINAL_PREDICTORS + [TARGET_COLUMN]
    if dataframe.columns.tolist() != expected:
        raise ValueError("Prepared data does not match the Stage 3 feature contract.")

    _, x_test, _, y_test = train_test_split(
        dataframe[FINAL_PREDICTORS],
        dataframe[TARGET_COLUMN],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=dataframe[TARGET_COLUMN],
    )
    return x_test, y_test


def _save_confusion_matrix(matrix: np.ndarray, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(5.2, 4.5))
    image = axis.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                f"{matrix[row, column]:,}",
                ha="center",
                va="center",
            )
    axis.set_xticks([0, 1], labels=["Not churn", "Churn"])
    axis.set_yticks([0, 1], labels=["Not churn", "Churn"])
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title("Tuned CatBoost confusion matrix")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _write_sql_results(
    database_path: Path,
    sql_path: Path,
    metrics: dict[str, Any],
    output_path: Path,
) -> None:
    with sqlite3.connect(database_path) as connection:
        connection.executescript(sql_path.read_text(encoding="utf-8"))
        columns = ", ".join(metrics)
        placeholders = ", ".join("?" for _ in metrics)
        connection.execute(
            f"INSERT INTO tuned_model_evaluation ({columns}) VALUES ({placeholders})",
            tuple(metrics.values()),
        )
        pd.read_sql_query(
            "SELECT * FROM tuned_model_evaluation", connection
        ).to_csv(output_path, index=False)


def run_final_evaluation(
    prepared_path: Path,
    tuned_model_path: Path,
    database_path: Path,
    sql_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if not tuned_model_path.exists():
        raise FileNotFoundError(
            "Tuned CatBoost artifact is missing. Run `python tune_model.py` first."
        )
    x_test, y_test = _load_test_partition(prepared_path)
    model = joblib.load(tuned_model_path)

    probability = model.predict_proba(x_test)[:, 1]
    prediction = (probability >= CLASSIFICATION_THRESHOLD).astype(np.int64)
    matrix = confusion_matrix(y_test, prediction, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()

    metrics = {
        "model": "tuned_catboost",
        "threshold": CLASSIFICATION_THRESHOLD,
        "test_rows": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, prediction)),
        "precision": float(precision_score(y_test, prediction, zero_division=0)),
        "recall": float(recall_score(y_test, prediction, zero_division=0)),
        "f1": float(f1_score(y_test, prediction, zero_division=0)),
        "pr_auc": float(average_precision_score(y_test, probability)),
        "roc_auc": float(roc_auc_score(y_test, probability)),
        "true_negative": int(true_negative),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
        "true_positive": int(true_positive),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(output_dir / "tuned_catboost_metrics.csv", index=False)
    pd.DataFrame(
        {
            "actual_is_churn": y_test.to_numpy(),
            "churn_probability": probability,
            "predicted_is_churn": prediction,
        }
    ).to_csv(output_dir / "tuned_catboost_test_predictions.csv", index=False)
    (output_dir / "classification_report.json").write_text(
        json.dumps(
            classification_report(
                y_test,
                prediction,
                target_names=["not_churn", "churn"],
                output_dict=True,
                zero_division=0,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    _save_confusion_matrix(matrix, output_dir / "tuned_catboost_confusion_matrix.png")
    _write_sql_results(
        database_path, sql_path, metrics, output_dir / "sql_evaluation_result.csv"
    )

    summary = {
        "stage": "Stage 6 - Tuned CatBoost evaluation",
        "metrics": metrics,
        "test_set_status": (
            "Existing Stage 4 comparison test set; not a newly untouched holdout."
        ),
        "threshold_status": "Fixed at 0.50; not optimized on test data.",
        "deferred": [
            "Probability calibration",
            "Business-cost threshold selection",
            "Model explainability",
            "Retention strategy",
            "Deployment and monitoring",
        ],
    }
    (output_dir / "stage6_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary