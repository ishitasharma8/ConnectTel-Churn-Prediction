from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


RANDOM_STATE = 42
DEFAULT_CLASSIFICATION_THRESHOLD = 0.50


def _load_preprocessed_data(preprocessing_dir: Path) -> tuple[Any, Any, np.ndarray, np.ndarray]:
    required = [
        "x_train_resampled.npz",
        "x_test.npz",
        "y_train_resampled.csv",
        "y_test.csv",
        "preprocessing_manifest.json",
    ]
    missing = [name for name in required if not (preprocessing_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Stage 3B outputs are missing: {missing}")

    manifest = json.loads(
        (preprocessing_dir / "preprocessing_manifest.json").read_text(encoding="utf-8")
    )
    if manifest.get("split", {}).get("train_test_overlap") != 0:
        raise RuntimeError("Stage 4 blocked because train/test overlap is not zero.")
    if manifest.get("resampling", {}).get("test_set_resampled") is not False:
        raise RuntimeError("Stage 4 blocked because test resampling status is unsafe.")

    x_train = sparse.load_npz(preprocessing_dir / "x_train_resampled.npz").tocsr()
    x_test = sparse.load_npz(preprocessing_dir / "x_test.npz").tocsr()
    y_train = pd.read_csv(preprocessing_dir / "y_train_resampled.csv")[
        "is_churn"
    ].to_numpy(dtype=np.int64)
    y_test = pd.read_csv(preprocessing_dir / "y_test.csv")["is_churn"].to_numpy(
        dtype=np.int64
    )

    if x_train.shape[0] != len(y_train) or x_test.shape[0] != len(y_test):
        raise RuntimeError("Predictor and target row counts do not match.")
    if x_train.shape[1] != x_test.shape[1]:
        raise RuntimeError("Train and test feature counts do not match.")
    return x_train, x_test, y_train, y_test


def _model_candidates() -> dict[str, Any]:
    # These are fixed, untuned Stage 4 candidates. Hyperparameter search is deferred.
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "catboost": CatBoostClassifier(
            random_seed=RANDOM_STATE,
            verbose=False,
            allow_writing_files=False,
        ),
    }


def _evaluate(
    model_name: str,
    y_true: np.ndarray,
    probability: np.ndarray,
    training_seconds: float,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    prediction = (probability >= DEFAULT_CLASSIFICATION_THRESHOLD).astype(np.int64)
    matrix = confusion_matrix(y_true, prediction, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    metrics = {
        "model": model_name,
        "threshold": DEFAULT_CLASSIFICATION_THRESHOLD,
        "accuracy": float(accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "training_seconds": float(training_seconds),
    }
    report = classification_report(
        y_true,
        prediction,
        labels=[0, 1],
        target_names=["not_churn", "churn"],
        output_dict=True,
        zero_division=0,
    )
    return metrics, report, prediction


def _save_curve_figures(
    y_test: np.ndarray,
    probabilities: dict[str, np.ndarray],
    output_dir: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(7.5, 5.5))
    for name, probability in probabilities.items():
        fpr, tpr, _ = roc_curve(y_test, probability)
        auc = roc_auc_score(y_test, probability)
        axis.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    axis.set(title="ROC curves on untouched test set", xlabel="False positive rate", ylabel="True positive rate")
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curves.png", dpi=160)
    plt.close(fig)

    baseline = float(np.mean(y_test))
    fig, axis = plt.subplots(figsize=(7.5, 5.5))
    for name, probability in probabilities.items():
        precision, recall, _ = precision_recall_curve(y_test, probability)
        auc = average_precision_score(y_test, probability)
        axis.plot(recall, precision, label=f"{name} (AP={auc:.3f})")
    axis.axhline(baseline, linestyle="--", color="gray", label=f"Prevalence={baseline:.3f}")
    axis.set(title="Precision-recall curves on untouched test set", xlabel="Recall", ylabel="Precision")
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "precision_recall_curves.png", dpi=160)
    plt.close(fig)


def _save_confusion_matrix(
    model_name: str,
    y_test: np.ndarray,
    prediction: np.ndarray,
    output_dir: Path,
) -> None:
    matrix = confusion_matrix(y_test, prediction, labels=[0, 1])
    fig, axis = plt.subplots(figsize=(5.2, 4.5))
    image = axis.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, f"{matrix[row, column]:,}", ha="center", va="center")
    axis.set_xticks([0, 1], labels=["Not churn", "Churn"])
    axis.set_yticks([0, 1], labels=["Not churn", "Churn"])
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title(f"Confusion matrix: {model_name}")
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(output_dir / f"confusion_matrix_{model_name}.png", dpi=160)
    plt.close(fig)


def _write_sql_results(
    database_path: Path,
    schema_path: Path,
    comparison: pd.DataFrame,
    output_dir: Path,
) -> None:
    sql_text = schema_path.read_text(encoding="utf-8")
    schema_lines: list[str] = []
    report_queries: dict[str, str] = {}
    current_name: str | None = None
    current_lines: list[str] = []
    for line in sql_text.splitlines():
        if line.startswith("-- name:"):
            if current_name:
                report_queries[current_name] = "\n".join(current_lines).strip().rstrip(";")
            current_name = line.split(":", 1)[1].strip()
            current_lines = []
        elif current_name:
            current_lines.append(line)
        else:
            schema_lines.append(line)
    if current_name:
        report_queries[current_name] = "\n".join(current_lines).strip().rstrip(";")

    output_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as connection:
        connection.executescript("\n".join(schema_lines))
        comparison.to_sql(
            "model_evaluation_results", connection, if_exists="append", index=False
        )
        for name, query in report_queries.items():
            pd.read_sql_query(query, connection).to_csv(
                output_dir / f"{name}.csv", index=False
            )


def run_model_training(
    preprocessing_dir: Path,
    database_path: Path,
    sql_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    x_train, x_test, y_train, y_test = _load_preprocessed_data(preprocessing_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = output_dir / "artifacts"
    figures_dir = output_dir / "figures"
    sql_reports_dir = output_dir / "sql_reports"
    models_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    metric_rows: list[dict[str, Any]] = []
    classification_reports: dict[str, Any] = {}
    probabilities: dict[str, np.ndarray] = {}
    predictions = pd.DataFrame({"actual_is_churn": y_test})

    for model_name, model in _model_candidates().items():
        started = time.perf_counter()
        model.fit(x_train, y_train)
        training_seconds = time.perf_counter() - started
        probability = model.predict_proba(x_test)[:, 1]
        metrics, report, prediction = _evaluate(
            model_name, y_test, probability, training_seconds
        )
        metric_rows.append(metrics)
        classification_reports[model_name] = report
        probabilities[model_name] = probability
        predictions[f"{model_name}_probability"] = probability
        predictions[f"{model_name}_prediction"] = prediction
        joblib.dump(model, models_dir / f"{model_name}.joblib")
        _save_confusion_matrix(model_name, y_test, prediction, figures_dir)

    comparison = pd.DataFrame(metric_rows).sort_values(
        ["pr_auc", "recall", "f1"], ascending=False
    )
    comparison.insert(0, "pr_auc_rank", range(1, len(comparison) + 1))
    comparison.to_csv(output_dir / "model_comparison.csv", index=False)
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    (output_dir / "classification_reports.json").write_text(
        json.dumps(classification_reports, indent=2), encoding="utf-8"
    )
    _save_curve_figures(y_test, probabilities, figures_dir)
    _write_sql_results(database_path, sql_path, comparison, sql_reports_dir)

    best_row = comparison.iloc[0]
    manifest = {
        "stage": "Stage 4 - Untuned model training and test comparison",
        "training_rows": int(x_train.shape[0]),
        "test_rows": int(x_test.shape[0]),
        "transformed_features": int(x_train.shape[1]),
        "models_compared": comparison["model"].tolist(),
        "ranking_rule": "PR-AUC first, then recall, then F1",
        "leading_untuned_candidate": str(best_row["model"]),
        "leading_candidate_pr_auc": float(best_row["pr_auc"]),
        "default_threshold": DEFAULT_CLASSIFICATION_THRESHOLD,
        "important_note": (
            "This is an untuned candidate comparison, not final production model selection."
        ),
        "leakage_controls": [
            "Only Stage 3B training matrices were used for fitting.",
            "The untouched Stage 3B test matrix was used only for final candidate comparison.",
            "No test rows were used for fitting, preprocessing, or resampling.",
            "No threshold was optimized against the test set.",
        ],
        "deferred": [
            "Cross-validated hyperparameter tuning",
            "Probability calibration",
            "Business-cost threshold optimization",
            "Explainability and retention strategy",
            "Deployment and monitoring",
        ],
    }
    (output_dir / "model_training_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest