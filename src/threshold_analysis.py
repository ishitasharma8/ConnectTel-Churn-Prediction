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
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from src.feature_contract import FINAL_PREDICTORS, TARGET_COLUMN


RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
DEFAULT_THRESHOLD = 0.50


def _load_partitions(
    prepared_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    dataframe = pd.read_csv(prepared_path)
    expected = FINAL_PREDICTORS + [TARGET_COLUMN]
    if dataframe.columns.tolist() != expected:
        raise ValueError("Prepared data does not match the feature contract.")
    return train_test_split(
        dataframe[FINAL_PREDICTORS],
        dataframe[TARGET_COLUMN],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=dataframe[TARGET_COLUMN],
    )


def _derive_training_threshold(
    tuned_model: Any,
    x_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[float, pd.DataFrame]:
    outer_cv = StratifiedKFold(
        n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    inner_cv = StratifiedKFold(
        n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    calibrated_candidate = CalibratedClassifierCV(
        estimator=clone(tuned_model),
        method="sigmoid",
        cv=inner_cv,
        n_jobs=1,
        ensemble=True,
    )
    oof_probability = cross_val_predict(
        calibrated_candidate,
        x_train,
        y_train,
        cv=outer_cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    precision, recall, thresholds = precision_recall_curve(y_train, oof_probability)
    precision = precision[:-1]
    recall = recall[:-1]
    denominator = precision + recall
    f1 = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    analysis = pd.DataFrame(
        {
            "threshold": thresholds,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    )
    best_index = int(analysis["f1"].idxmax())
    return float(analysis.loc[best_index, "threshold"]), analysis


def _threshold_metrics(
    label: str,
    threshold: float,
    y_true: pd.Series,
    probability: np.ndarray,
) -> dict[str, Any]:
    prediction = (probability >= threshold).astype(np.int64)
    true_negative, false_positive, false_negative, true_positive = confusion_matrix(
        y_true, prediction, labels=[0, 1]
    ).ravel()
    return {
        "threshold_label": label,
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "customers_flagged": int(prediction.sum()),
        "flagged_share": float(prediction.mean()),
        "true_negative": int(true_negative),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
        "true_positive": int(true_positive),
    }


def _save_threshold_plot(analysis: pd.DataFrame, selected: float, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 5.5))
    axis.plot(analysis["threshold"], analysis["precision"], label="Precision")
    axis.plot(analysis["threshold"], analysis["recall"], label="Recall")
    axis.plot(analysis["threshold"], analysis["f1"], label="F1")
    axis.axvline(selected, linestyle="--", color="black", label=f"Candidate={selected:.4f}")
    axis.set_xlabel("Probability threshold")
    axis.set_ylabel("Training out-of-fold metric")
    axis.set_title("Threshold analysis from training data only")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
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
            "threshold_comparison_results", connection, if_exists="append", index=False
        )
        pd.read_sql_query(
            "SELECT * FROM threshold_comparison_results ORDER BY threshold",
            connection,
        ).to_csv(output_path, index=False)


def run_threshold_analysis(
    prepared_path: Path,
    tuned_model_path: Path,
    calibrated_model_path: Path,
    database_path: Path,
    sql_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if not tuned_model_path.exists():
        raise FileNotFoundError("Run Stage 5 before threshold analysis.")
    if not calibrated_model_path.exists():
        raise FileNotFoundError("Run Stage 7 before threshold analysis.")

    x_train, x_test, y_train, y_test = _load_partitions(prepared_path)
    tuned_model = joblib.load(tuned_model_path)
    calibrated_model = joblib.load(calibrated_model_path)

    candidate_threshold, analysis = _derive_training_threshold(
        tuned_model, x_train, y_train
    )
    test_probability = calibrated_model.predict_proba(x_test)[:, 1]
    comparison = pd.DataFrame(
        [
            _threshold_metrics(
                "default_0_50", DEFAULT_THRESHOLD, y_test, test_probability
            ),
            _threshold_metrics(
                "training_oof_f1_candidate",
                candidate_threshold,
                y_test,
                test_probability,
            ),
        ]
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    analysis.to_csv(output_dir / "training_oof_threshold_analysis.csv", index=False)
    comparison.to_csv(output_dir / "test_threshold_comparison.csv", index=False)
    _save_threshold_plot(
        analysis, candidate_threshold, output_dir / "threshold_metrics_curve.png"
    )
    _write_sql_results(
        database_path,
        sql_path,
        comparison,
        output_dir / "sql_threshold_comparison.csv",
    )

    summary = {
        "stage": "Stage 8 - Leakage-safe threshold analysis",
        "candidate_threshold": candidate_threshold,
        "selection_source": "Five-fold out-of-fold calibrated training probabilities",
        "selection_criterion": "Maximum F1",
        "test_data_used_for_selection": False,
        "candidate_status": (
            "Statistical candidate only; not an approved business threshold."
        ),
        "business_inputs_still_required": [
            "Monthly retention-contact capacity",
            "Cost per retention contact or offer",
            "Estimated cost of a missed churner",
            "Expected retention success rate",
        ],
        "test_comparison": comparison.to_dict(orient="records"),
        "deferred": [
            "Business threshold approval",
            "Model explainability",
            "Retention strategy",
            "Deployment and monitoring",
        ],
    }
    (output_dir / "threshold_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary