from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from src.feature_contract import (
    CATEGORICAL_PREDICTORS,
    FINAL_PREDICTORS,
    TARGET_COLUMN,
)


RANDOM_STATE = 42
TEST_SIZE = 0.20
PERMUTATION_REPEATS = 5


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


def _permutation_importance(
    calibrated_model: Any,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    result = permutation_importance(
        calibrated_model,
        x_test,
        y_test,
        scoring="average_precision",
        n_repeats=PERMUTATION_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    frame = pd.DataFrame(
        {
            "feature": x_test.columns,
            "importance": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance", ascending=False)
    frame.insert(0, "rank", range(1, len(frame) + 1))
    frame.insert(0, "method", "calibrated_permutation_pr_auc")
    return frame


def _source_feature(transformed_name: str) -> str:
    group, _, remainder = transformed_name.partition("__")
    if group == "categorical":
        for feature in sorted(CATEGORICAL_PREDICTORS, key=len, reverse=True):
            if remainder == feature or remainder.startswith(f"{feature}_"):
                return feature
        raise ValueError(f"Cannot map categorical feature: {transformed_name}")
    return remainder


def _native_catboost_importance(tuned_model: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    preprocessor = tuned_model.named_steps["preprocessor"]
    wrapper = tuned_model.named_steps["model"]
    catboost = wrapper.estimator_
    transformed_names = preprocessor.get_feature_names_out().tolist()
    importance = catboost.get_feature_importance()
    if len(transformed_names) != len(importance):
        raise RuntimeError("CatBoost importance count does not match transformed features.")

    transformed = pd.DataFrame(
        {
            "transformed_feature": transformed_names,
            "source_feature": [_source_feature(name) for name in transformed_names],
            "importance": importance,
        }
    ).sort_values("importance", ascending=False)
    transformed.insert(0, "rank", range(1, len(transformed) + 1))

    aggregated = (
        transformed.groupby("source_feature", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
        .rename(columns={"source_feature": "feature"})
    )
    aggregated.insert(0, "importance_std", 0.0)
    aggregated.insert(0, "rank", range(1, len(aggregated) + 1))
    aggregated.insert(0, "method", "catboost_native_aggregated")
    aggregated = aggregated[
        ["method", "rank", "feature", "importance", "importance_std"]
    ]
    return transformed, aggregated


def _save_plot(frame: pd.DataFrame, title: str, output_path: Path) -> None:
    top = frame.head(15).sort_values("importance")
    figure, axis = plt.subplots(figsize=(8.5, 6.5))
    axis.barh(top["feature"], top["importance"], color="#4C78A8")
    axis.set_xlabel("Importance")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _write_sql_results(
    database_path: Path,
    sql_path: Path,
    combined: pd.DataFrame,
    output_path: Path,
) -> None:
    with sqlite3.connect(database_path) as connection:
        connection.executescript(sql_path.read_text(encoding="utf-8"))
        combined.to_sql(
            "model_feature_importance", connection, if_exists="append", index=False
        )
        pd.read_sql_query(
            "SELECT * FROM model_feature_importance ORDER BY method, rank",
            connection,
        ).to_csv(output_path, index=False)


def run_model_explainability(
    prepared_path: Path,
    tuned_model_path: Path,
    calibrated_model_path: Path,
    database_path: Path,
    sql_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if not tuned_model_path.exists():
        raise FileNotFoundError("Run Stage 5 before explainability.")
    if not calibrated_model_path.exists():
        raise FileNotFoundError("Run Stage 7 before explainability.")

    x_test, y_test = _load_test_partition(prepared_path)
    tuned_model = joblib.load(tuned_model_path)
    calibrated_model = joblib.load(calibrated_model_path)

    permutation = _permutation_importance(calibrated_model, x_test, y_test)
    transformed_native, aggregated_native = _native_catboost_importance(tuned_model)
    combined = pd.concat([permutation, aggregated_native], ignore_index=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    permutation.to_csv(output_dir / "permutation_feature_importance.csv", index=False)
    aggregated_native.to_csv(
        output_dir / "catboost_aggregated_feature_importance.csv", index=False
    )
    transformed_native.to_csv(
        output_dir / "catboost_transformed_feature_importance.csv", index=False
    )
    _save_plot(
        permutation,
        "Calibrated-model permutation importance (PR-AUC)",
        output_dir / "permutation_importance_top15.png",
    )
    _save_plot(
        aggregated_native,
        "CatBoost native importance aggregated by source feature",
        output_dir / "catboost_importance_top15.png",
    )
    _write_sql_results(
        database_path,
        sql_path,
        combined,
        output_dir / "sql_feature_importance.csv",
    )

    summary = {
        "stage": "Stage 9 - Global model explainability",
        "permutation_scoring": "PR-AUC (average precision)",
        "permutation_repeats": PERMUTATION_REPEATS,
        "top_permutation_features": permutation.head(10)[
            ["feature", "importance", "importance_std"]
        ].to_dict(orient="records"),
        "top_native_features": aggregated_native.head(10)[
            ["feature", "importance"]
        ].to_dict(orient="records"),
        "interpretation_warning": (
            "Importance measures predictive association, not causal effect. "
            "Correlated predictors may share or mask importance."
        ),
        "excluded_from_explanations": [
            "customer_id",
            "retention_offer_accepted_flag",
            "received_competitor_offer_flag",
        ],
        "deferred": [
            "Customer-level explanations",
            "Retention action mapping",
            "Deployment and monitoring",
        ],
    }
    (output_dir / "explainability_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary