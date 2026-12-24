from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.model_selection import train_test_split

from src.feature_contract import (
    CATEGORICAL_PREDICTORS,
    FINAL_PREDICTORS,
    TARGET_COLUMN,
)


RANDOM_STATE = 42
TEST_SIZE = 0.20
TOP_DRIVER_COUNT = 3


def _source_feature(transformed_name: str) -> str:
    group, _, remainder = transformed_name.partition("__")
    if group == "categorical":
        for feature in sorted(CATEGORICAL_PREDICTORS, key=len, reverse=True):
            if remainder == feature or remainder.startswith(f"{feature}_"):
                return feature
        raise ValueError(f"Cannot map transformed feature: {transformed_name}")
    return remainder


def _load_cohort(
    raw_path: Path,
    prepared_path: Path,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    raw = pd.read_csv(raw_path)
    prepared = pd.read_csv(prepared_path)
    expected = FINAL_PREDICTORS + [TARGET_COLUMN]
    if prepared.columns.tolist() != expected:
        raise ValueError("Prepared data does not match the Stage 3 feature contract.")
    if len(raw) != len(prepared):
        raise ValueError("Raw and prepared row counts do not match.")

    _, x_test, _, y_test = train_test_split(
        prepared[FINAL_PREDICTORS],
        prepared[TARGET_COLUMN],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=prepared[TARGET_COLUMN],
    )
    customer_ids = raw.loc[x_test.index, "customer_id"].copy()
    if customer_ids.isna().any() or customer_ids.duplicated().any():
        raise ValueError("Customer identifiers must be complete and unique.")
    if "customer_id" in x_test.columns:
        raise RuntimeError("customer_id entered the model predictor matrix.")
    return x_test, y_test, customer_ids


def _aggregate_shap_by_source(
    transformed_names: list[str],
    transformed_shap: np.ndarray,
) -> tuple[list[str], np.ndarray]:
    source_names = [_source_feature(name) for name in transformed_names]
    ordered_sources = list(dict.fromkeys(source_names))
    aggregated = np.zeros((transformed_shap.shape[0], len(ordered_sources)))
    for source_index, source in enumerate(ordered_sources):
        transformed_indexes = [
            index for index, name in enumerate(source_names) if name == source
        ]
        aggregated[:, source_index] = transformed_shap[:, transformed_indexes].sum(axis=1)
    return ordered_sources, aggregated


def _build_customer_explanations(
    customer_ids: pd.Series,
    calibrated_probability: np.ndarray,
    source_names: list[str],
    source_shap: np.ndarray,
) -> pd.DataFrame:
    top_indexes = np.argsort(np.abs(source_shap), axis=1)[:, ::-1][
        :, :TOP_DRIVER_COUNT
    ]
    output = pd.DataFrame(
        {
            "customer_id": customer_ids.to_numpy(),
            "calibrated_churn_probability": calibrated_probability,
        }
    )
    for position in range(TOP_DRIVER_COUNT):
        indexes = top_indexes[:, position]
        values = source_shap[np.arange(len(source_shap)), indexes]
        output[f"driver_{position + 1}"] = [source_names[index] for index in indexes]
        output[f"driver_{position + 1}_effect"] = np.where(
            values >= 0, "increases_model_score", "decreases_model_score"
        )
        output[f"driver_{position + 1}_shap"] = values
    return output.sort_values(
        "calibrated_churn_probability", ascending=False
    ).reset_index(drop=True)


def _write_sql_results(
    database_path: Path,
    sql_path: Path,
    explanations: pd.DataFrame,
    output_path: Path,
) -> None:
    with sqlite3.connect(database_path) as connection:
        connection.executescript(sql_path.read_text(encoding="utf-8"))
        explanations.to_sql(
            "customer_churn_explanations", connection, if_exists="append", index=False
        )
        pd.read_sql_query(
            "SELECT * FROM customer_churn_explanations "
            "ORDER BY calibrated_churn_probability DESC",
            connection,
        ).to_csv(output_path, index=False)


def run_customer_explanations(
    raw_path: Path,
    prepared_path: Path,
    tuned_model_path: Path,
    calibrated_model_path: Path,
    database_path: Path,
    sql_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if not tuned_model_path.exists():
        raise FileNotFoundError("Run Stage 5 before customer explanations.")
    if not calibrated_model_path.exists():
        raise FileNotFoundError("Run Stage 7 before customer explanations.")

    x_test, _, customer_ids = _load_cohort(raw_path, prepared_path)
    tuned_pipeline = joblib.load(tuned_model_path)
    calibrated_model = joblib.load(calibrated_model_path)

    preprocessor = tuned_pipeline.named_steps["preprocessor"]
    wrapper = tuned_pipeline.named_steps["model"]
    catboost = wrapper.estimator_
    transformed = preprocessor.transform(x_test)
    transformed_names = preprocessor.get_feature_names_out().tolist()

    shap_with_bias = catboost.get_feature_importance(
        Pool(transformed), type="ShapValues"
    )
    transformed_shap = shap_with_bias[:, :-1]
    expected_value = shap_with_bias[:, -1]
    raw_prediction = catboost.predict(transformed, prediction_type="RawFormulaVal")
    reconstruction_error = np.abs(
        transformed_shap.sum(axis=1) + expected_value - raw_prediction
    )

    source_names, source_shap = _aggregate_shap_by_source(
        transformed_names, transformed_shap
    )
    calibrated_probability = calibrated_model.predict_proba(x_test)[:, 1]
    explanations = _build_customer_explanations(
        customer_ids, calibrated_probability, source_names, source_shap
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    explanations.to_csv(output_dir / "customer_top_driver_explanations.csv", index=False)
    global_local_importance = pd.DataFrame(
        {
            "feature": source_names,
            "mean_absolute_shap": np.abs(source_shap).mean(axis=0),
        }
    ).sort_values("mean_absolute_shap", ascending=False)
    global_local_importance.insert(
        0, "rank", range(1, len(global_local_importance) + 1)
    )
    global_local_importance.to_csv(
        output_dir / "mean_absolute_customer_shap.csv", index=False
    )
    _write_sql_results(
        database_path,
        sql_path,
        explanations,
        output_dir / "sql_customer_explanations.csv",
    )

    summary = {
        "stage": "Stage 11 - Customer-level model explanations",
        "customers_explained": int(len(explanations)),
        "drivers_per_customer": TOP_DRIVER_COUNT,
        "explanation_method": "CatBoost SHAP values aggregated to source features",
        "explained_model": "Tuned CatBoost before sigmoid probability calibration",
        "probability_displayed": "Sigmoid-calibrated churn probability",
        "maximum_shap_reconstruction_error": float(reconstruction_error.max()),
        "identifier_usage": (
            "customer_id was reattached after explanation and was not a predictor."
        ),
        "interpretation_warning": (
            "Positive SHAP values increase the CatBoost model score; negative values "
            "decrease it. They are model explanations, not causal conclusions."
        ),
        "deferred": [
            "Retention action mapping",
            "Production validation and monitoring",
            "Final documentation and handoff",
        ],
    }
    (output_dir / "customer_explanation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
