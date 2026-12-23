from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.feature_contract import (
    CONDITIONAL_FEATURES,
    ENGINEERED_FEATURES,
    EXCLUDED_COLUMNS,
    FINAL_PREDICTORS,
    SAFE_SOURCE_FEATURES,
    TARGET_COLUMN,
)


def _validate_preconditions(df: pd.DataFrame) -> dict[str, int]:
    required = set(SAFE_SOURCE_FEATURES)
    required.update(CONDITIONAL_FEATURES)
    required.update(EXCLUDED_COLUMNS)
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Stage 3 cannot run. Missing columns: {missing}")

    violations = {
        "non_positive_tenure": int((df["tenure_months"] <= 0).sum()),
        "non_positive_monthly_charges": int((df["monthly_charges"] <= 0).sum()),
        "recent_complaints_exceed_12m": int(
            (df["num_complaints_3m"] > df["num_complaints_12m"]).sum()
        ),
    }
    if any(violations.values()):
        raise ValueError(f"Feature precondition failure: {violations}")
    return violations


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Return prepared modeling data and a quarantined conditional feature table."""
    precondition_violations = _validate_preconditions(df)

    prepared = df[SAFE_SOURCE_FEATURES].copy()
    prepared["avg_charge_per_tenure_month"] = (
        df["total_charges"] / df["tenure_months"]
    )
    prepared["overage_to_monthly_charge_ratio"] = (
        df["overage_charges"] / df["monthly_charges"]
    )
    prepared["complaints_prior_9m"] = (
        df["num_complaints_12m"] - df["num_complaints_3m"]
    )
    prepared["recent_complaint_share_12m"] = np.where(
        df["num_complaints_12m"].eq(0),
        0.0,
        df["num_complaints_3m"] / df["num_complaints_12m"],
    )
    prepared["digital_activity_30d"] = (
        df["app_logins_30d"] + df["selfcare_transactions_30d"]
    )
    prepared[TARGET_COLUMN] = df[TARGET_COLUMN]

    conditional = df[CONDITIONAL_FEATURES + [TARGET_COLUMN]].copy()
    conditional.insert(0, "availability_status", "prediction_time_not_verified")

    expected_columns = FINAL_PREDICTORS + [TARGET_COLUMN]
    if prepared.columns.tolist() != expected_columns:
        raise RuntimeError("Prepared feature columns do not match the feature contract.")
    if len(prepared) != len(df):
        raise RuntimeError("Feature preparation changed the row count.")
    if prepared.isna().any().any():
        nulls = prepared.isna().sum()
        raise RuntimeError(f"Prepared features contain nulls: {nulls[nulls > 0].to_dict()}")
    if not np.isfinite(prepared.select_dtypes(include="number")).all().all():
        raise RuntimeError("Prepared numeric features contain non-finite values.")

    return prepared, conditional, precondition_violations


def _execute_sql_features(database_path: Path, sql_path: Path) -> None:
    if not sql_path.exists():
        raise FileNotFoundError(f"Stage 3 SQL file not found: {sql_path}")
    with sqlite3.connect(database_path) as connection:
        connection.executescript(sql_path.read_text(encoding="utf-8"))


def _validate_sql_parity(
    prepared: pd.DataFrame,
    database_path: Path,
) -> dict[str, Any]:
    with sqlite3.connect(database_path) as connection:
        sql_prepared = pd.read_sql_query(
            "SELECT * FROM prepared_churn_features ORDER BY rowid", connection
        )
        sql_conditional_count = connection.execute(
            "SELECT COUNT(*) FROM conditional_competitor_feature"
        ).fetchone()[0]

    if sql_prepared.columns.tolist() != prepared.columns.tolist():
        raise RuntimeError("Python and SQL prepared columns do not match.")
    if len(sql_prepared) != len(prepared):
        raise RuntimeError("Python and SQL prepared row counts do not match.")

    mismatches: dict[str, int] = {}
    for column in prepared.columns:
        left = prepared[column].reset_index(drop=True)
        right = sql_prepared[column].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(left):
            mismatch = ~np.isclose(
                left.astype(float), right.astype(float), rtol=1e-10, atol=1e-12
            )
        else:
            mismatch = left.astype(str).ne(right.astype(str)).to_numpy()
        mismatches[column] = int(np.asarray(mismatch).sum())

    if any(mismatches.values()):
        raise RuntimeError(f"Python/SQL feature parity failed: {mismatches}")
    if sql_conditional_count != len(prepared):
        raise RuntimeError("Conditional SQL table row count does not match source data.")
    return {
        "python_sql_row_count_match": True,
        "python_sql_column_order_match": True,
        "python_sql_value_mismatch_count": int(sum(mismatches.values())),
        "conditional_table_row_count": int(sql_conditional_count),
    }


def run_feature_preparation(
    df: pd.DataFrame,
    database_path: Path,
    sql_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared, conditional, violations = build_features(df)

    prepared.to_csv(output_dir / "prepared_churn_features.csv", index=False)
    conditional.to_csv(output_dir / "conditional_competitor_feature.csv", index=False)
    (output_dir / "feature_definitions.json").write_text(
        json.dumps(ENGINEERED_FEATURES, indent=2), encoding="utf-8"
    )

    _execute_sql_features(database_path, sql_path)
    parity = _validate_sql_parity(prepared, database_path)

    engineered_summary = []
    for feature in ENGINEERED_FEATURES:
        series = prepared[feature]
        engineered_summary.append(
            {
                "feature": feature,
                "minimum": float(series.min()),
                "maximum": float(series.max()),
                "mean": float(series.mean()),
                "null_count": int(series.isna().sum()),
                "infinite_count": int((~np.isfinite(series)).sum()),
            }
        )
    pd.DataFrame(engineered_summary).to_csv(
        output_dir / "engineered_feature_quality.csv", index=False
    )

    manifest = {
        "stage": "Stage 3 - Feature Engineering and Final Feature Preparation",
        "row_count": int(len(prepared)),
        "source_predictor_count": len(SAFE_SOURCE_FEATURES),
        "engineered_predictor_count": len(ENGINEERED_FEATURES),
        "final_predictor_count": len(FINAL_PREDICTORS),
        "target_column": TARGET_COLUMN,
        "final_predictors": FINAL_PREDICTORS,
        "excluded_columns": EXCLUDED_COLUMNS,
        "conditional_features_quarantined": CONDITIONAL_FEATURES,
        "precondition_violations": violations,
        "quality_checks": {
            "row_count_preserved": len(prepared) == len(df),
            "duplicate_full_rows": int(prepared.duplicated().sum()),
            "total_null_values": int(prepared.isna().sum().sum()),
            "target_unchanged": prepared[TARGET_COLUMN].equals(df[TARGET_COLUMN]),
            **parity,
        },
        "preprocessing_deferred": (
            "Categorical encoding, scaling, imputation estimators, and any learned "
            "transformation must be fitted after a future split using training data only."
        ),
        "limitations": [
            "The source does not contain observation or churn-event dates; temporal ordering cannot be fully proven.",
            "received_competitor_offer_flag remains quarantined until prediction-time availability is confirmed.",
            "retention_offer_accepted_flag is excluded as a post-treatment leakage risk.",
            "No split, resampling, model training, tuning, or evaluation was performed.",
        ],
    }
    (output_dir / "feature_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest