from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.feature_contract import (
    CATEGORICAL_PREDICTORS,
    FINAL_PREDICTORS,
    TARGET_COLUMN,
)


RANDOM_STATE = 42
TEST_SIZE = 0.20
RESTRICTED_ROUTING_FEATURES = {"gender", "age", "region_circle"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact_inventory(paths: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Required artifact missing: {path}")
        rows.append(
            {
                "artifact_name": name,
                "relative_path": path.as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
                "validation_status": "present_and_hashed",
            }
        )
    return pd.DataFrame(rows)


def _training_reference(prepared_path: Path) -> pd.DataFrame:
    prepared = pd.read_csv(prepared_path)
    expected = FINAL_PREDICTORS + [TARGET_COLUMN]
    if prepared.columns.tolist() != expected:
        raise ValueError("Prepared data does not match the Stage 3 feature contract.")
    x_train, _, _, _ = train_test_split(
        prepared[FINAL_PREDICTORS],
        prepared[TARGET_COLUMN],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=prepared[TARGET_COLUMN],
    )
    return x_train


def _numeric_baseline(x_train: pd.DataFrame) -> pd.DataFrame:
    numeric_columns = [
        column for column in FINAL_PREDICTORS if column not in CATEGORICAL_PREDICTORS
    ]
    rows = []
    for column in numeric_columns:
        values = pd.to_numeric(x_train[column], errors="raise")
        quantiles = values.quantile([0.05, 0.25, 0.50, 0.75, 0.95])
        rows.append(
            {
                "feature": column,
                "reference_rows": len(values),
                "missing_rate": values.isna().mean(),
                "mean": values.mean(),
                "standard_deviation": values.std(),
                "minimum": values.min(),
                "q05": quantiles.loc[0.05],
                "q25": quantiles.loc[0.25],
                "median": quantiles.loc[0.50],
                "q75": quantiles.loc[0.75],
                "q95": quantiles.loc[0.95],
                "maximum": values.max(),
            }
        )
    return pd.DataFrame(rows)


def _categorical_baseline(x_train: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in CATEGORICAL_PREDICTORS:
        counts = x_train[column].astype("string").fillna("<MISSING>").value_counts(
            dropna=False
        )
        for value, count in counts.items():
            rows.append(
                {
                    "feature": column,
                    "category": value,
                    "reference_count": int(count),
                    "reference_proportion": float(count / len(x_train)),
                }
            )
    return pd.DataFrame(rows)


def _readiness_checks(
    x_train: pd.DataFrame,
    tuned_model_path: Path,
    calibrated_model_path: Path,
    review_queue_path: Path,
    catalog_path: Path,
) -> pd.DataFrame:
    tuned_model = joblib.load(tuned_model_path)
    calibrated_model = joblib.load(calibrated_model_path)
    review_queue = pd.read_csv(review_queue_path)
    catalog = pd.read_csv(catalog_path)

    tuned_features = list(getattr(tuned_model, "feature_names_in_", []))
    calibrated_features = list(getattr(calibrated_model, "feature_names_in_", []))
    forbidden_routes = review_queue["primary_review_driver"].isin(
        RESTRICTED_ROUTING_FEATURES
    ).sum()
    checks = [
        ("prepared_schema_matches_contract", list(x_train.columns) == FINAL_PREDICTORS),
        ("tuned_model_schema_matches_contract", tuned_features == FINAL_PREDICTORS),
        (
            "calibrated_model_schema_matches_contract",
            calibrated_features == FINAL_PREDICTORS,
        ),
        ("training_reference_has_rows", len(x_train) > 0),
        ("retention_customer_ids_are_unique", review_queue["customer_id"].is_unique),
        (
            "retention_actions_require_approval",
            review_queue["decision_status"].eq("requires_business_approval").all(),
        ),
        ("restricted_features_do_not_route", forbidden_routes == 0),
        ("retention_catalog_covers_contract", set(catalog["feature"]) == set(FINAL_PREDICTORS)),
    ]
    return pd.DataFrame(
        {
            "check_name": [name for name, _ in checks],
            "status": ["PASS" if result else "FAIL" for _, result in checks],
            "blocking": [True] * len(checks),
        }
    )


def _write_sql(
    database_path: Path,
    sql_path: Path,
    checks: pd.DataFrame,
    artifacts: pd.DataFrame,
    numeric: pd.DataFrame,
    categorical: pd.DataFrame,
    sql_checks_path: Path,
) -> None:
    with sqlite3.connect(database_path) as connection:
        connection.executescript(sql_path.read_text(encoding="utf-8"))
        checks.to_sql("production_readiness_checks", connection, if_exists="append", index=False)
        artifacts.to_sql("production_artifact_inventory", connection, if_exists="append", index=False)
        numeric.to_sql("monitoring_numeric_baseline", connection, if_exists="append", index=False)
        categorical.to_sql("monitoring_categorical_baseline", connection, if_exists="append", index=False)
        pd.read_sql_query(
            "SELECT * FROM production_readiness_checks ORDER BY check_name", connection
        ).to_csv(sql_checks_path, index=False)


def run_production_readiness(
    project_root: Path,
    database_path: Path,
    sql_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    paths = {
        "prepared_features": project_root / "outputs/features/prepared_churn_features.csv",
        "tuned_model": project_root / "outputs/tuning/artifacts/tuned_catboost.joblib",
        "calibrated_model": project_root / "outputs/calibration/calibrated_catboost.joblib",
        "retention_review_queue": project_root / "outputs/retention_strategy/retention_review_queue.csv",
        "retention_action_catalog": project_root / "outputs/retention_strategy/retention_action_catalog.csv",
    }
    artifacts = _artifact_inventory(paths)
    x_train = _training_reference(paths["prepared_features"])
    numeric = _numeric_baseline(x_train)
    categorical = _categorical_baseline(x_train)
    checks = _readiness_checks(
        x_train,
        paths["tuned_model"],
        paths["calibrated_model"],
        paths["retention_review_queue"],
        paths["retention_action_catalog"],
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts.to_csv(output_dir / "artifact_inventory.csv", index=False)
    checks.to_csv(output_dir / "production_readiness_checks.csv", index=False)
    numeric.to_csv(output_dir / "monitoring_numeric_baseline.csv", index=False)
    categorical.to_csv(output_dir / "monitoring_categorical_baseline.csv", index=False)
    _write_sql(
        database_path,
        sql_path,
        checks,
        artifacts,
        numeric,
        categorical,
        output_dir / "sql_production_readiness_checks.csv",
    )

    failed = checks.loc[checks["status"] == "FAIL", "check_name"].tolist()
    summary = {
        "stage": "Stage 13 - Production-readiness validation and monitoring baseline",
        "readiness_status": "PASS" if not failed else "FAIL",
        "checks_passed": int((checks["status"] == "PASS").sum()),
        "checks_total": int(len(checks)),
        "failed_checks": failed,
        "reference_dataset": "Stage 3 training partition only",
        "reference_rows": int(len(x_train)),
        "numeric_features_profiled": int(len(numeric)),
        "categorical_levels_profiled": int(len(categorical)),
        "monitoring_scope": (
            "Reference statistics only; no production batch was supplied, so no "
            "drift result or alert threshold was invented."
        ),
        "deployment_status": "Not deployed by this stage.",
        "deferred": [
            "Business approval and deployment",
            "Production-batch drift calculation",
            "Outcome-delayed performance monitoring",
            "Final documentation and handoff",
        ],
    }
    (output_dir / "production_readiness_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary