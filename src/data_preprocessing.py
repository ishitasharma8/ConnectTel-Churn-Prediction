from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.feature_contract import (
    BINARY_PREDICTORS,
    CATEGORICAL_PREDICTORS,
    FINAL_PREDICTORS,
    NUMERIC_PREDICTORS,
    TARGET_COLUMN,
)

TEST_SIZE = 0.20
RANDOM_STATE = 42


def _load_prepared_features(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            "Prepared feature file is missing. Run `python build_features.py` first."
        )
    df = pd.read_csv(path)
    expected = FINAL_PREDICTORS + [TARGET_COLUMN]
    missing = sorted(set(expected).difference(df.columns))
    unexpected = sorted(set(df.columns).difference(expected))
    if missing or unexpected:
        raise ValueError(
            f"Prepared feature contract mismatch. Missing={missing}; unexpected={unexpected}"
        )
    if df.isna().any().any():
        raise ValueError("Prepared source contains null values.")
    if set(df[TARGET_COLUMN].unique()) != {0, 1}:
        raise ValueError("Target must contain exactly the verified binary domain {0, 1}.")
    return df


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
        verbose_feature_names_out=True,
    )


def _random_oversample_training_only(
    x_train: sparse.csr_matrix,
    y_train: pd.Series,
    random_state: int,
) -> tuple[sparse.csr_matrix, np.ndarray, dict[str, Any]]:
    """Duplicate minority-class training rows; never create synthetic customers."""
    y = y_train.to_numpy(dtype=np.int64)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) != 2:
        raise ValueError("Random oversampling requires the verified binary target.")

    majority_count = int(counts.max())
    rng = np.random.default_rng(random_state)
    selected_parts: list[np.ndarray] = []
    additions: dict[str, int] = {}
    for class_value, class_count in zip(classes, counts):
        indices = np.flatnonzero(y == class_value)
        additional_count = majority_count - int(class_count)
        additions[str(int(class_value))] = additional_count
        if additional_count:
            extra = rng.choice(indices, size=additional_count, replace=True)
            indices = np.concatenate([indices, extra])
        selected_parts.append(indices)

    selected = np.concatenate(selected_parts)
    selected = rng.permutation(selected)
    x_resampled = sparse.csr_matrix(x_train)[selected]
    y_resampled = y[selected]
    metadata = {
        "method": "random_oversampling_by_duplication",
        "scope": "training_set_only",
        "synthetic_rows_created": False,
        "rows_duplicated_by_class": additions,
    }
    return x_resampled, y_resampled, metadata


def _class_counts(values: pd.Series | np.ndarray) -> dict[str, int]:
    series = pd.Series(np.asarray(values))
    return {str(int(k)): int(v) for k, v in series.value_counts().sort_index().items()}


def _run_sql_audits(database_path: Path, sql_path: Path, output_dir: Path) -> None:
    sql_text = sql_path.read_text(encoding="utf-8")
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
    if current_name:
        queries[current_name] = "\n".join(current_lines).strip().rstrip(";")
    if not queries:
        raise ValueError(f"No named SQL audits found in {sql_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as connection:
        for name, query in queries.items():
            pd.read_sql_query(query, connection).to_csv(
                output_dir / f"{name}.csv", index=False
            )


def run_preprocessing(
    prepared_path: Path,
    database_path: Path,
    sql_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    df = _load_prepared_features(prepared_path)
    x = df[FINAL_PREDICTORS]
    y = df[TARGET_COLUMN]

    # Split happens before every learned transformation.
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    if set(x_train.index).intersection(x_test.index):
        raise RuntimeError("Train/test row overlap detected.")

    preprocessor = _build_preprocessor()
    x_train_transformed = sparse.csr_matrix(preprocessor.fit_transform(x_train))
    x_test_transformed = sparse.csr_matrix(preprocessor.transform(x_test))
    feature_names = preprocessor.get_feature_names_out().tolist()

    x_train_resampled, y_train_resampled, resampling = (
        _random_oversample_training_only(
            x_train_transformed, y_train, random_state=RANDOM_STATE
        )
    )

    if x_train_transformed.shape[1] != x_test_transformed.shape[1]:
        raise RuntimeError("Train/test transformed column counts differ.")
    if x_train_transformed.shape[1] != len(feature_names):
        raise RuntimeError("Transformed matrix and feature-name counts differ.")
    if x_test_transformed.shape[0] != len(y_test):
        raise RuntimeError("Test predictors and target row counts differ.")

    output_dir.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(output_dir / "x_train_unresampled.npz", x_train_transformed)
    sparse.save_npz(output_dir / "x_train_resampled.npz", x_train_resampled)
    sparse.save_npz(output_dir / "x_test.npz", x_test_transformed)
    pd.DataFrame({TARGET_COLUMN: y_train.to_numpy()}).to_csv(
        output_dir / "y_train_unresampled.csv", index=False
    )
    pd.DataFrame({TARGET_COLUMN: y_train_resampled}).to_csv(
        output_dir / "y_train_resampled.csv", index=False
    )
    pd.DataFrame({TARGET_COLUMN: y_test.to_numpy()}).to_csv(
        output_dir / "y_test.csv", index=False
    )
    pd.DataFrame({"transformed_feature": feature_names}).to_csv(
        output_dir / "transformed_feature_names.csv", index=False
    )
    joblib.dump(preprocessor, output_dir / "fitted_preprocessor.joblib")
    _run_sql_audits(database_path, sql_path, output_dir / "sql_audits")

    manifest = {
        "stage": "Stage 3B - Leakage-safe split and preprocessing",
        "source_rows": int(len(df)),
        "source_predictors": len(FINAL_PREDICTORS),
        "split": {
            "method": "stratified_random_split",
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "train_test_overlap": 0,
            "train_class_counts": _class_counts(y_train),
            "test_class_counts": _class_counts(y_test),
        },
        "transformations": {
            "fit_scope": "training_rows_only",
            "categorical": {
                "columns": CATEGORICAL_PREDICTORS,
                "method": "one_hot_encoding",
                "unknown_test_categories": "ignored_as_all_zero_for_that_feature",
            },
            "numeric": {
                "columns": NUMERIC_PREDICTORS,
                "method": "standard_scaling",
            },
            "binary": {
                "columns": BINARY_PREDICTORS,
                "method": "passthrough_without_scaling",
            },
            "transformed_feature_count": len(feature_names),
        },
        "resampling": {
            **resampling,
            "before_class_counts": _class_counts(y_train),
            "after_class_counts": _class_counts(y_train_resampled),
            "unresampled_train_rows": int(len(y_train)),
            "resampled_train_rows": int(len(y_train_resampled)),
            "test_set_resampled": False,
        },
        "leakage_controls": [
            "Split before fitting encoder and scaler.",
            "Encoder and scaler fitted only on training rows.",
            "Test rows transformed only with the fitted training preprocessor.",
            "Resampling applied only to transformed training rows.",
            "customer_id, retention_offer_accepted_flag, and received_competitor_offer_flag are absent.",
            "is_churn is used only as the target.",
        ],
        "deferred": [
            "Model training",
            "Hyperparameter tuning",
            "Probability calibration",
            "Decision-threshold selection",
            "Model evaluation",
        ],
    }
    (output_dir / "preprocessing_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest