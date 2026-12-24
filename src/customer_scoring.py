from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.feature_contract import FINAL_PREDICTORS, TARGET_COLUMN


RANDOM_STATE = 42
TEST_SIZE = 0.20
OPERATIONAL_CONTEXT_COLUMNS = [
    "customer_id",
    "segment_value",
    "arpu",
    "monthly_charges",
    "plan_type",
    "contract_type",
]


def _load_scoring_cohort(
    raw_path: Path,
    prepared_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    raw = pd.read_csv(raw_path)
    prepared = pd.read_csv(prepared_path)
    expected = FINAL_PREDICTORS + [TARGET_COLUMN]
    if prepared.columns.tolist() != expected:
        raise ValueError("Prepared data does not match the Stage 3 feature contract.")
    if len(raw) != len(prepared):
        raise ValueError("Raw and prepared row counts do not match.")
    if raw["customer_id"].duplicated().any() or raw["customer_id"].isna().any():
        raise ValueError("customer_id must be complete and unique for score delivery.")

    _, x_test, _, y_test = train_test_split(
        prepared[FINAL_PREDICTORS],
        prepared[TARGET_COLUMN],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=prepared[TARGET_COLUMN],
    )
    context = raw.loc[x_test.index, OPERATIONAL_CONTEXT_COLUMNS].copy()
    if "customer_id" in x_test.columns:
        raise RuntimeError("customer_id entered the model predictor matrix.")
    return x_test, context, y_test


def _write_sql_scores(
    database_path: Path,
    sql_path: Path,
    scores: pd.DataFrame,
    output_path: Path,
) -> None:
    with sqlite3.connect(database_path) as connection:
        connection.executescript(sql_path.read_text(encoding="utf-8"))
        scores.to_sql(
            "customer_churn_scores", connection, if_exists="append", index=False
        )
        pd.read_sql_query(
            "SELECT * FROM customer_churn_scores ORDER BY probability_rank",
            connection,
        ).to_csv(output_path, index=False)


def run_customer_scoring(
    raw_path: Path,
    prepared_path: Path,
    calibrated_model_path: Path,
    database_path: Path,
    sql_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if not calibrated_model_path.exists():
        raise FileNotFoundError("Run Stage 7 before customer scoring.")

    x_test, context, y_test = _load_scoring_cohort(raw_path, prepared_path)
    calibrated_model = joblib.load(calibrated_model_path)
    probability = calibrated_model.predict_proba(x_test)[:, 1]

    scores = context.reset_index(drop=True)
    scores.insert(1, "churn_probability", probability)
    scores["probability_rank"] = (
        scores["churn_probability"].rank(method="first", ascending=False).astype(int)
    )
    cohort_size = len(scores)
    scores["probability_percentile"] = (
        cohort_size - scores["probability_rank"] + 1
    ) / cohort_size
    scores = scores.sort_values("probability_rank").reset_index(drop=True)

    if scores["customer_id"].duplicated().any():
        raise RuntimeError("Scoring output contains duplicate customer IDs.")
    if not scores["churn_probability"].between(0, 1).all():
        raise RuntimeError("Churn probabilities must remain between zero and one.")

    output_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output_dir / "heldout_customer_churn_scores.csv", index=False)

    outcome_by_index = pd.Series(y_test.to_numpy(), index=x_test.index)
    evaluation = scores.merge(
        pd.DataFrame(
            {
                "customer_id": context["customer_id"],
                "actual_is_churn": outcome_by_index.loc[context.index].to_numpy(),
            }
        ),
        on="customer_id",
        how="left",
        validate="one_to_one",
    )
    evaluation.to_csv(
        output_dir / "heldout_scores_with_actual_outcome.csv", index=False
    )
    _write_sql_scores(
        database_path,
        sql_path,
        scores,
        output_dir / "sql_customer_churn_scores.csv",
    )

    summary = {
        "stage": "Stage 10 - Customer-level churn scoring and ranking",
        "cohort": "Existing held-out evaluation customers",
        "customers_scored": cohort_size,
        "minimum_probability": float(scores["churn_probability"].min()),
        "maximum_probability": float(scores["churn_probability"].max()),
        "mean_probability": float(scores["churn_probability"].mean()),
        "identifier_usage": (
            "customer_id was reattached after prediction and was never a model feature."
        ),
        "ranking_rule": "Descending calibrated churn probability only.",
        "not_created": [
            "Risk-category thresholds",
            "Automatic retention-contact decisions",
            "Retention offers or treatments",
            "Production scoring for new unlabeled customers",
        ],
        "limitations": [
            "This file scores the existing held-out cohort, not a new production population.",
            "The statistical threshold from Stage 8 is not approved for operations.",
        ],
    }
    (output_dir / "scoring_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
