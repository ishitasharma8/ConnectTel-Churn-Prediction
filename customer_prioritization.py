from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ============================================================
# CONNECTTEL
# HIGH-RISK × HIGH-VALUE CUSTOMER PRIORITIZATION
# ============================================================

CUSTOMER_ID_COLUMN = "customer_id"
PROBABILITY_COLUMN = "churn_probability"
ARPU_COLUMN = "arpu"

SEGMENT_VALUE_COLUMN = "segment_value"
MONTHLY_CHARGES_COLUMN = "monthly_charges"
PLAN_TYPE_COLUMN = "plan_type"
CONTRACT_TYPE_COLUMN = "contract_type"
PROBABILITY_RANK_COLUMN = "probability_rank"
PROBABILITY_PERCENTILE_COLUMN = "probability_percentile"

# ------------------------------------------------------------
# Existing Stage 8 provisional model threshold
# ------------------------------------------------------------

CHURN_RISK_THRESHOLD = 0.29766

# ------------------------------------------------------------
# High-value definition
# ------------------------------------------------------------

HIGH_VALUE_PERCENTILE = 0.75

# ============================================================
# Utility functions
# ============================================================

def _json_safe(value: Any) -> Any:
    """
    Convert pandas / numpy objects into JSON-safe Python values.
    """

    if value is None:
        return None

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        if np.isnan(value):
            return None

        return float(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    if pd.isna(value):
        return None

    return value


def validate_scoring_data(
    df: pd.DataFrame,
) -> None:
    """
    Validate the customer scoring file.

    The analysis stops rather than inventing missing columns.
    """

    required_columns = {
        CUSTOMER_ID_COLUMN,
        PROBABILITY_COLUMN,
        ARPU_COLUMN,
    }

    missing_columns = (
        required_columns.difference(df.columns)
    )

    if missing_columns:
        raise KeyError(
            "Required columns are missing from "
            "heldout_customer_churn_scores.csv:\n"
            f"{sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError(
            "heldout_customer_churn_scores.csv is empty."
        )

    if df[CUSTOMER_ID_COLUMN].isna().any():
        raise ValueError(
            "customer_id contains missing values."
        )

    if df[CUSTOMER_ID_COLUMN].duplicated().any():
        duplicate_count = int(
            df[CUSTOMER_ID_COLUMN]
            .duplicated()
            .sum()
        )

        raise ValueError(
            "customer_id must be unique inside the "
            "customer-scoring output.\n"
            f"Duplicate rows found: {duplicate_count}"
        )


def prepare_scoring_data(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Prepare existing scored customer data.

    No new source columns are invented.
    """

    result = df.copy()

    result.columns = [
        str(column).strip()
        for column in result.columns
    ]

    validate_scoring_data(result)

    result[PROBABILITY_COLUMN] = pd.to_numeric(
        result[PROBABILITY_COLUMN],
        errors="coerce",
    )

    result[ARPU_COLUMN] = pd.to_numeric(
        result[ARPU_COLUMN],
        errors="coerce",
    )

    if result[PROBABILITY_COLUMN].isna().any():
        bad_rows = int(
            result[PROBABILITY_COLUMN]
            .isna()
            .sum()
        )

        raise ValueError(
            "churn_probability contains "
            f"{bad_rows} non-numeric or missing values."
        )

    invalid_probability_mask = (
        (result[PROBABILITY_COLUMN] < 0)
        | (result[PROBABILITY_COLUMN] > 1)
    )

    if invalid_probability_mask.any():
        invalid_count = int(
            invalid_probability_mask.sum()
        )

        raise ValueError(
            "churn_probability must be between "
            "0 and 1.\n"
            f"Invalid rows: {invalid_count}"
        )

    if result[ARPU_COLUMN].isna().any():
        bad_rows = int(
            result[ARPU_COLUMN]
            .isna()
            .sum()
        )

        raise ValueError(
            f"arpu contains {bad_rows} missing "
            "or non-numeric values."
        )

    if (result[ARPU_COLUMN] < 0).any():
        bad_rows = int(
            (result[ARPU_COLUMN] < 0).sum()
        )

        raise ValueError(
            "ARPU cannot be negative.\n"
            f"Invalid rows: {bad_rows}"
        )

    return result

# ============================================================
# Risk classification
# ============================================================

def add_churn_risk_flag(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Mark customers whose calibrated churn probability meets
    or exceeds the existing Stage 8 threshold.

    Threshold:
        0.29766

    This threshold comes from the project's previous
    threshold-analysis stage.
    """

    result = df.copy()

    result["high_churn_risk"] = (
        result[PROBABILITY_COLUMN]
        >= CHURN_RISK_THRESHOLD
    ).astype(int)

    result["risk_class"] = np.where(
        result["high_churn_risk"] == 1,
        "High Risk",
        "Lower Risk",
    )

    return result

# ============================================================
# Customer value classification
# ============================================================

def calculate_high_value_threshold(
    df: pd.DataFrame,
) -> float:
    """
    Calculate the high-value ARPU threshold.

    High-value definition:
        ARPU >= actual dataset 75th percentile

    This creates a value tier using the real scored customer
    population instead of assigning an arbitrary currency value.
    """

    arpu_values = pd.to_numeric(
        df[ARPU_COLUMN],
        errors="coerce",
    ).dropna()

    if arpu_values.empty:
        raise ValueError(
            "No usable ARPU values are available."
        )

    threshold = float(
        arpu_values.quantile(
            HIGH_VALUE_PERCENTILE
        )
    )

    return threshold

def add_customer_value_flag(
    df: pd.DataFrame,
    high_value_threshold: float,
) -> pd.DataFrame:
    """
    Classify customers as high value based on ARPU.
    """

    result = df.copy()

    result["high_value_customer"] = (
        result[ARPU_COLUMN]
        >= high_value_threshold
    ).astype(int)

    result["value_class"] = np.where(
        result["high_value_customer"] == 1,
        "High Value",
        "Standard Value",
    )

    return result


# ============================================================
# Priority classification
# ============================================================


def assign_retention_priority(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Combine churn risk and customer value.

    Priority structure:

    P1:
        High Risk + High Value

        These customers require first retention attention.

    P2:
        High Risk + Standard Value

        These customers are churn risks, but have lower
        commercial value than P1.

    P3:
        Lower Risk + High Value

        These customers are valuable but do not currently
        cross the churn-risk threshold.

        They should be protected/monitored.

    P4:
        Lower Risk + Standard Value

        Lowest immediate retention priority.
    """

    result = df.copy()

    conditions = [
        (
            (result["high_churn_risk"] == 1)
            & (result["high_value_customer"] == 1)
        ),
        (
            (result["high_churn_risk"] == 1)
            & (result["high_value_customer"] == 0)
        ),
        (
            (result["high_churn_risk"] == 0)
            & (result["high_value_customer"] == 1)
        ),
        (
            (result["high_churn_risk"] == 0)
            & (result["high_value_customer"] == 0)
        ),
    ]

    priorities = [
        "P1 - High Risk + High Value",
        "P2 - High Risk + Standard Value",
        "P3 - Lower Risk + High Value",
        "P4 - Lower Risk + Standard Value",
    ]

    result["retention_priority"] = np.select(
        conditions,
        priorities,
        default="Unclassified",
    )

    result["priority_level"] = np.select(
        conditions,
        [1, 2, 3, 4],
        default=99,
    ).astype(int)

    return result


# ============================================================
# Percentile information
# ============================================================


def add_value_percentile(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate where each customer's ARPU sits relative
    to other scored customers.
    """

    result = df.copy()

    result["arpu_percentile"] = (
        result[ARPU_COLUMN]
        .rank(
            method="average",
            pct=True,
        )
    )

    return result


# ============================================================
# Operational ranking
# ============================================================


def build_operational_ranking(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Rank customers for retention-team action.

    No composite/random score is generated.

    Ranking rules:

    1. Priority level
    2. Higher churn probability
    3. Higher ARPU
    4. customer_id for deterministic tie-breaking
    """

    result = df.copy()

    result = result.sort_values(
        by=[
            "priority_level",
            PROBABILITY_COLUMN,
            ARPU_COLUMN,
            CUSTOMER_ID_COLUMN,
        ],
        ascending=[
            True,
            False,
            False,
            True,
        ],
        kind="mergesort",
    ).reset_index(drop=True)

    result["retention_queue_rank"] = (
        np.arange(
            1,
            len(result) + 1,
        )
    )

    return result


# ============================================================
# Priority summary
# ============================================================


def build_priority_summary(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create business summary of each retention-priority group.
    """

    summary = (
        df.groupby(
            [
                "priority_level",
                "retention_priority",
            ],
            dropna=False,
        )
        .agg(
            customers=(
                CUSTOMER_ID_COLUMN,
                "count",
            ),
            average_churn_probability=(
                PROBABILITY_COLUMN,
                "mean",
            ),
            median_churn_probability=(
                PROBABILITY_COLUMN,
                "median",
            ),
            average_arpu=(
                ARPU_COLUMN,
                "mean",
            ),
            median_arpu=(
                ARPU_COLUMN,
                "median",
            ),
            total_arpu=(
                ARPU_COLUMN,
                "sum",
            ),
        )
        .reset_index()
        .sort_values(
            "priority_level"
        )
    )

    total_customers = len(df)

    summary["customer_share"] = np.where(
        total_customers > 0,
        summary["customers"]
        / total_customers,
        np.nan,
    )

    return summary


# ============================================================
# Plan analysis
# ============================================================


def build_plan_priority_summary(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Analyze retention priority by actual plan_type.

    Runs only when plan_type exists.
    """

    if PLAN_TYPE_COLUMN not in df.columns:
        return pd.DataFrame()

    result = (
        df.groupby(
            [
                PLAN_TYPE_COLUMN,
                "priority_level",
                "retention_priority",
            ],
            dropna=False,
        )
        .agg(
            customers=(
                CUSTOMER_ID_COLUMN,
                "count",
            ),
            average_churn_probability=(
                PROBABILITY_COLUMN,
                "mean",
            ),
            average_arpu=(
                ARPU_COLUMN,
                "mean",
            ),
        )
        .reset_index()
        .sort_values(
            [
                PLAN_TYPE_COLUMN,
                "priority_level",
            ]
        )
    )

    return result


# ============================================================
# Contract analysis
# ============================================================


def build_contract_priority_summary(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Analyze retention priority by actual contract_type.

    Runs only when contract_type exists.
    """

    if CONTRACT_TYPE_COLUMN not in df.columns:
        return pd.DataFrame()

    result = (
        df.groupby(
            [
                CONTRACT_TYPE_COLUMN,
                "priority_level",
                "retention_priority",
            ],
            dropna=False,
        )
        .agg(
            customers=(
                CUSTOMER_ID_COLUMN,
                "count",
            ),
            average_churn_probability=(
                PROBABILITY_COLUMN,
                "mean",
            ),
            average_arpu=(
                ARPU_COLUMN,
                "mean",
            ),
        )
        .reset_index()
        .sort_values(
            [
                CONTRACT_TYPE_COLUMN,
                "priority_level",
            ]
        )
    )

    return result


# ============================================================
# Segment value analysis
# ============================================================


def build_existing_value_segment_summary(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Preserve and analyze the project's existing segment_value
    field.

    No assumptions are made about what labels segment_value
    contains.
    """

    if SEGMENT_VALUE_COLUMN not in df.columns:
        return pd.DataFrame()

    result = (
        df.groupby(
            [
                SEGMENT_VALUE_COLUMN,
                "priority_level",
                "retention_priority",
            ],
            dropna=False,
        )
        .agg(
            customers=(
                CUSTOMER_ID_COLUMN,
                "count",
            ),
            average_churn_probability=(
                PROBABILITY_COLUMN,
                "mean",
            ),
            average_arpu=(
                ARPU_COLUMN,
                "mean",
            ),
        )
        .reset_index()
        .sort_values(
            [
                SEGMENT_VALUE_COLUMN,
                "priority_level",
            ]
        )
    )

    return result


# ============================================================
# P1 customer queue
# ============================================================


def build_p1_retention_queue(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create the operational list of customers who require
    highest retention priority:

        High churn risk
        AND
        high customer value
    """

    p1 = df.loc[
        df["priority_level"] == 1
    ].copy()

    if p1.empty:
        return pd.DataFrame(
            columns=df.columns
        )

    p1 = p1.sort_values(
        by=[
            PROBABILITY_COLUMN,
            ARPU_COLUMN,
            CUSTOMER_ID_COLUMN,
        ],
        ascending=[
            False,
            False,
            True,
        ],
        kind="mergesort",
    ).reset_index(drop=True)

    p1["p1_queue_rank"] = np.arange(
        1,
        len(p1) + 1,
    )

    return p1


# ============================================================
# Export column ordering
# ============================================================


def order_customer_output_columns(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Put the most important business fields first.
    """

    preferred_columns = [
        CUSTOMER_ID_COLUMN,
        PROBABILITY_COLUMN,
        "risk_class",
        "high_churn_risk",
        ARPU_COLUMN,
        "arpu_percentile",
        "value_class",
        "high_value_customer",
        "retention_priority",
        "priority_level",
        "retention_queue_rank",
        SEGMENT_VALUE_COLUMN,
        MONTHLY_CHARGES_COLUMN,
        PLAN_TYPE_COLUMN,
        CONTRACT_TYPE_COLUMN,
        PROBABILITY_RANK_COLUMN,
        PROBABILITY_PERCENTILE_COLUMN,
    ]

    existing_preferred = [
        column
        for column in preferred_columns
        if column in df.columns
    ]

    remaining_columns = [
        column
        for column in df.columns
        if column not in existing_preferred
    ]

    return df[
        existing_preferred
        + remaining_columns
    ]


# ============================================================
# Main analysis
# ============================================================


def run_customer_prioritization(
    scoring_df: pd.DataFrame,
    output_dir: str | Path,
) -> dict[str, Any]:
    """
    Run complete High-Risk × High-Value prioritization.
    """

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 1. Validate and prepare actual scoring output
    # --------------------------------------------------------

    df = prepare_scoring_data(
        scoring_df
    )

    # --------------------------------------------------------
    # 2. Apply existing churn-risk threshold
    # --------------------------------------------------------

    df = add_churn_risk_flag(
        df
    )

    # --------------------------------------------------------
    # 3. Calculate high-value ARPU threshold
    # --------------------------------------------------------

    high_value_threshold = (
        calculate_high_value_threshold(
            df
        )
    )

    df = add_customer_value_flag(
        df,
        high_value_threshold,
    )

    # --------------------------------------------------------
    # 4. Add ARPU percentile
    # --------------------------------------------------------

    df = add_value_percentile(
        df
    )

    # --------------------------------------------------------
    # 5. Assign retention priority
    # --------------------------------------------------------

    df = assign_retention_priority(
        df
    )

    # --------------------------------------------------------
    # 6. Build deterministic retention queue
    # --------------------------------------------------------

    df = build_operational_ranking(
        df
    )

    df = order_customer_output_columns(
        df
    )

    # --------------------------------------------------------
    # 7. Business summaries
    # --------------------------------------------------------

    priority_summary = (
        build_priority_summary(
            df
        )
    )

    plan_summary = (
        build_plan_priority_summary(
            df
        )
    )

    contract_summary = (
        build_contract_priority_summary(
            df
        )
    )

    value_segment_summary = (
        build_existing_value_segment_summary(
            df
        )
    )

    p1_queue = (
        build_p1_retention_queue(
            df
        )
    )

    # --------------------------------------------------------
    # Save complete customer prioritization
    # --------------------------------------------------------

    df.to_csv(
        output_dir
        / "customer_retention_priorities.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Save P1 queue
    # --------------------------------------------------------

    p1_queue.to_csv(
        output_dir
        / "p1_high_risk_high_value_customers.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Save priority summary
    # --------------------------------------------------------

    priority_summary.to_csv(
        output_dir
        / "retention_priority_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Save plan-level summary
    # --------------------------------------------------------

    if not plan_summary.empty:
        plan_summary.to_csv(
            output_dir
            / "retention_priority_by_plan.csv",
            index=False,
        )

    # --------------------------------------------------------
    # Save contract-level summary
    # --------------------------------------------------------

    if not contract_summary.empty:
        contract_summary.to_csv(
            output_dir
            / "retention_priority_by_contract.csv",
            index=False,
        )

    # --------------------------------------------------------
    # Save existing value-segment summary
    # --------------------------------------------------------

    if not value_segment_summary.empty:
        value_segment_summary.to_csv(
            output_dir
            / "retention_priority_by_existing_value_segment.csv",
            index=False,
        )

    # --------------------------------------------------------
    # Business counts
    # --------------------------------------------------------

    total_customers = len(df)

    high_risk_customers = int(
        df["high_churn_risk"].sum()
    )

    high_value_customers = int(
        df["high_value_customer"].sum()
    )

    p1_customers = int(
        (df["priority_level"] == 1).sum()
    )

    p2_customers = int(
        (df["priority_level"] == 2).sum()
    )

    p3_customers = int(
        (df["priority_level"] == 3).sum()
    )

    p4_customers = int(
        (df["priority_level"] == 4).sum()
    )

    # --------------------------------------------------------
    # Revenue / value exposure proxy
    # --------------------------------------------------------

    total_arpu = float(
        df[ARPU_COLUMN].sum()
    )

    p1_arpu = float(
        df.loc[
            df["priority_level"] == 1,
            ARPU_COLUMN,
        ].sum()
    )

    high_risk_arpu = float(
        df.loc[
            df["high_churn_risk"] == 1,
            ARPU_COLUMN,
        ].sum()
    )

    p1_arpu_share = (
        p1_arpu / total_arpu
        if total_arpu > 0
        else np.nan
    )

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    summary = {
        "analysis":
            "High-Risk × High-Value Customer Prioritization",

        "risk_definition": {
            "probability_column":
                PROBABILITY_COLUMN,

            "threshold":
                CHURN_RISK_THRESHOLD,

            "threshold_source":
                (
                    "Existing Stage 8 provisional "
                    "F1-maximizing threshold from "
                    "out-of-fold model probabilities"
                ),

            "important_note":
                (
                    "This remains a provisional model "
                    "threshold until ConnectTel provides "
                    "retention capacity/cost constraints."
                ),
        },

        "value_definition": {
            "value_column":
                ARPU_COLUMN,

            "method":
                "Actual scored-customer ARPU distribution",

            "high_value_percentile":
                HIGH_VALUE_PERCENTILE,

            "high_value_threshold":
                high_value_threshold,

            "definition":
                (
                    "High Value = ARPU greater than or "
                    "equal to the scored population "
                    "75th percentile"
                ),
        },

        "customer_counts": {
            "total_scored_customers":
                total_customers,

            "high_risk_customers":
                high_risk_customers,

            "high_value_customers":
                high_value_customers,

            "p1_high_risk_high_value":
                p1_customers,

            "p2_high_risk_standard_value":
                p2_customers,

            "p3_lower_risk_high_value":
                p3_customers,

            "p4_lower_risk_standard_value":
                p4_customers,
        },

        "value_exposure": {
            "total_arpu":
                total_arpu,

            "high_risk_customer_arpu":
                high_risk_arpu,

            "p1_customer_arpu":
                p1_arpu,

            "p1_share_of_total_arpu":
                _json_safe(
                    p1_arpu_share
                ),
        },

        "priority_logic": {
            "P1":
                "High Risk + High Value",

            "P2":
                "High Risk + Standard Value",

            "P3":
                "Lower Risk + High Value",

            "P4":
                "Lower Risk + Standard Value",
        },

        "ranking_logic": [
            "Priority level ascending",
            "Churn probability descending",
            "ARPU descending",
            "customer_id ascending for deterministic tie-breaking",
        ],

        "outputs": {
            "all_customers":
                "customer_retention_priorities.csv",

            "p1_retention_queue":
                "p1_high_risk_high_value_customers.csv",

            "priority_summary":
                "retention_priority_summary.csv",
        },
    }

    if not plan_summary.empty:
        summary["outputs"][
            "plan_summary"
        ] = "retention_priority_by_plan.csv"

    if not contract_summary.empty:
        summary["outputs"][
            "contract_summary"
        ] = "retention_priority_by_contract.csv"

    if not value_segment_summary.empty:
        summary["outputs"][
            "existing_value_segment_summary"
        ] = (
            "retention_priority_by_existing_value_segment.csv"
        )

    # --------------------------------------------------------
    # Save JSON summary
    # --------------------------------------------------------

    with open(
        output_dir
        / "customer_prioritization_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            default=_json_safe,
        )

    return summary