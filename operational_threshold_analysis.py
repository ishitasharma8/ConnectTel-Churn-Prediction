from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ============================================================
# CONNECTTEL
# OPERATIONAL THRESHOLD / RETENTION CAPACITY ANALYSIS
# ============================================================
#
# Business problem:
#
# A classification threshold cannot be selected only because it
# gives a good ML metric.
#
# ConnectTel also needs to understand:
#
# - how many customers will be contacted
# - what percentage of the scored base that represents
# - how many actual churners are captured
# - how many non-churners are unnecessarily contacted
# - precision / recall at each operational workload
# - ARPU exposure represented by targeted customers
#
# IMPORTANT:
#
# No retention-team capacity is invented.
#
# Every actual probability cutoff from the scoring file is
# evaluated.
#
# This creates a business decision table from which a real
# retention capacity can later be selected.
# ============================================================


CUSTOMER_ID_COLUMN = "customer_id"
TARGET_COLUMN = "is_churn"
PROBABILITY_COLUMN = "churn_probability"
ARPU_COLUMN = "arpu"

EXISTING_MODEL_THRESHOLD = 0.29766


# ============================================================
# Utility
# ============================================================


def _json_safe(value: Any) -> Any:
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


def normalize_churn_target(
    series: pd.Series,
) -> pd.Series:
    """
    Convert the real is_churn target into 0 / 1.
    """

    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)

    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(
            series,
            errors="coerce",
        )

        unique_values = set(
            numeric
            .dropna()
            .astype(float)
            .unique()
            .tolist()
        )

        if unique_values.issubset(
            {0.0, 1.0}
        ):
            return numeric.astype("Int64")

    normalized = (
        series
        .astype("string")
        .str.strip()
        .str.lower()
    )

    mapping = {
        "1": 1,
        "0": 0,
        "yes": 1,
        "no": 0,
        "y": 1,
        "n": 0,
        "true": 1,
        "false": 0,
        "churn": 1,
        "churned": 1,
        "left": 1,
        "stay": 0,
        "stayed": 0,
        "retained": 0,
        "active": 0,
    }

    converted = normalized.map(
        mapping
    )

    unknown_values = sorted(
        normalized[
            converted.isna()
            & normalized.notna()
        ]
        .dropna()
        .unique()
        .tolist()
    )

    if unknown_values:
        raise ValueError(
            "Unable to interpret values in "
            f"'{TARGET_COLUMN}'. "
            f"Unknown values: {unknown_values}"
        )

    return converted.astype("Int64")


# ============================================================
# Validation
# ============================================================


def validate_scoring_data(
    scoring_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Validate held-out customer-scoring data.
    """

    if scoring_df.empty:
        raise ValueError(
            "Customer scoring dataset is empty."
        )

    result = scoring_df.copy()

    result.columns = [
        str(column).strip()
        for column in result.columns
    ]

    required = {
        CUSTOMER_ID_COLUMN,
        PROBABILITY_COLUMN,
    }

    missing = required.difference(
        result.columns
    )

    if missing:
        raise KeyError(
            "Required scoring columns are missing: "
            f"{sorted(missing)}"
        )

    result[
        PROBABILITY_COLUMN
    ] = pd.to_numeric(
        result[PROBABILITY_COLUMN],
        errors="coerce",
    )

    if (
        result[
            PROBABILITY_COLUMN
        ]
        .isna()
        .any()
    ):
        raise ValueError(
            "churn_probability contains missing "
            "or non-numeric values."
        )

    invalid_probability = (
        (
            result[
                PROBABILITY_COLUMN
            ] < 0
        )
        |
        (
            result[
                PROBABILITY_COLUMN
            ] > 1
        )
    )

    if invalid_probability.any():
        raise ValueError(
            "churn_probability must be between 0 and 1."
        )

    if (
        result[
            CUSTOMER_ID_COLUMN
        ]
        .duplicated()
        .any()
    ):
        raise ValueError(
            "Duplicate customer_id values exist in "
            "heldout_customer_churn_scores.csv."
        )

    return result


def validate_raw_data(
    raw_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Validate the original ConnectTel dataset.
    """

    if raw_df.empty:
        raise ValueError(
            "telecom_churn.csv is empty."
        )

    result = raw_df.copy()

    result.columns = [
        str(column).strip()
        for column in result.columns
    ]

    required = {
        CUSTOMER_ID_COLUMN,
        TARGET_COLUMN,
    }

    missing = required.difference(
        result.columns
    )

    if missing:
        raise KeyError(
            "Required raw-data columns are missing: "
            f"{sorted(missing)}"
        )

    result[
        "_churn_binary"
    ] = normalize_churn_target(
        result[TARGET_COLUMN]
    )

    return result


# ============================================================
# Merge predictions with true held-out outcomes
# ============================================================


def merge_scoring_with_actuals(
    scoring_df: pd.DataFrame,
    raw_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Join predictions to actual churn outcomes using customer_id.

    customer_id is used only as a join/reporting key.
    It is not treated as a model feature.
    """

    actual_columns = [
        CUSTOMER_ID_COLUMN,
        "_churn_binary",
    ]

    if ARPU_COLUMN in raw_df.columns:
        actual_columns.append(
            ARPU_COLUMN
        )

    actual_df = raw_df[
        actual_columns
    ].copy()

    # Avoid duplicate ARPU fields if scoring file already contains it.
    if (
        ARPU_COLUMN in scoring_df.columns
        and ARPU_COLUMN in actual_df.columns
    ):
        actual_df = actual_df.drop(
            columns=[
                ARPU_COLUMN
            ]
        )

    merged = scoring_df.merge(
        actual_df,
        on=CUSTOMER_ID_COLUMN,
        how="left",
        validate="one_to_one",
    )

    missing_actuals = int(
        merged[
            "_churn_binary"
        ]
        .isna()
        .sum()
    )

    if missing_actuals > 0:
        raise ValueError(
            f"{missing_actuals} scored customers could not "
            "be matched to telecom_churn.csv using customer_id."
        )

    merged[
        "_churn_binary"
    ] = (
        merged[
            "_churn_binary"
        ]
        .astype(int)
    )

    if ARPU_COLUMN in merged.columns:
        merged[
            ARPU_COLUMN
        ] = pd.to_numeric(
            merged[ARPU_COLUMN],
            errors="coerce",
        )

    return merged


# ============================================================
# Classification metrics
# ============================================================


def calculate_threshold_metrics(
    df: pd.DataFrame,
    threshold: float,
) -> dict[str, Any]:
    """
    Calculate operational and ML metrics for one threshold.
    """

    prediction = (
        df[
            PROBABILITY_COLUMN
        ]
        >= threshold
    ).astype(int)

    actual = df[
        "_churn_binary"
    ]

    tp = int(
        (
            (prediction == 1)
            & (actual == 1)
        ).sum()
    )

    fp = int(
        (
            (prediction == 1)
            & (actual == 0)
        ).sum()
    )

    tn = int(
        (
            (prediction == 0)
            & (actual == 0)
        ).sum()
    )

    fn = int(
        (
            (prediction == 0)
            & (actual == 1)
        ).sum()
    )

    targeted_customers = int(
        prediction.sum()
    )

    total_customers = len(df)

    total_actual_churners = int(
        actual.sum()
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else np.nan
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else np.nan
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    f1 = (
        2
        * precision
        * recall
        / (precision + recall)
        if (
            not pd.isna(precision)
            and not pd.isna(recall)
            and (precision + recall) > 0
        )
        else np.nan
    )

    contact_rate = (
        targeted_customers
        / total_customers
        if total_customers > 0
        else np.nan
    )

    churn_capture_rate = (
        tp
        / total_actual_churners
        if total_actual_churners > 0
        else np.nan
    )

    false_contact_rate = (
        fp
        / targeted_customers
        if targeted_customers > 0
        else np.nan
    )

    selected = df.loc[
        prediction == 1
    ]

    average_probability = (
        float(
            selected[
                PROBABILITY_COLUMN
            ].mean()
        )
        if not selected.empty
        else np.nan
    )

    total_targeted_arpu = np.nan
    average_targeted_arpu = np.nan

    if ARPU_COLUMN in df.columns:
        targeted_arpu = pd.to_numeric(
            selected[
                ARPU_COLUMN
            ],
            errors="coerce",
        )

        if targeted_arpu.notna().any():
            total_targeted_arpu = float(
                targeted_arpu.sum()
            )

            average_targeted_arpu = float(
                targeted_arpu.mean()
            )

    return {
        "threshold":
            float(threshold),

        "total_scored_customers":
            int(total_customers),

        "targeted_customers":
            targeted_customers,

        "contact_rate":
            _json_safe(
                contact_rate
            ),

        "actual_churners":
            total_actual_churners,

        "true_positives":
            tp,

        "false_positives":
            fp,

        "true_negatives":
            tn,

        "false_negatives":
            fn,

        "precision":
            _json_safe(
                precision
            ),

        "recall":
            _json_safe(
                recall
            ),

        "specificity":
            _json_safe(
                specificity
            ),

        "f1":
            _json_safe(
                f1
            ),

        "churn_capture_rate":
            _json_safe(
                churn_capture_rate
            ),

        "false_contact_rate":
            _json_safe(
                false_contact_rate
            ),

        "average_targeted_churn_probability":
            _json_safe(
                average_probability
            ),

        "total_targeted_arpu":
            _json_safe(
                total_targeted_arpu
            ),

        "average_targeted_arpu":
            _json_safe(
                average_targeted_arpu
            ),
    }


# ============================================================
# All real thresholds
# ============================================================


def build_threshold_decision_table(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Evaluate every unique probability threshold present in
    the held-out scored customer population.

    This avoids arbitrary threshold generation.
    """

    thresholds = (
        df[
            PROBABILITY_COLUMN
        ]
        .dropna()
        .astype(float)
        .unique()
    )

    thresholds = np.sort(
        thresholds
    )[::-1]

    rows = []

    for threshold in thresholds:
        rows.append(
            calculate_threshold_metrics(
                df,
                float(threshold),
            )
        )

    result = pd.DataFrame(
        rows
    )

    if result.empty:
        raise ValueError(
            "No threshold results could be generated."
        )

    result = (
        result.sort_values(
            by=[
                "targeted_customers",
                "threshold",
            ],
            ascending=[
                True,
                False,
            ],
        )
        .reset_index(
            drop=True
        )
    )

    return result


# ============================================================
# Existing threshold evaluation
# ============================================================


def evaluate_existing_threshold(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Evaluate the project's existing Stage 8 threshold exactly.
    """

    metrics = (
        calculate_threshold_metrics(
            df,
            EXISTING_MODEL_THRESHOLD,
        )
    )

    return pd.DataFrame(
        [metrics]
    )


# ============================================================
# Capacity lookup table
# ============================================================


def build_capacity_lookup(
    threshold_table: pd.DataFrame,
) -> pd.DataFrame:
    """
    Produce one row for every achievable contact count.

    If multiple probability thresholds produce the same number
    of targeted customers, the highest threshold is retained.

    This allows the retention team to say:

        "We can contact 500 customers"

    and find the nearest operational threshold without retraining.
    """

    if threshold_table.empty:
        return pd.DataFrame()

    result = (
        threshold_table
        .sort_values(
            by=[
                "targeted_customers",
                "threshold",
            ],
            ascending=[
                True,
                False,
            ],
        )
        .drop_duplicates(
            subset=[
                "targeted_customers"
            ],
            keep="first",
        )
        .reset_index(
            drop=True
        )
    )

    result[
        "capacity_rank"
    ] = np.arange(
        1,
        len(result) + 1,
    )

    return result


# ============================================================
# Useful operating points
# ============================================================


def build_operating_point_summary(
    threshold_table: pd.DataFrame,
) -> pd.DataFrame:
    """
    Select operating points using objective rules derived only
    from actual evaluation results.

    Included:

    - maximum F1
    - maximum precision
    - maximum recall
    - existing Stage 8 threshold nearest row
    """

    if threshold_table.empty:
        return pd.DataFrame()

    rows = []

    valid_f1 = threshold_table[
        threshold_table[
            "f1"
        ].notna()
    ]

    if not valid_f1.empty:
        best_f1_index = (
            valid_f1[
                "f1"
            ]
            .idxmax()
        )

        row = threshold_table.loc[
            best_f1_index
        ].to_dict()

        row[
            "operating_point"
        ] = "Maximum F1"

        rows.append(
            row
        )

    valid_precision = (
        threshold_table[
            threshold_table[
                "precision"
            ].notna()
            & (
                threshold_table[
                    "targeted_customers"
                ] > 0
            )
        ]
    )

    if not valid_precision.empty:
        max_precision = (
            valid_precision[
                "precision"
            ].max()
        )

        precision_candidates = (
            valid_precision.loc[
                valid_precision[
                    "precision"
                ]
                == max_precision
            ]
        )

        precision_row = (
            precision_candidates
            .sort_values(
                by=[
                    "recall",
                    "targeted_customers",
                ],
                ascending=[
                    False,
                    True,
                ],
            )
            .iloc[0]
            .to_dict()
        )

        precision_row[
            "operating_point"
        ] = "Maximum Precision"

        rows.append(
            precision_row
        )

    valid_recall = threshold_table[
        threshold_table[
            "recall"
        ].notna()
    ]

    if not valid_recall.empty:
        max_recall = (
            valid_recall[
                "recall"
            ].max()
        )

        recall_candidates = (
            valid_recall.loc[
                valid_recall[
                    "recall"
                ]
                == max_recall
            ]
        )

        recall_row = (
            recall_candidates
            .sort_values(
                by=[
                    "precision",
                    "targeted_customers",
                ],
                ascending=[
                    False,
                    True,
                ],
            )
            .iloc[0]
            .to_dict()
        )

        recall_row[
            "operating_point"
        ] = "Maximum Recall"

        rows.append(
            recall_row
        )

    existing_row = (
        calculate_existing_threshold_row(
            threshold_table
        )
    )

    if existing_row is not None:
        existing_row[
            "operating_point"
        ] = (
            "Nearest observed threshold to "
            "existing Stage 8 threshold"
        )

        rows.append(
            existing_row
        )

    result = pd.DataFrame(
        rows
    )

    if result.empty:
        return result

    preferred_order = [
        "operating_point"
    ] + [
        column
        for column
        in result.columns
        if column
        != "operating_point"
    ]

    return result[
        preferred_order
    ]


def calculate_existing_threshold_row(
    threshold_table: pd.DataFrame,
) -> dict[str, Any] | None:
    """
    Find the actual scored threshold closest to 0.29766.
    """

    if threshold_table.empty:
        return None

    difference = (
        threshold_table[
            "threshold"
        ]
        - EXISTING_MODEL_THRESHOLD
    ).abs()

    index = difference.idxmin()

    return (
        threshold_table.loc[
            index
        ]
        .to_dict()
    )


# ============================================================
# Retention queue for existing threshold
# ============================================================


def build_existing_threshold_queue(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Export customers currently selected by the existing
    0.29766 model threshold.
    """

    selected = df.loc[
        df[
            PROBABILITY_COLUMN
        ]
        >= EXISTING_MODEL_THRESHOLD
    ].copy()

    if selected.empty:
        return selected

    selected = (
        selected.sort_values(
            by=[
                PROBABILITY_COLUMN,
                CUSTOMER_ID_COLUMN,
            ],
            ascending=[
                False,
                True,
            ],
            kind="mergesort",
        )
        .reset_index(
            drop=True
        )
    )

    selected[
        "retention_contact_rank"
    ] = np.arange(
        1,
        len(selected) + 1,
    )

    selected[
        "actual_outcome"
    ] = np.where(
        selected[
            "_churn_binary"
        ]
        == 1,
        "Actual Churner",
        "Actual Non-Churner",
    )

    return selected


# ============================================================
# Main analysis
# ============================================================


def run_operational_threshold_analysis(
    scoring_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    output_dir: str | Path,
) -> dict[str, Any]:

    output_dir = Path(
        output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Validate data
    # --------------------------------------------------------

    scoring_df = (
        validate_scoring_data(
            scoring_df
        )
    )

    raw_df = (
        validate_raw_data(
            raw_df
        )
    )

    # --------------------------------------------------------
    # Join true outcomes
    # --------------------------------------------------------

    evaluation_df = (
        merge_scoring_with_actuals(
            scoring_df,
            raw_df,
        )
    )

    # --------------------------------------------------------
    # Evaluate every real threshold
    # --------------------------------------------------------

    threshold_table = (
        build_threshold_decision_table(
            evaluation_df
        )
    )

    # --------------------------------------------------------
    # Existing Stage 8 threshold
    # --------------------------------------------------------

    existing_threshold = (
        evaluate_existing_threshold(
            evaluation_df
        )
    )

    # --------------------------------------------------------
    # Capacity lookup
    # --------------------------------------------------------

    capacity_lookup = (
        build_capacity_lookup(
            threshold_table
        )
    )

    # --------------------------------------------------------
    # Important operating points
    # --------------------------------------------------------

    operating_points = (
        build_operating_point_summary(
            threshold_table
        )
    )

    # --------------------------------------------------------
    # Current threshold queue
    # --------------------------------------------------------

    current_queue = (
        build_existing_threshold_queue(
            evaluation_df
        )
    )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    threshold_table.to_csv(
        output_dir
        / "all_operational_thresholds.csv",
        index=False,
    )

    capacity_lookup.to_csv(
        output_dir
        / "retention_capacity_lookup.csv",
        index=False,
    )

    existing_threshold.to_csv(
        output_dir
        / "existing_threshold_performance.csv",
        index=False,
    )

    operating_points.to_csv(
        output_dir
        / "recommended_operating_points.csv",
        index=False,
    )

    current_queue.to_csv(
        output_dir
        / "existing_threshold_retention_queue.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    existing_metrics = (
        existing_threshold
        .iloc[0]
        .to_dict()
    )

    summary = {
        "analysis":
            "ConnectTel Operational Threshold and "
            "Retention Capacity Analysis",

        "total_scored_customers":
            int(
                len(evaluation_df)
            ),

        "total_actual_churners":
            int(
                evaluation_df[
                    "_churn_binary"
                ].sum()
            ),

        "existing_model_threshold":
            EXISTING_MODEL_THRESHOLD,

        "existing_threshold_performance": {
            key:
                _json_safe(value)
            for key, value
            in existing_metrics.items()
        },

        "methodology": {
            "threshold_generation":
                (
                    "Every unique churn_probability "
                    "observed in the held-out scoring data"
                ),

            "capacity_policy":
                (
                    "No retention capacity was assumed. "
                    "The capacity lookup maps actual target "
                    "counts to achievable probability thresholds."
                ),

            "selection_goal":
                (
                    "Allow ConnectTel to choose a probability "
                    "threshold based on retention-team capacity "
                    "while observing precision, recall, false "
                    "contacts and ARPU exposure."
                ),
        },

        "outputs": {
            "all_thresholds":
                "all_operational_thresholds.csv",

            "capacity_lookup":
                "retention_capacity_lookup.csv",

            "existing_threshold":
                "existing_threshold_performance.csv",

            "operating_points":
                "recommended_operating_points.csv",

            "existing_threshold_queue":
                "existing_threshold_retention_queue.csv",
        },
    }

    with open(
        output_dir
        / "operational_threshold_summary.json",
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