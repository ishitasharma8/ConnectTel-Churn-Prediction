from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ============================================================
# CONNECTTEL
# SEGMENT-LEVEL CHURN DRIVER ANALYSIS
# ============================================================

TARGET_COLUMN = "is_churn"
ID_COLUMN = "customer_id"

# ============================================================
# Business segment keywords
# ============================================================

SEGMENT_KEYWORDS = (
    "plan",
    "plan_type",
    "contract",
    "contract_type",
    "region",
    "circle",
    "state",
    "zone",
    "segment",
    "value",
    "tier",
    "tenure_bucket",
    "age_group",
    "customer_type",
)


# ============================================================
# Columns that should not be interpreted as churn drivers
# ============================================================

EXCLUDED_DRIVER_KEYWORDS = (
    "id",
    "identifier",
)


# ============================================================
# Utility
# ============================================================


def normalize_column_name(
    column: str,
) -> str:
    return (
        str(column)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
    )


def json_safe(
    value: Any,
) -> Any:

    if value is None:
        return None

    if isinstance(
        value,
        (np.integer,),
    ):
        return int(value)

    if isinstance(
        value,
        (np.floating,),
    ):
        if np.isnan(value):
            return None

        return float(value)

    if isinstance(
        value,
        np.ndarray,
    ):
        return value.tolist()

    if pd.isna(value):
        return None

    return value


# ============================================================
# Target normalization
# ============================================================


def normalize_churn_target(
    series: pd.Series,
) -> pd.Series:
    """
    Convert is_churn into binary 0/1 without guessing.
    """

    if pd.api.types.is_bool_dtype(
        series
    ):
        return series.astype(int)

    if pd.api.types.is_numeric_dtype(
        series
    ):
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
            return numeric.astype(
                "Int64"
            )

    normalized = (
        series.astype("string")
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

    unknown = sorted(
        normalized[
            converted.isna()
            & normalized.notna()
        ]
        .dropna()
        .unique()
        .tolist()
    )

    if unknown:
        raise ValueError(
            f"Unable to interpret values in "
            f"'{TARGET_COLUMN}': {unknown}"
        )

    return converted.astype(
        "Int64"
    )


# ============================================================
# Dataset validation
# ============================================================


def validate_dataset(
    df: pd.DataFrame,
) -> pd.DataFrame:

    if df.empty:
        raise ValueError(
            "telecom_churn.csv is empty."
        )

    result = df.copy()

    result.columns = [
        str(column).strip()
        for column in result.columns
    ]

    required = {
        TARGET_COLUMN,
        ID_COLUMN,
    }

    missing = required.difference(
        result.columns
    )

    if missing:
        raise KeyError(
            "Required ConnectTel columns "
            f"missing: {sorted(missing)}"
        )

    result["_churn_binary"] = (
        normalize_churn_target(
            result[TARGET_COLUMN]
        )
    )

    if (
        result["_churn_binary"]
        .isna()
        .any()
    ):
        raise ValueError(
            "is_churn contains missing values."
        )

    return result


# ============================================================
# Detect real segment columns
# ============================================================


def detect_segment_columns(
    df: pd.DataFrame,
) -> list[str]:
    """
    Select actual dataset columns that represent useful
    business segments.

    No new segment columns are invented.
    """

    detected: list[str] = []

    for column in df.columns:

        if column in {
            ID_COLUMN,
            TARGET_COLUMN,
            "_churn_binary",
        }:
            continue

        normalized = (
            normalize_column_name(
                column
            )
        )

        unique_count = (
            df[column]
            .nunique(
                dropna=True
            )
        )

        keyword_match = any(
            keyword in normalized
            for keyword
            in SEGMENT_KEYWORDS
        )

        is_categorical = (
            pd.api.types
            .is_object_dtype(
                df[column]
            )
            or
            pd.api.types
            .is_string_dtype(
                df[column]
            )
            or
            isinstance(
                df[column].dtype,
                pd.CategoricalDtype,
            )
        )

        # Avoid huge/free-text categories.
        reasonable_cardinality = (
            2 <= unique_count <= 40
        )

        if (
            keyword_match
            and reasonable_cardinality
        ):
            detected.append(
                column
            )

        elif (
            is_categorical
            and reasonable_cardinality
        ):
            detected.append(
                column
            )

    # Preserve order while removing duplicates.
    detected = list(
        dict.fromkeys(
            detected
        )
    )

    return detected


# ============================================================
# Detect numeric driver candidates
# ============================================================


def detect_numeric_driver_columns(
    df: pd.DataFrame,
) -> list[str]:

    numeric_columns = (
        df.select_dtypes(
            include=[
                np.number
            ]
        )
        .columns
        .tolist()
    )

    excluded_exact = {
        TARGET_COLUMN,
        ID_COLUMN,
        "_churn_binary",
    }

    selected: list[str] = []

    for column in numeric_columns:

        if column in excluded_exact:
            continue

        normalized = (
            normalize_column_name(
                column
            )
        )

        if any(
            keyword == normalized
            or normalized.endswith(
                f"_{keyword}"
            )
            for keyword
            in EXCLUDED_DRIVER_KEYWORDS
        ):
            continue

        # Constant fields cannot explain churn.
        if (
            df[column]
            .nunique(
                dropna=True
            )
            <= 1
        ):
            continue

        selected.append(
            column
        )

    return selected


# ============================================================
# Overall segment churn rate
# ============================================================


def build_segment_churn_summary(
    df: pd.DataFrame,
    segment_columns: list[str],
) -> pd.DataFrame:

    rows: list[
        dict[str, Any]
    ] = []

    overall_churn_rate = float(
        df["_churn_binary"].mean()
    )

    for segment_column in (
        segment_columns
    ):

        temp = df[
            [
                segment_column,
                "_churn_binary",
            ]
        ].copy()

        temp[
            segment_column
        ] = (
            temp[
                segment_column
            ]
            .astype("string")
            .fillna("Missing")
        )

        grouped = (
            temp
            .groupby(
                segment_column,
                dropna=False,
            )
            .agg(
                customers=(
                    "_churn_binary",
                    "size",
                ),
                churners=(
                    "_churn_binary",
                    "sum",
                ),
            )
            .reset_index()
        )

        grouped[
            "churn_rate"
        ] = (
            grouped["churners"]
            / grouped["customers"]
        )

        grouped[
            "churn_lift_vs_overall"
        ] = np.where(
            overall_churn_rate > 0,
            grouped["churn_rate"]
            / overall_churn_rate,
            np.nan,
        )

        for _, row in (
            grouped.iterrows()
        ):

            rows.append(
                {
                    "segment_column":
                        segment_column,

                    "segment_value":
                        row[
                            segment_column
                        ],

                    "customers":
                        int(
                            row[
                                "customers"
                            ]
                        ),

                    "churners":
                        int(
                            row[
                                "churners"
                            ]
                        ),

                    "churn_rate":
                        float(
                            row[
                                "churn_rate"
                            ]
                        ),

                    "overall_churn_rate":
                        overall_churn_rate,

                    "churn_lift_vs_overall":
                        json_safe(
                            row[
                                "churn_lift_vs_overall"
                            ]
                        ),
                }
            )

    result = pd.DataFrame(
        rows
    )

    if not result.empty:

        result = (
            result.sort_values(
                by=[
                    "churn_rate",
                    "customers",
                ],
                ascending=[
                    False,
                    False,
                ],
            )
            .reset_index(
                drop=True
            )
        )

    return result


# ============================================================
# Effect size
# ============================================================


def calculate_standardized_effect(
    churn_values: pd.Series,
    stay_values: pd.Series,
) -> float:
    """
    Standardized mean difference.

    Positive:
        churners have higher values.

    Negative:
        churners have lower values.

    Absolute magnitude:
        strength of separation.

    This is descriptive association, not causal proof.
    """

    churn_values = pd.to_numeric(
        churn_values,
        errors="coerce",
    ).dropna()

    stay_values = pd.to_numeric(
        stay_values,
        errors="coerce",
    ).dropna()

    if (
        len(churn_values) < 2
        or len(stay_values) < 2
    ):
        return np.nan

    churn_mean = float(
        churn_values.mean()
    )

    stay_mean = float(
        stay_values.mean()
    )

    churn_var = float(
        churn_values.var(
            ddof=1
        )
    )

    stay_var = float(
        stay_values.var(
            ddof=1
        )
    )

    pooled_variance = (
        (
            (len(churn_values) - 1)
            * churn_var
        )
        +
        (
            (len(stay_values) - 1)
            * stay_var
        )
    ) / (
        len(churn_values)
        + len(stay_values)
        - 2
    )

    if (
        pooled_variance <= 0
        or np.isnan(
            pooled_variance
        )
    ):
        return np.nan

    pooled_std = np.sqrt(
        pooled_variance
    )

    if pooled_std == 0:
        return np.nan

    return (
        churn_mean - stay_mean
    ) / pooled_std


# ============================================================
# Segment driver analysis
# ============================================================


def build_segment_driver_analysis(
    df: pd.DataFrame,
    segment_columns: list[str],
    driver_columns: list[str],
) -> pd.DataFrame:

    rows: list[
        dict[str, Any]
    ] = []

    for segment_column in (
        segment_columns
    ):

        segment_values = (
            df[segment_column]
            .astype("string")
            .fillna("Missing")
            .unique()
            .tolist()
        )

        for segment_value in (
            segment_values
        ):

            original_segment = (
                df[segment_column]
                .astype("string")
                .fillna("Missing")
            )

            segment_df = df.loc[
                original_segment
                == segment_value
            ].copy()

            customer_count = len(
                segment_df
            )

            churn_count = int(
                (
                    segment_df[
                        "_churn_binary"
                    ]
                    == 1
                ).sum()
            )

            stay_count = int(
                (
                    segment_df[
                        "_churn_binary"
                    ]
                    == 0
                ).sum()
            )

            if (
                churn_count < 2
                or stay_count < 2
            ):
                continue

            segment_churn_rate = (
                churn_count
                / customer_count
            )

            for feature in (
                driver_columns
            ):

                churn_values = (
                    segment_df.loc[
                        segment_df[
                            "_churn_binary"
                        ]
                        == 1,
                        feature,
                    ]
                )

                stay_values = (
                    segment_df.loc[
                        segment_df[
                            "_churn_binary"
                        ]
                        == 0,
                        feature,
                    ]
                )

                churn_numeric = (
                    pd.to_numeric(
                        churn_values,
                        errors="coerce",
                    )
                    .dropna()
                )

                stay_numeric = (
                    pd.to_numeric(
                        stay_values,
                        errors="coerce",
                    )
                    .dropna()
                )

                if (
                    churn_numeric.empty
                    or stay_numeric.empty
                ):
                    continue

                effect = (
                    calculate_standardized_effect(
                        churn_numeric,
                        stay_numeric,
                    )
                )

                churn_mean = float(
                    churn_numeric.mean()
                )

                stay_mean = float(
                    stay_numeric.mean()
                )

                churn_median = float(
                    churn_numeric.median()
                )

                stay_median = float(
                    stay_numeric.median()
                )

                difference = (
                    churn_mean
                    - stay_mean
                )

                if np.isnan(
                    effect
                ):
                    continue

                direction = (
                    "Higher among churners"
                    if effect > 0
                    else
                    "Lower among churners"
                )

                rows.append(
                    {
                        "segment_column":
                            segment_column,

                        "segment_value":
                            segment_value,

                        "segment_customers":
                            customer_count,

                        "segment_churners":
                            churn_count,

                        "segment_non_churners":
                            stay_count,

                        "segment_churn_rate":
                            segment_churn_rate,

                        "feature":
                            feature,

                        "churner_mean":
                            churn_mean,

                        "non_churner_mean":
                            stay_mean,

                        "mean_difference":
                            difference,

                        "churner_median":
                            churn_median,

                        "non_churner_median":
                            stay_median,

                        "standardized_effect":
                            effect,

                        "absolute_effect":
                            abs(
                                effect
                            ),

                        "direction":
                            direction,
                    }
                )

    result = pd.DataFrame(
        rows
    )

    if result.empty:
        return result

    result[
        "driver_rank"
    ] = (
        result.groupby(
            [
                "segment_column",
                "segment_value",
            ]
        )[
            "absolute_effect"
        ]
        .rank(
            method="first",
            ascending=False,
        )
        .astype(int)
    )

    result = (
        result.sort_values(
            by=[
                "segment_column",
                "segment_value",
                "driver_rank",
                "feature",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    return result


# ============================================================
# Top driver output
# ============================================================


def build_top_segment_drivers(
    driver_df: pd.DataFrame,
    top_n: int = 5,
) -> pd.DataFrame:

    if driver_df.empty:
        return pd.DataFrame()

    top = (
        driver_df.loc[
            driver_df[
                "driver_rank"
            ]
            <= top_n
        ]
        .copy()
    )

    return (
        top.sort_values(
            [
                "segment_column",
                "segment_value",
                "driver_rank",
            ]
        )
        .reset_index(
            drop=True
        )
    )


# ============================================================
# Driver strength labels
# ============================================================


def add_driver_strength(
    df: pd.DataFrame,
) -> pd.DataFrame:

    if df.empty:
        return df

    result = df.copy()

    absolute_effect = (
        result[
            "absolute_effect"
        ]
    )

    result[
        "driver_strength"
    ] = np.select(
        [
            absolute_effect >= 0.8,
            absolute_effect >= 0.5,
            absolute_effect >= 0.2,
        ],
        [
            "Large separation",
            "Moderate separation",
            "Small separation",
        ],
        default="Very small separation",
    )

    return result


# ============================================================
# Business-domain classification
# ============================================================


DOMAIN_KEYWORDS = {
    "Usage Behaviour": (
        "usage",
        "data",
        "voice",
        "sms",
        "minute",
    ),

    "Billing & Payment": (
        "bill",
        "charge",
        "payment",
        "balance",
        "due",
    ),

    "Service / QoS": (
        "network",
        "speed",
        "drop",
        "outage",
        "qos",
        "latency",
    ),

    "Complaint / Service": (
        "complaint",
        "resolution",
        "service_interaction",
    ),

    "Engagement": (
        "engagement",
        "login",
        "offer",
        "campaign",
    ),

    "Customer Value": (
        "arpu",
        "revenue",
        "clv",
        "value",
    ),

    "Tenure / Lifecycle": (
        "tenure",
        "loyalty",
    ),

    "Competitor": (
        "competitor",
    ),
}


def classify_business_domain(
    feature: str,
) -> str:

    normalized = (
        normalize_column_name(
            feature
        )
    )

    for (
        domain,
        keywords,
    ) in DOMAIN_KEYWORDS.items():

        if any(
            keyword in normalized
            for keyword
            in keywords
        ):
            return domain

    return "Other"


def add_business_domain(
    df: pd.DataFrame,
) -> pd.DataFrame:

    if df.empty:
        return df

    result = df.copy()

    result[
        "business_domain"
    ] = (
        result[
            "feature"
        ]
        .apply(
            classify_business_domain
        )
    )

    return result


# ============================================================
# Business summary
# ============================================================


def build_business_domain_summary(
    top_drivers: pd.DataFrame,
) -> pd.DataFrame:

    if top_drivers.empty:
        return pd.DataFrame()

    summary = (
        top_drivers
        .groupby(
            [
                "segment_column",
                "segment_value",
                "business_domain",
            ],
            dropna=False,
        )
        .agg(
            driver_count=(
                "feature",
                "count",
            ),
            average_absolute_effect=(
                "absolute_effect",
                "mean",
            ),
            strongest_effect=(
                "absolute_effect",
                "max",
            ),
        )
        .reset_index()
    )

    summary[
        "domain_rank"
    ] = (
        summary.groupby(
            [
                "segment_column",
                "segment_value",
            ]
        )[
            "average_absolute_effect"
        ]
        .rank(
            method="first",
            ascending=False,
        )
        .astype(int)
    )

    return (
        summary.sort_values(
            [
                "segment_column",
                "segment_value",
                "domain_rank",
            ]
        )
        .reset_index(
            drop=True
        )
    )


# ============================================================
# Main runner
# ============================================================


def run_segment_churn_driver_analysis(
    df: pd.DataFrame,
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
    # Validate dataset
    # --------------------------------------------------------

    df = validate_dataset(
        df
    )

    # --------------------------------------------------------
    # Detect actual segments
    # --------------------------------------------------------

    segment_columns = (
        detect_segment_columns(
            df
        )
    )

    if not segment_columns:
        raise ValueError(
            "No suitable real segment columns "
            "were detected in telecom_churn.csv."
        )

    # --------------------------------------------------------
    # Detect numeric drivers
    # --------------------------------------------------------

    driver_columns = (
        detect_numeric_driver_columns(
            df
        )
    )

    if not driver_columns:
        raise ValueError(
            "No suitable numeric driver columns "
            "were detected."
        )

    # --------------------------------------------------------
    # Segment churn rates
    # --------------------------------------------------------

    segment_summary = (
        build_segment_churn_summary(
            df,
            segment_columns,
        )
    )

    # --------------------------------------------------------
    # Driver comparison
    # --------------------------------------------------------

    driver_analysis = (
        build_segment_driver_analysis(
            df,
            segment_columns,
            driver_columns,
        )
    )

    driver_analysis = (
        add_driver_strength(
            driver_analysis
        )
    )

    driver_analysis = (
        add_business_domain(
            driver_analysis
        )
    )

    # --------------------------------------------------------
    # Top 5 drivers per segment
    # --------------------------------------------------------

    top_drivers = (
        build_top_segment_drivers(
            driver_analysis,
            top_n=5,
        )
    )

    # --------------------------------------------------------
    # Business-domain summary
    # --------------------------------------------------------

    domain_summary = (
        build_business_domain_summary(
            top_drivers
        )
    )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    segment_summary.to_csv(
        output_dir
        / "segment_churn_rates.csv",
        index=False,
    )

    driver_analysis.to_csv(
        output_dir
        / "all_segment_churn_drivers.csv",
        index=False,
    )

    top_drivers.to_csv(
        output_dir
        / "top_segment_churn_drivers.csv",
        index=False,
    )

    domain_summary.to_csv(
        output_dir
        / "segment_business_driver_summary.csv",
        index=False,
    )

    detected_segments = pd.DataFrame(
        {
            "segment_column":
                segment_columns
        }
    )

    detected_segments.to_csv(
        output_dir
        / "detected_segment_columns.csv",
        index=False,
    )

    detected_drivers = pd.DataFrame(
        {
            "driver_column":
                driver_columns
        }
    )

    detected_drivers.to_csv(
        output_dir
        / "detected_driver_columns.csv",
        index=False,
    )

    # --------------------------------------------------------
    # JSON summary
    # --------------------------------------------------------

    summary = {
        "analysis":
            "ConnectTel Segment-Level Churn Driver Analysis",

        "total_customers":
            int(
                len(df)
            ),

        "overall_churn_rate":
            float(
                df[
                    "_churn_binary"
                ].mean()
            ),

        "segment_columns_detected":
            segment_columns,

        "numeric_driver_columns_detected":
            driver_columns,

        "methodology": {
            "segment_churn_measure":
                "Observed churn rate",

            "driver_measure":
                (
                    "Standardized mean difference "
                    "between churners and "
                    "non-churners within each segment"
                ),

            "ranking":
                (
                    "Absolute standardized effect "
                    "descending"
                ),

            "interpretation_warning":
                (
                    "Driver analysis identifies "
                    "association/separation and "
                    "must not be interpreted as "
                    "proof of causation."
                ),
        },

        "outputs": {
            "segment_churn_rates":
                "segment_churn_rates.csv",

            "all_segment_drivers":
                "all_segment_churn_drivers.csv",

            "top_segment_drivers":
                "top_segment_churn_drivers.csv",

            "business_driver_summary":
                "segment_business_driver_summary.csv",

            "detected_segments":
                "detected_segment_columns.csv",

            "detected_drivers":
                "detected_driver_columns.csv",
        },
    }

    with open(
        output_dir
        / "segment_churn_driver_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            default=json_safe,
        )

    return summary