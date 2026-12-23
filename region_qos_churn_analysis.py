from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


TARGET_COLUMN = "is_churn"
ID_COLUMN = "customer_id"


REGION_KEYWORDS = (
    "region",
    "circle",
    "state",
    "zone",
    "location",
    "area",
)


QOS_KEYWORDS = (
    "drop",
    "dropped",
    "call_drop",
    "network",
    "speed",
    "data_speed",
    "outage",
    "latency",
    "qos",
    "signal",
    "coverage",
)


def normalize_name(column: str) -> str:
    return (
        str(column)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
    )


def json_safe(value: Any) -> Any:
    if value is None:
        return None

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        if np.isnan(value):
            return None
        return float(value)

    if pd.isna(value):
        return None

    return value


def normalize_churn(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)

    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(
            series,
            errors="coerce",
        )

        values = set(
            numeric
            .dropna()
            .astype(float)
            .unique()
            .tolist()
        )

        if values.issubset({0.0, 1.0}):
            return numeric.astype("Int64")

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

    converted = normalized.map(mapping)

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
            f"Unknown churn values found: {unknown}"
        )

    return converted.astype("Int64")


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
            f"Missing required columns: {sorted(missing)}"
        )

    result["_churn_binary"] = normalize_churn(
        result[TARGET_COLUMN]
    )

    return result


def detect_region_columns(
    df: pd.DataFrame,
) -> list[str]:

    matches = []

    for column in df.columns:
        if column in {
            ID_COLUMN,
            TARGET_COLUMN,
            "_churn_binary",
        }:
            continue

        normalized = normalize_name(
            column
        )

        if any(
            keyword in normalized
            for keyword in REGION_KEYWORDS
        ):
            unique_count = (
                df[column]
                .nunique(
                    dropna=True
                )
            )

            if (
                unique_count >= 2
                and unique_count <= 100
            ):
                matches.append(
                    column
                )

    return matches


def detect_qos_columns(
    df: pd.DataFrame,
) -> list[str]:

    matches = []

    for column in df.columns:
        if column in {
            ID_COLUMN,
            TARGET_COLUMN,
            "_churn_binary",
        }:
            continue

        normalized = normalize_name(
            column
        )

        if any(
            keyword in normalized
            for keyword in QOS_KEYWORDS
        ):
            if pd.api.types.is_numeric_dtype(
                df[column]
            ):
                matches.append(
                    column
                )

    return matches


def calculate_effect_size(
    churn_values: pd.Series,
    non_churn_values: pd.Series,
) -> float:

    churn_values = pd.to_numeric(
        churn_values,
        errors="coerce",
    ).dropna()

    non_churn_values = pd.to_numeric(
        non_churn_values,
        errors="coerce",
    ).dropna()

    if (
        len(churn_values) < 2
        or len(non_churn_values) < 2
    ):
        return np.nan

    churn_mean = churn_values.mean()
    stay_mean = non_churn_values.mean()

    churn_var = churn_values.var(ddof=1)
    stay_var = non_churn_values.var(ddof=1)

    pooled_var = (
        (
            (len(churn_values) - 1)
            * churn_var
        )
        +
        (
            (len(non_churn_values) - 1)
            * stay_var
        )
    ) / (
        len(churn_values)
        + len(non_churn_values)
        - 2
    )

    if (
        pd.isna(pooled_var)
        or pooled_var <= 0
    ):
        return np.nan

    pooled_std = np.sqrt(
        pooled_var
    )

    if pooled_std == 0:
        return np.nan

    return (
        churn_mean - stay_mean
    ) / pooled_std


def build_region_churn_summary(
    df: pd.DataFrame,
    region_columns: list[str],
) -> pd.DataFrame:

    rows = []

    overall_churn_rate = float(
        df["_churn_binary"].mean()
    )

    for region_column in region_columns:

        temp = df[
            [
                region_column,
                "_churn_binary",
            ]
        ].copy()

        temp[
            region_column
        ] = (
            temp[region_column]
            .astype("string")
            .fillna("Missing")
        )

        grouped = (
            temp.groupby(
                region_column,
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

        for _, row in grouped.iterrows():

            rows.append(
                {
                    "region_column":
                        region_column,

                    "region_value":
                        row[
                            region_column
                        ],

                    "customers":
                        int(
                            row["customers"]
                        ),

                    "churners":
                        int(
                            row["churners"]
                        ),

                    "churn_rate":
                        float(
                            row["churn_rate"]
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


def build_region_qos_driver_analysis(
    df: pd.DataFrame,
    region_columns: list[str],
    qos_columns: list[str],
) -> pd.DataFrame:

    rows = []

    for region_column in region_columns:

        region_series = (
            df[region_column]
            .astype("string")
            .fillna("Missing")
        )

        region_values = (
            region_series
            .unique()
            .tolist()
        )

        for region_value in region_values:

            region_df = df.loc[
                region_series
                == region_value
            ].copy()

            customers = len(
                region_df
            )

            churners = int(
                (
                    region_df[
                        "_churn_binary"
                    ]
                    == 1
                ).sum()
            )

            non_churners = int(
                (
                    region_df[
                        "_churn_binary"
                    ]
                    == 0
                ).sum()
            )

            if (
                churners < 2
                or non_churners < 2
            ):
                continue

            churn_rate = (
                churners
                / customers
            )

            for qos_column in qos_columns:

                churn_values = (
                    region_df.loc[
                        region_df[
                            "_churn_binary"
                        ]
                        == 1,
                        qos_column,
                    ]
                )

                stay_values = (
                    region_df.loc[
                        region_df[
                            "_churn_binary"
                        ]
                        == 0,
                        qos_column,
                    ]
                )

                churn_numeric = pd.to_numeric(
                    churn_values,
                    errors="coerce",
                ).dropna()

                stay_numeric = pd.to_numeric(
                    stay_values,
                    errors="coerce",
                ).dropna()

                if (
                    churn_numeric.empty
                    or stay_numeric.empty
                ):
                    continue

                effect = calculate_effect_size(
                    churn_numeric,
                    stay_numeric,
                )

                if pd.isna(effect):
                    continue

                churn_mean = float(
                    churn_numeric.mean()
                )

                stay_mean = float(
                    stay_numeric.mean()
                )

                rows.append(
                    {
                        "region_column":
                            region_column,

                        "region_value":
                            region_value,

                        "customers":
                            customers,

                        "churners":
                            churners,

                        "non_churners":
                            non_churners,

                        "churn_rate":
                            churn_rate,

                        "qos_feature":
                            qos_column,

                        "churner_mean":
                            churn_mean,

                        "non_churner_mean":
                            stay_mean,

                        "mean_difference":
                            (
                                churn_mean
                                - stay_mean
                            ),

                        "standardized_effect":
                            float(
                                effect
                            ),

                        "absolute_effect":
                            float(
                                abs(effect)
                            ),

                        "direction":
                            (
                                "Higher among churners"
                                if effect > 0
                                else
                                "Lower among churners"
                            ),
                    }
                )

    result = pd.DataFrame(
        rows
    )

    if result.empty:
        return result

    result[
        "qos_driver_rank"
    ] = (
        result.groupby(
            [
                "region_column",
                "region_value",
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

    result[
        "qos_signal_strength"
    ] = np.select(
        [
            result[
                "absolute_effect"
            ]
            >= 0.8,

            result[
                "absolute_effect"
            ]
            >= 0.5,

            result[
                "absolute_effect"
            ]
            >= 0.2,
        ],
        [
            "Large separation",
            "Moderate separation",
            "Small separation",
        ],
        default=(
            "Very small separation"
        ),
    )

    return (
        result.sort_values(
            [
                "region_column",
                "region_value",
                "qos_driver_rank",
            ]
        )
        .reset_index(
            drop=True
        )
    )


def build_top_qos_regions(
    qos_analysis: pd.DataFrame,
) -> pd.DataFrame:

    if qos_analysis.empty:
        return pd.DataFrame()

    top = (
        qos_analysis.loc[
            qos_analysis[
                "qos_driver_rank"
            ]
            == 1
        ]
        .copy()
    )

    return (
        top.sort_values(
            by=[
                "absolute_effect",
                "churn_rate",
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


def run_region_qos_analysis(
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

    df = validate_dataset(
        df
    )

    region_columns = (
        detect_region_columns(
            df
        )
    )

    qos_columns = (
        detect_qos_columns(
            df
        )
    )

    if not region_columns:
        raise ValueError(
            "No region/circle/location column "
            "was detected in telecom_churn.csv."
        )

    if not qos_columns:
        raise ValueError(
            "No numeric QoS/network-quality column "
            "was detected in telecom_churn.csv."
        )

    region_summary = (
        build_region_churn_summary(
            df,
            region_columns,
        )
    )

    qos_analysis = (
        build_region_qos_driver_analysis(
            df,
            region_columns,
            qos_columns,
        )
    )

    top_qos_regions = (
        build_top_qos_regions(
            qos_analysis
        )
    )

    region_summary.to_csv(
        output_dir
        / "region_churn_summary.csv",
        index=False,
    )

    qos_analysis.to_csv(
        output_dir
        / "region_qos_churn_drivers.csv",
        index=False,
    )

    top_qos_regions.to_csv(
        output_dir
        / "top_qos_risk_regions.csv",
        index=False,
    )

    pd.DataFrame(
        {
            "region_column":
                region_columns
        }
    ).to_csv(
        output_dir
        / "detected_region_columns.csv",
        index=False,
    )

    pd.DataFrame(
        {
            "qos_column":
                qos_columns
        }
    ).to_csv(
        output_dir
        / "detected_qos_columns.csv",
        index=False,
    )

    summary = {
        "analysis":
            "ConnectTel Region/Circle × QoS Churn Analysis",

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

        "region_columns_detected":
            region_columns,

        "qos_columns_detected":
            qos_columns,

        "methodology": {
            "region_measure":
                "Observed churn rate by real region/circle field",

            "qos_measure":
                (
                    "Standardized difference between "
                    "churners and non-churners inside "
                    "each region"
                ),

            "important_note":
                (
                    "QoS relationships are descriptive "
                    "associations and not proof of causation."
                ),
        },

        "outputs": {
            "region_summary":
                "region_churn_summary.csv",

            "region_qos_drivers":
                "region_qos_churn_drivers.csv",

            "top_qos_risk_regions":
                "top_qos_risk_regions.csv",

            "detected_regions":
                "detected_region_columns.csv",

            "detected_qos":
                "detected_qos_columns.csv",
        },
    }

    with open(
        output_dir
        / "region_qos_summary.json",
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