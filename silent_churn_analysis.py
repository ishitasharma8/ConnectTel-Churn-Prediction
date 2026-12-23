from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


TARGET_COLUMN = "is_churn"
ID_COLUMN = "customer_id"

COMPLAINT_KEYWORDS = (
    "complaint",
    "complaints",
)

VALUE_KEYWORDS = (
    "arpu",
    "revenue",
    "clv",
    "customer_value",
    "lifetime_value",
)

USAGE_KEYWORDS = (
    "usage",
    "data_usage",
    "voice_usage",
    "sms_usage",
    "minutes",
    "data_consumption",
)

BILLING_KEYWORDS = (
    "bill",
    "billing",
    "payment",
    "charge",
    "balance",
    "due",
)

QOS_KEYWORDS = (
    "drop",
    "dropped",
    "speed",
    "outage",
    "network",
    "qos",
    "latency",
)

ENGAGEMENT_KEYWORDS = (
    "engagement",
    "login",
    "offer",
    "campaign",
    "interaction",
)

PLAN_KEYWORDS = (
    "plan",
    "contract",
    "prepaid",
    "postpaid",
)

REGION_KEYWORDS = (
    "region",
    "circle",
    "state",
    "zone",
    "location",
)

TENURE_KEYWORDS = (
    "tenure",
)

AGE_KEYWORDS = (
    "age",
)


# ============================================================
# Utility functions
# ============================================================


def _normalize_column_name(column: str) -> str:
    """
    Normalize a dataframe column name for deterministic matching.
    """
    return (
        str(column)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
    )


def _normalize_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize whitespace around column names without renaming
    business fields into invented alternatives.
    """
    result = df.copy()
    result.columns = [str(column).strip() for column in result.columns]
    return result


def _match_columns(
    df: pd.DataFrame,
    keywords: tuple[str, ...],
    exclude: tuple[str, ...] = (),
) -> list[str]:
    """
    Return only real dataframe columns whose normalized names contain
    one of the supplied business keywords.

    Matching is deterministic and based entirely on existing headers.
    """
    matches: list[str] = []

    for column in df.columns:
        normalized = _normalize_column_name(column)

        if any(excluded in normalized for excluded in exclude):
            continue

        if any(keyword in normalized for keyword in keywords):
            matches.append(column)

    return matches


def _json_safe(value: Any) -> Any:
    """
    Convert numpy/pandas objects into JSON-compatible Python values.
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

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if pd.isna(value):
        return None

    return value


def _normalize_churn_target(series: pd.Series) -> pd.Series:
    """
    Convert the real is_churn column into binary 0/1.

    Supported forms:
    - 0 / 1
    - True / False
    - Yes / No
    - Y / N
    - Churn / Stay
    - Churned / Retained

    Raises an error rather than silently guessing if values cannot
    be safely interpreted.
    """
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)

    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce")

        unique_values = set(
            numeric.dropna().astype(float).unique().tolist()
        )

        if unique_values.issubset({0.0, 1.0}):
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

    unknown_values = sorted(
        normalized[
            converted.isna() & normalized.notna()
        ].dropna().unique().tolist()
    )

    if unknown_values:
        raise ValueError(
            "Unable to safely interpret values in "
            f"'{TARGET_COLUMN}'. Unknown values: {unknown_values}"
        )

    return converted.astype("Int64")


# ============================================================
# Complaint handling
# ============================================================


def _complaint_series_to_numeric(series: pd.Series) -> pd.Series | None:
    """
    Convert a complaint-related column into numeric complaint evidence.

    Returns:
        Numeric Series when conversion is meaningful.
        None when the column cannot safely represent complaint activity.
    """

    # Already numeric
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").fillna(0)

    # Boolean
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)

    normalized = (
        series.astype("string")
        .str.strip()
        .str.lower()
    )

    binary_mapping = {
        "yes": 1,
        "no": 0,
        "y": 1,
        "n": 0,
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0,
        "raised": 1,
        "not raised": 0,
        "none": 0,
        "no complaint": 0,
        "no complaints": 0,
    }

    unique_non_null = set(normalized.dropna().unique().tolist())

    if unique_non_null and unique_non_null.issubset(binary_mapping.keys()):
        return normalized.map(binary_mapping).fillna(0).astype(float)

    # Try direct numeric conversion from string
    numeric = pd.to_numeric(normalized, errors="coerce")

    valid_original = normalized.notna()
    valid_numeric = numeric.notna()

    if valid_original.sum() > 0:
        conversion_ratio = (
            valid_numeric.sum() / valid_original.sum()
        )

        if conversion_ratio >= 0.95:
            return numeric.fillna(0)

    return None


def build_complaint_evidence(
    df: pd.DataFrame,
) -> tuple[pd.Series, list[str], list[str]]:
    """
    Build total complaint evidence using only real complaint-related
    columns present in the dataset.

    No complaint column names are invented.

    Returns:
        complaint_total
        used_columns
        ignored_columns
    """
    complaint_candidates = _match_columns(
        df,
        COMPLAINT_KEYWORDS,
    )

    if not complaint_candidates:
        raise ValueError(
            "No complaint-related column was found in telecom_churn.csv. "
            "Silent churn cannot be defined reliably without complaint data."
        )

    usable_series: list[pd.Series] = []
    used_columns: list[str] = []
    ignored_columns: list[str] = []

    for column in complaint_candidates:
        converted = _complaint_series_to_numeric(df[column])

        if converted is None:
            ignored_columns.append(column)
            continue

        # Negative complaint counts are logically invalid.
        converted = converted.clip(lower=0)

        usable_series.append(converted.rename(column))
        used_columns.append(column)

    if not usable_series:
        raise ValueError(
            "Complaint-related columns exist, but none can safely be "
            "interpreted as complaint activity/count information. "
            f"Detected columns: {complaint_candidates}"
        )

    complaint_frame = pd.concat(
        usable_series,
        axis=1,
    )

    complaint_total = complaint_frame.sum(
        axis=1,
        skipna=True,
    )

    return complaint_total, used_columns, ignored_columns


# ============================================================
# Silent churn definition
# ============================================================


def create_silent_churn_flags(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Create analytical flags.

    Historical silent churn definition:

        customer actually churned
        AND
        complaint evidence == 0

    This deliberately uses observed churn and does not mix prediction
    probabilities into the definition.
    """
    required = {
        TARGET_COLUMN,
        ID_COLUMN,
    }

    missing = required.difference(df.columns)

    if missing:
        raise KeyError(
            "Required ConnectTel columns are missing: "
            f"{sorted(missing)}"
        )

    result = df.copy()

    result["_churn_binary"] = _normalize_churn_target(
        result[TARGET_COLUMN]
    )

    if result["_churn_binary"].isna().any():
        raise ValueError(
            f"'{TARGET_COLUMN}' contains missing values. "
            "Silent churn classification requires a known target."
        )

    complaint_total, used_columns, ignored_columns = (
        build_complaint_evidence(result)
    )

    result["_complaint_evidence"] = complaint_total

    result["_silent_churn"] = (
        (result["_churn_binary"] == 1)
        & (result["_complaint_evidence"] == 0)
    ).astype(int)

    result["_churn_with_complaint"] = (
        (result["_churn_binary"] == 1)
        & (result["_complaint_evidence"] > 0)
    ).astype(int)

    result["_customer_group"] = np.select(
        [
            result["_silent_churn"] == 1,
            result["_churn_with_complaint"] == 1,
        ],
        [
            "Silent Churner",
            "Churner With Complaint",
        ],
        default="Non-Churner",
    )

    metadata = {
        "target_column": TARGET_COLUMN,
        "identifier_column": ID_COLUMN,
        "complaint_columns_used": used_columns,
        "complaint_columns_ignored": ignored_columns,
        "silent_churn_definition": (
            "is_churn = 1 AND total usable complaint evidence = 0"
        ),
    }

    return result, metadata


# ============================================================
# Summary statistics
# ============================================================


def build_overall_summary(
    df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Calculate headline silent-churn business metrics.
    """
    total_customers = len(df)

    churners = int((df["_churn_binary"] == 1).sum())
    non_churners = int((df["_churn_binary"] == 0).sum())

    silent_churners = int(df["_silent_churn"].sum())
    churners_with_complaints = int(
        df["_churn_with_complaint"].sum()
    )

    overall_churn_rate = (
        churners / total_customers
        if total_customers
        else np.nan
    )

    silent_churn_rate_customer_base = (
        silent_churners / total_customers
        if total_customers
        else np.nan
    )

    silent_share_of_churners = (
        silent_churners / churners
        if churners
        else np.nan
    )

    complaint_churn_share = (
        churners_with_complaints / churners
        if churners
        else np.nan
    )

    return {
        "total_customers": total_customers,
        "total_churners": churners,
        "total_non_churners": non_churners,
        "silent_churners": silent_churners,
        "churners_with_complaints": churners_with_complaints,
        "overall_churn_rate": _json_safe(overall_churn_rate),
        "silent_churn_rate_customer_base": _json_safe(
            silent_churn_rate_customer_base
        ),
        "silent_share_of_all_churners": _json_safe(
            silent_share_of_churners
        ),
        "complaint_churn_share_of_all_churners": _json_safe(
            complaint_churn_share
        ),
    }


# ============================================================
# Numeric comparison
# ============================================================


def build_numeric_profile(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare numeric behaviour between:

    - Silent Churner
    - Churner With Complaint
    - Non-Churner

    Identifier, target and internal analytical fields are excluded.
    """
    excluded = {
        ID_COLUMN,
        TARGET_COLUMN,
        "_churn_binary",
        "_complaint_evidence",
        "_silent_churn",
        "_churn_with_complaint",
    }

    numeric_columns = [
        column
        for column in df.select_dtypes(
            include=[np.number]
        ).columns
        if column not in excluded
    ]

    rows: list[dict[str, Any]] = []

    groups = [
        "Silent Churner",
        "Churner With Complaint",
        "Non-Churner",
    ]

    for column in numeric_columns:
        for group_name in groups:
            values = pd.to_numeric(
                df.loc[
                    df["_customer_group"] == group_name,
                    column,
                ],
                errors="coerce",
            ).dropna()

            if values.empty:
                continue

            rows.append(
                {
                    "feature": column,
                    "customer_group": group_name,
                    "count": int(values.count()),
                    "mean": float(values.mean()),
                    "median": float(values.median()),
                    "std": (
                        float(values.std())
                        if len(values) > 1
                        else np.nan
                    ),
                    "min": float(values.min()),
                    "max": float(values.max()),
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=[
                "feature",
                "customer_group",
                "count",
                "mean",
                "median",
                "std",
                "min",
                "max",
            ]
        )

    return pd.DataFrame(rows)


# ============================================================
# Categorical / segment analysis
# ============================================================


def _is_reasonable_categorical(
    series: pd.Series,
    max_unique: int = 50,
) -> bool:
    """
    Prevent high-cardinality identifiers or free-text fields from
    being treated as business segments.
    """
    unique_count = series.nunique(dropna=True)

    return (
        unique_count >= 1
        and unique_count <= max_unique
    )


def build_segment_profile(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Evaluate silent churn across real business segment columns.

    Priority business dimensions:
    - plan
    - contract
    - region/circle
    - tenure bucket if already present
    - age group if already present
    - value tier if already present
    - other low-cardinality categorical fields

    No new segment labels are invented here.
    """

    business_keywords = (
        PLAN_KEYWORDS
        + REGION_KEYWORDS
        + TENURE_KEYWORDS
        + AGE_KEYWORDS
        + VALUE_KEYWORDS
    )

    priority_columns = _match_columns(
        df,
        business_keywords,
        exclude=(
            "customer_id",
            "is_churn",
        ),
    )

    categorical_columns = []

    for column in df.columns:
        if column in {
            ID_COLUMN,
            TARGET_COLUMN,
            "_customer_group",
        }:
            continue

        if (
            pd.api.types.is_object_dtype(df[column])
            or isinstance(
                df[column].dtype,
                pd.CategoricalDtype,
            )
            or pd.api.types.is_string_dtype(df[column])
        ):
            if _is_reasonable_categorical(df[column]):
                categorical_columns.append(column)

    selected_columns: list[str] = []

    for column in priority_columns + categorical_columns:
        if column not in selected_columns:
            if _is_reasonable_categorical(df[column]):
                selected_columns.append(column)

    rows: list[dict[str, Any]] = []

    for column in selected_columns:
        temp = df[
            [
                column,
                "_churn_binary",
                "_silent_churn",
            ]
        ].copy()

        temp[column] = (
            temp[column]
            .astype("string")
            .fillna("Missing")
        )

        grouped = (
            temp.groupby(
                column,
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
                silent_churners=(
                    "_silent_churn",
                    "sum",
                ),
            )
            .reset_index()
        )

        grouped["churn_rate"] = np.where(
            grouped["customers"] > 0,
            grouped["churners"]
            / grouped["customers"],
            np.nan,
        )

        grouped["silent_churn_rate"] = np.where(
            grouped["customers"] > 0,
            grouped["silent_churners"]
            / grouped["customers"],
            np.nan,
        )

        grouped["silent_share_of_churn"] = np.where(
            grouped["churners"] > 0,
            grouped["silent_churners"]
            / grouped["churners"],
            np.nan,
        )

        for _, row in grouped.iterrows():
            rows.append(
                {
                    "segment_column": column,
                    "segment_value": row[column],
                    "customers": int(
                        row["customers"]
                    ),
                    "churners": int(
                        row["churners"]
                    ),
                    "silent_churners": int(
                        row["silent_churners"]
                    ),
                    "churn_rate": _json_safe(
                        row["churn_rate"]
                    ),
                    "silent_churn_rate": _json_safe(
                        row["silent_churn_rate"]
                    ),
                    "silent_share_of_churn": _json_safe(
                        row[
                            "silent_share_of_churn"
                        ]
                    ),
                }
            )

    return pd.DataFrame(rows)


# ============================================================
# Business-domain comparison
# ============================================================


def build_business_domain_profile(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare silent churners to other customers across domains explicitly
    required by the ConnectTel case.

    Only columns actually present in the dataset are included.
    """

    domain_definitions = {
        "usage": USAGE_KEYWORDS,
        "billing_payment": BILLING_KEYWORDS,
        "service_qos": QOS_KEYWORDS,
        "engagement": ENGAGEMENT_KEYWORDS,
        "customer_value": VALUE_KEYWORDS,
        "tenure": TENURE_KEYWORDS,
    }

    excluded = {
        ID_COLUMN,
        TARGET_COLUMN,
        "_churn_binary",
        "_complaint_evidence",
        "_silent_churn",
        "_churn_with_complaint",
    }

    rows: list[dict[str, Any]] = []

    for domain, keywords in domain_definitions.items():
        matching_columns = _match_columns(
            df,
            keywords,
        )

        matching_columns = [
            column
            for column in matching_columns
            if column not in excluded
            and pd.api.types.is_numeric_dtype(
                df[column]
            )
        ]

        for column in matching_columns:
            for group_name in [
                "Silent Churner",
                "Churner With Complaint",
                "Non-Churner",
            ]:
                values = pd.to_numeric(
                    df.loc[
                        df["_customer_group"]
                        == group_name,
                        column,
                    ],
                    errors="coerce",
                ).dropna()

                if values.empty:
                    continue

                rows.append(
                    {
                        "business_domain": domain,
                        "feature": column,
                        "customer_group": group_name,
                        "customer_count": int(
                            values.count()
                        ),
                        "mean": float(
                            values.mean()
                        ),
                        "median": float(
                            values.median()
                        ),
                    }
                )

    return pd.DataFrame(rows)


# ============================================================
# High-value silent churn
# ============================================================


def build_high_value_silent_churn_analysis(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Identify high-value silent churners only when a defensible
    customer-value field actually exists.

    Priority:
    1. CLV / lifetime value
    2. ARPU
    3. customer value
    4. revenue

    The 75th percentile is used only as an analytical threshold,
    not as an invented source-data field.
    """

    priority_patterns = [
        ("clv",),
        ("lifetime_value",),
        ("customer_value",),
        ("arpu",),
        ("revenue",),
    ]

    selected_value_column: str | None = None

    for patterns in priority_patterns:
        candidates = _match_columns(
            df,
            patterns,
        )

        numeric_candidates = [
            column
            for column in candidates
            if pd.api.types.is_numeric_dtype(
                df[column]
            )
            and column not in {
                ID_COLUMN,
                TARGET_COLUMN,
            }
        ]

        if numeric_candidates:
            selected_value_column = (
                numeric_candidates[0]
            )
            break

    if selected_value_column is None:
        return (
            pd.DataFrame(),
            {
                "value_analysis_available": False,
                "reason": (
                    "No numeric CLV, lifetime-value, "
                    "customer-value, ARPU or revenue field "
                    "was found in the actual dataset."
                ),
            },
        )

    values = pd.to_numeric(
        df[selected_value_column],
        errors="coerce",
    )

    valid_values = values.dropna()

    if valid_values.empty:
        return (
            pd.DataFrame(),
            {
                "value_analysis_available": False,
                "reason": (
                    f"'{selected_value_column}' contains "
                    "no usable numeric values."
                ),
            },
        )

    threshold = float(
        valid_values.quantile(0.75)
    )

    high_value_mask = (
        values >= threshold
    )

    silent_high_value = df.loc[
        (df["_silent_churn"] == 1)
        & high_value_mask
    ].copy()

    export_columns = [
        ID_COLUMN,
        TARGET_COLUMN,
        selected_value_column,
        "_complaint_evidence",
    ]

    export_columns += [
        column
        for column in df.columns
        if column not in export_columns
        and column
        not in {
            "_churn_binary",
            "_silent_churn",
            "_churn_with_complaint",
            "_customer_group",
        }
    ]

    silent_high_value = silent_high_value[
        export_columns
    ]

    metadata = {
        "value_analysis_available": True,
        "value_column_used": selected_value_column,
        "high_value_definition": (
            "Customer value >= dataset 75th percentile"
        ),
        "high_value_threshold": threshold,
        "high_value_silent_churners": int(
            len(silent_high_value)
        ),
    }

    return silent_high_value, metadata


# ============================================================
# Customer export
# ============================================================


def build_silent_churn_customer_export(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Export historical silent churn customers for business review.

    customer_id is preserved here because this is an operational
    reporting output, not a modeling feature.
    """

    silent = df.loc[
        df["_silent_churn"] == 1
    ].copy()

    if silent.empty:
        return pd.DataFrame(
            columns=[
                ID_COLUMN,
                TARGET_COLUMN,
                "complaint_evidence",
            ]
        )

    silent = silent.rename(
        columns={
            "_complaint_evidence":
                "complaint_evidence",
        }
    )

    internal_columns = {
        "_churn_binary",
        "_silent_churn",
        "_churn_with_complaint",
        "_customer_group",
    }

    export_columns = [
        ID_COLUMN,
        TARGET_COLUMN,
        "complaint_evidence",
    ]

    export_columns += [
        column
        for column in silent.columns
        if column not in internal_columns
        and column not in export_columns
    ]

    return silent[export_columns]


# ============================================================
# Main analysis function
# ============================================================


def run_silent_churn_analysis(
    df: pd.DataFrame,
    output_dir: str | Path,
) -> dict[str, Any]:
    """
    Run the complete silent churn analysis and save outputs.
    """

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = _normalize_dataframe_columns(df)

    analyzed_df, metadata = (
        create_silent_churn_flags(df)
    )

    summary = build_overall_summary(
        analyzed_df
    )

    numeric_profile = build_numeric_profile(
        analyzed_df
    )

    segment_profile = build_segment_profile(
        analyzed_df
    )

    domain_profile = (
        build_business_domain_profile(
            analyzed_df
        )
    )

    silent_customers = (
        build_silent_churn_customer_export(
            analyzed_df
        )
    )

    (
        high_value_silent_customers,
        high_value_metadata,
    ) = build_high_value_silent_churn_analysis(
        analyzed_df
    )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    silent_customers.to_csv(
        output_dir
        / "silent_churn_customers.csv",
        index=False,
    )

    numeric_profile.to_csv(
        output_dir
        / "silent_churn_numeric_profile.csv",
        index=False,
    )

    segment_profile.to_csv(
        output_dir
        / "silent_churn_segment_profile.csv",
        index=False,
    )

    domain_profile.to_csv(
        output_dir
        / "silent_churn_business_domain_profile.csv",
        index=False,
    )

    if not high_value_silent_customers.empty:
        high_value_silent_customers.to_csv(
            output_dir
            / "high_value_silent_churners.csv",
            index=False,
        )

    complaint_columns = pd.DataFrame(
        {
            "complaint_column": (
                metadata[
                    "complaint_columns_used"
                ]
                + metadata[
                    "complaint_columns_ignored"
                ]
            ),
            "status": (
                ["used"]
                * len(
                    metadata[
                        "complaint_columns_used"
                    ]
                )
                + ["ignored"]
                * len(
                    metadata[
                        "complaint_columns_ignored"
                    ]
                )
            ),
        }
    )

    complaint_columns.to_csv(
        output_dir
        / "complaint_columns_audit.csv",
        index=False,
    )

    complete_summary = {
        "analysis": "ConnectTel Silent Churn Analysis",
        "metadata": metadata,
        "summary": summary,
        "high_value_analysis": (
            high_value_metadata
        ),
        "outputs": {
            "silent_churn_customers":
                "silent_churn_customers.csv",
            "numeric_profile":
                "silent_churn_numeric_profile.csv",
            "segment_profile":
                "silent_churn_segment_profile.csv",
            "business_domain_profile":
                "silent_churn_business_domain_profile.csv",
            "complaint_columns_audit":
                "complaint_columns_audit.csv",
        },
    }

    if not high_value_silent_customers.empty:
        complete_summary["outputs"][
            "high_value_silent_churners"
        ] = "high_value_silent_churners.csv"

    with open(
        output_dir
        / "silent_churn_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            complete_summary,
            file,
            indent=4,
            default=_json_safe,
        )

    return complete_summary