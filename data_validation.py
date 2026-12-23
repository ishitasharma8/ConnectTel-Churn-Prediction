from __future__ import annotations

from typing import Any

import pandas as pd
from pandas.api.types import is_integer_dtype, is_numeric_dtype, is_object_dtype

from src.schema_contract import (
    BINARY_COLUMNS,
    CATEGORICAL_COLUMNS,
    EXPECTED_COLUMNS,
    NON_NEGATIVE_COLUMNS,
)


def _check_dtype(series: pd.Series, expected: str) -> bool:
    if expected in {"integer", "binary"}:
        return is_integer_dtype(series)
    if expected == "numeric":
        return is_numeric_dtype(series)
    if expected == "string":
        return is_object_dtype(series) or isinstance(series.dtype, pd.StringDtype)
    return False


def validate_data(df: pd.DataFrame, definition: pd.DataFrame) -> dict[str, Any]:
    expected = list(EXPECTED_COLUMNS)
    actual = df.columns.tolist()
    definition_columns = definition["Column Name"].dropna().astype(str).tolist()

    missing_columns = sorted(set(expected) - set(actual))
    unexpected_columns = sorted(set(actual) - set(expected))
    missing_from_definition = sorted(set(actual) - set(definition_columns))
    definition_only_columns = sorted(set(definition_columns) - set(actual))

    dtype_checks = {
        column: {
            "expected": expected_type,
            "actual": str(df[column].dtype) if column in df else None,
            "passed": _check_dtype(df[column], expected_type) if column in df else False,
        }
        for column, expected_type in EXPECTED_COLUMNS.items()
    }

    binary_violations = {}
    for column in BINARY_COLUMNS:
        if column in df:
            invalid = sorted(set(df[column].dropna().unique()) - {0, 1})
            binary_violations[column] = invalid

    negative_counts = {
        column: int((df[column].dropna() < 0).sum())
        for column in NON_NEGATIVE_COLUMNS
        if column in df and is_numeric_dtype(df[column])
    }

    category_domains = {
        column: sorted(df[column].dropna().astype(str).unique().tolist())
        for column in CATEGORICAL_COLUMNS
        if column in df
    }

    numeric_ranges = {
        column: {
            "min": float(df[column].min()),
            "max": float(df[column].max()),
        }
        for column in df.select_dtypes(include="number").columns
    }

    target_distribution = {}
    if "is_churn" in df:
        counts = df["is_churn"].value_counts(dropna=False).sort_index()
        target_distribution = {
            str(key): {"count": int(value), "share": float(value / len(df))}
            for key, value in counts.items()
        }

    critical_failures = (
        len(missing_columns)
        + len(unexpected_columns)
        + sum(not item["passed"] for item in dtype_checks.values())
        + sum(len(values) > 0 for values in binary_violations.values())
        + sum(count > 0 for count in negative_counts.values())
        + int(df["customer_id"].isna().any() if "customer_id" in df else True)
        + int(df["customer_id"].duplicated().any() if "customer_id" in df else True)
    )

    return {
        "validation_status": "PASS" if critical_failures == 0 else "FAIL",
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "missing_columns": missing_columns,
        "unexpected_columns": unexpected_columns,
        "missing_from_data_definition": missing_from_definition,
        "data_definition_only_columns": definition_only_columns,
        "null_counts": {key: int(value) for key, value in df.isna().sum().items()},
        "duplicate_full_rows": int(df.duplicated().sum()),
        "duplicate_customer_ids": (
            int(df["customer_id"].duplicated().sum())
            if "customer_id" in df
            else None
        ),
        "dtype_checks": dtype_checks,
        "binary_domain_violations": binary_violations,
        "negative_value_counts": negative_counts,
        "categorical_domains_observed": category_domains,
        "numeric_ranges_observed": numeric_ranges,
        "target_distribution": target_distribution,
        "semantic_review_warnings": [
            "retention_offer_accepted_flag is excluded from initial predictors until event timing proves it is pre-outcome.",
            "received_competitor_offer_flag requires prediction-time availability confirmation before use.",
            "No observation date or churn event date is supplied, so temporal leakage cannot yet be fully tested.",
            "base_plan_category contains named plan products; it must not be treated as an ordered Low/Medium/High tier.",
            "dropped_call_rate is described as a percentage, but its stored unit must be confirmed before conversion.",
        ],
    }