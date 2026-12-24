from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


TARGET = "is_churn"

CATEGORICAL_FEATURES = [
    "gender",
    "region_circle",
    "connection_type",
    "plan_type",
    "contract_type",
    "base_plan_category",
    "is_family_plan",
    "is_multi_service",
    "auto_pay_enrolled",
    "late_payment_flag_3m",
    "segment_value",
]

NUMERIC_FEATURES = [
    "age",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "avg_data_gb_month",
    "avg_voice_mins_month",
    "sms_count_month",
    "overage_charges",
    "network_issues_3m",
    "dropped_call_rate",
    "avg_data_speed_mbps",
    "num_complaints_3m",
    "num_complaints_12m",
    "call_center_interactions_3m",
    "last_complaint_resolution_days",
    "app_logins_30d",
    "selfcare_transactions_30d",
    "avg_payment_delay_days",
    "arpu",
    "nps_score",
    "service_rating_last_6m",
]

CONDITIONAL_COMPETITOR_FEATURE = "received_competitor_offer_flag"
EXCLUDED_LEAKAGE_FEATURE = "retention_offer_accepted_flag"


def _require_columns(df: pd.DataFrame) -> None:
    required = set(CATEGORICAL_FEATURES + NUMERIC_FEATURES)
    required.update({TARGET, CONDITIONAL_COMPETITOR_FEATURE})
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"EDA cannot run. Missing columns: {missing}")


def build_categorical_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for feature in CATEGORICAL_FEATURES:
        grouped = (
            df.groupby(feature, dropna=False)[TARGET]
            .agg(customer_count="size", churned_customers="sum", churn_rate="mean")
            .reset_index()
        )
        grouped.insert(0, "feature", feature)
        grouped = grouped.rename(columns={feature: "category"})
        rows.extend(grouped.to_dict(orient="records"))
    return pd.DataFrame(rows)


def build_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for feature in NUMERIC_FEATURES:
        for churn_value, values in df.groupby(TARGET)[feature]:
            rows.append(
                {
                    "feature": feature,
                    "is_churn": int(churn_value),
                    "customer_count": int(values.count()),
                    "mean": float(values.mean()),
                    "median": float(values.median()),
                    "std": float(values.std()),
                    "min": float(values.min()),
                    "q1": float(values.quantile(0.25)),
                    "q3": float(values.quantile(0.75)),
                    "max": float(values.max()),
                }
            )
    return pd.DataFrame(rows)


def build_competitor_summary(df: pd.DataFrame) -> pd.DataFrame:
    result = (
        df.groupby(CONDITIONAL_COMPETITOR_FEATURE, dropna=False)[TARGET]
        .agg(customer_count="size", churned_customers="sum", churn_rate="mean")
        .reset_index()
    )
    result.insert(0, "availability_status", "conditional_timing_not_verified")
    return result


def save_churn_distribution(df: pd.DataFrame, output_path: Path) -> None:
    counts = df[TARGET].value_counts().sort_index()
    labels = ["Not churned (0)", "Churned (1)"]
    values = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    fig, axis = plt.subplots(figsize=(7, 4.5))
    bars = axis.bar(labels, values, color=["#4C78A8", "#E45756"])
    axis.set_title("ConnectTel customer churn distribution")
    axis.set_ylabel("Customer count")
    axis.bar_label(bars, labels=[f"{value:,}" for value in values], padding=3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_categorical_charts(summary: pd.DataFrame, output_dir: Path) -> None:
    for feature in CATEGORICAL_FEATURES:
        subset = summary.loc[summary["feature"] == feature].copy()
        subset["category"] = subset["category"].astype(str)
        fig_height = max(4.0, 0.55 * len(subset))
        fig, axis = plt.subplots(figsize=(8, fig_height))
        axis.barh(subset["category"], subset["churn_rate"], color="#E45756")
        axis.set_title(f"Observed churn rate by {feature}")
        axis.set_xlabel("Churn rate")
        axis.set_ylabel(feature)
        axis.set_xlim(0, 1)
        fig.tight_layout()
        fig.savefig(output_dir / f"churn_rate_by_{feature}.png", dpi=150)
        plt.close(fig)


def save_numeric_charts(df: pd.DataFrame, output_dir: Path) -> None:
    for feature in NUMERIC_FEATURES:
        not_churned = df.loc[df[TARGET] == 0, feature].dropna()
        churned = df.loc[df[TARGET] == 1, feature].dropna()
        fig, axis = plt.subplots(figsize=(7, 4.5))
        axis.boxplot([not_churned, churned], tick_labels=["Not churned", "Churned"])
        axis.set_title(f"{feature} by churn status")
        axis.set_ylabel(feature)
        fig.tight_layout()
        fig.savefig(output_dir / f"distribution_by_churn_{feature}.png", dpi=150)
        plt.close(fig)


def run_sql_reports(database_path: Path, sql_path: Path, output_dir: Path) -> None:
    sql_text = sql_path.read_text(encoding="utf-8")
    queries: dict[str, str] = {}
    current_name: str | None = None
    current_lines: list[str] = []
    for line in sql_text.splitlines():
        if line.startswith("-- name:"):
            if current_name and current_lines:
                queries[current_name] = "\n".join(current_lines).strip().rstrip(";")
            current_name = line.split(":", 1)[1].strip()
            current_lines = []
        elif current_name:
            current_lines.append(line)
    if current_name and current_lines:
        queries[current_name] = "\n".join(current_lines).strip().rstrip(";")
    if not queries:
        raise ValueError(f"No named SQL queries found in: {sql_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as connection:
        for report_name, query in queries.items():
            pd.read_sql_query(query, connection).to_csv(
                output_dir / f"{report_name}.csv", index=False
            )


def run_eda(df: pd.DataFrame, database_path: Path, sql_path: Path, output_dir: Path) -> dict[str, Any]:
    _require_columns(df)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    categorical = build_categorical_summary(df)
    numeric = build_numeric_summary(df)
    competitor = build_competitor_summary(df)

    categorical.to_csv(output_dir / "categorical_churn_summary.csv", index=False)
    numeric.to_csv(output_dir / "numeric_churn_summary.csv", index=False)
    competitor.to_csv(output_dir / "competitor_offer_churn_summary.csv", index=False)

    save_churn_distribution(df, figures_dir / "churn_distribution.png")
    save_categorical_charts(categorical, figures_dir)
    save_numeric_charts(df, figures_dir)
    run_sql_reports(database_path, sql_path, output_dir / "sql_reports")

    target_counts = df[TARGET].value_counts().sort_index()
    summary = {
        "row_count": int(len(df)),
        "target_distribution": {
            str(key): {"count": int(value), "share": float(value / len(df))}
            for key, value in target_counts.items()
        },
        "categorical_features_analyzed": CATEGORICAL_FEATURES,
        "numeric_features_analyzed": NUMERIC_FEATURES,
        "conditional_feature_reported_separately": CONDITIONAL_COMPETITOR_FEATURE,
        "excluded_identifier": "customer_id",
        "excluded_leakage_feature": EXCLUDED_LEAKAGE_FEATURE,
        "limitations": [
            "The source has no observation date or churn event date, so temporal ordering cannot be proven.",
            "Competitor-offer analysis is descriptive only until prediction-time availability is confirmed.",
            "EDA shows associations, not causal effects.",
            "No engineered features, thresholds, model splits or trained models were created.",
        ],
    }
    (output_dir / "eda_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary