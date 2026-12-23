from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from src.feature_contract import FINAL_PREDICTORS


RESTRICTED_ROUTING_FEATURES = {"gender", "age", "region_circle"}

DOMAIN_DEFINITIONS = {
    "customer_experience": {
        "features": ["nps_score", "service_rating_last_6m"],
        "review_queue": "customer_experience_review",
        "proposed_review": (
            "Review recent experience feedback and unresolved service concerns."
        ),
        "business_justification": (
            "Experience and satisfaction measures can direct a service-recovery "
            "review, but do not prove why a customer may churn."
        ),
    },
    "network_service_quality": {
        "features": [
            "network_issues_3m",
            "dropped_call_rate",
            "avg_data_speed_mbps",
        ],
        "review_queue": "network_quality_review",
        "proposed_review": (
            "Review network and service-quality history and validate remediation."
        ),
        "business_justification": (
            "Observed reliability and speed measures can guide technical review "
            "before any customer contact is considered."
        ),
    },
    "complaints_support": {
        "features": [
            "num_complaints_3m",
            "num_complaints_12m",
            "call_center_interactions_3m",
            "last_complaint_resolution_days",
            "complaints_prior_9m",
            "recent_complaint_share_12m",
        ],
        "review_queue": "complaint_resolution_review",
        "proposed_review": (
            "Review complaint history, support interactions, and resolution status."
        ),
        "business_justification": (
            "Complaint timing, frequency, and handling can focus a case-quality "
            "review without assuming a causal churn reason."
        ),
    },
    "billing_payment_value": {
        "features": [
            "monthly_charges",
            "total_charges",
            "overage_charges",
            "auto_pay_enrolled",
            "late_payment_flag_3m",
            "avg_payment_delay_days",
            "arpu",
            "segment_value",
            "avg_charge_per_tenure_month",
            "overage_to_monthly_charge_ratio",
        ],
        "review_queue": "billing_payment_review",
        "proposed_review": (
            "Review billing accuracy, payment friction, and value-plan alignment."
        ),
        "business_justification": (
            "Billing, overage, payment, and value measures can identify records "
            "needing account review; no discount or offer is prescribed."
        ),
    },
    "product_contract": {
        "features": [
            "connection_type",
            "plan_type",
            "contract_type",
            "base_plan_category",
            "is_family_plan",
            "is_multi_service",
        ],
        "review_queue": "plan_contract_review",
        "proposed_review": (
            "Review current product, plan, and contract fit using approved options."
        ),
        "business_justification": (
            "The existing product and contract configuration can guide a plan-fit "
            "review, subject to business eligibility and policy."
        ),
    },
    "usage": {
        "features": [
            "avg_data_gb_month",
            "avg_voice_mins_month",
            "sms_count_month",
        ],
        "review_queue": "usage_plan_fit_review",
        "proposed_review": "Review whether the current plan fits observed usage.",
        "business_justification": (
            "Observed service consumption can support a plan-fit review without "
            "inventing usage cutoffs."
        ),
    },
    "digital_engagement": {
        "features": [
            "app_logins_30d",
            "selfcare_transactions_30d",
            "digital_activity_30d",
        ],
        "review_queue": "digital_engagement_review",
        "proposed_review": (
            "Review digital-service access, adoption, and support needs."
        ),
        "business_justification": (
            "Recent app and self-care activity can focus a digital-support review."
        ),
    },
    "customer_lifecycle": {
        "features": ["tenure_months"],
        "review_queue": "customer_lifecycle_review",
        "proposed_review": (
            "Review the account in the context of its customer lifecycle."
        ),
        "business_justification": (
            "Tenure provides relationship context but does not itself authorize an action."
        ),
    },
}


def _catalog() -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    mapped: set[str] = set()
    for domain, definition in DOMAIN_DEFINITIONS.items():
        for feature in definition["features"]:
            rows.append(
                {
                    "feature": feature,
                    "review_domain": domain,
                    "review_queue": definition["review_queue"],
                    "proposed_review": definition["proposed_review"],
                    "business_justification": definition["business_justification"],
                    "governance_status": "requires_business_approval",
                }
            )
            mapped.add(feature)

    expected_actionable = set(FINAL_PREDICTORS) - RESTRICTED_ROUTING_FEATURES
    if mapped != expected_actionable:
        missing = sorted(expected_actionable - mapped)
        extra = sorted(mapped - expected_actionable)
        raise ValueError(f"Retention catalog mismatch; missing={missing}, extra={extra}")
    for feature in sorted(RESTRICTED_ROUTING_FEATURES):
        rows.append(
            {
                "feature": feature,
                "review_domain": "demographic_or_geographic_context",
                "review_queue": "human_review_only",
                "proposed_review": "Do not route or differentiate treatment using this feature.",
                "business_justification": (
                    "Demographic and geographic context is excluded from automated "
                    "retention routing to reduce unfair treatment risk."
                ),
                "governance_status": "restricted_from_automated_routing",
            }
        )
    return pd.DataFrame(rows).sort_values("feature").reset_index(drop=True)


def _route(explanations: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    required = {"customer_id", "calibrated_churn_probability"}
    for rank in range(1, 4):
        required.update(
            {f"driver_{rank}", f"driver_{rank}_effect", f"driver_{rank}_shap"}
        )
    missing = required - set(explanations.columns)
    if missing:
        raise ValueError(f"Stage 11 explanation columns missing: {sorted(missing)}")
    if explanations["customer_id"].duplicated().any():
        raise ValueError("Stage 11 customer identifiers must be unique.")

    lookup = catalog.set_index("feature").to_dict("index")
    rows: list[dict[str, Any]] = []
    for record in explanations.to_dict("records"):
        selected: tuple[str, float] | None = None
        for rank in range(1, 4):
            feature = record[f"driver_{rank}"]
            effect = record[f"driver_{rank}_effect"]
            shap_value = float(record[f"driver_{rank}_shap"])
            if (
                effect == "increases_model_score"
                and shap_value > 0
                and feature not in RESTRICTED_ROUTING_FEATURES
            ):
                selected = (feature, shap_value)
                break

        if selected is None:
            rows.append(
                {
                    "customer_id": record["customer_id"],
                    "calibrated_churn_probability": record[
                        "calibrated_churn_probability"
                    ],
                    "primary_review_driver": "none_selected",
                    "driver_effect": "no_positive_actionable_top_driver",
                    "driver_shap": pd.NA,
                    "review_domain": "manual_assessment",
                    "review_queue": "human_review_only",
                    "proposed_review": (
                        "Review the explanation record; no positive actionable driver "
                        "was present among the three reported drivers."
                    ),
                    "decision_status": "requires_business_approval",
                }
            )
            continue

        feature, shap_value = selected
        mapping = lookup[feature]
        rows.append(
            {
                "customer_id": record["customer_id"],
                "calibrated_churn_probability": record[
                    "calibrated_churn_probability"
                ],
                "primary_review_driver": feature,
                "driver_effect": "increases_model_score",
                "driver_shap": shap_value,
                "review_domain": mapping["review_domain"],
                "review_queue": mapping["review_queue"],
                "proposed_review": mapping["proposed_review"],
                "decision_status": "requires_business_approval",
            }
        )
    return pd.DataFrame(rows).sort_values(
        "calibrated_churn_probability", ascending=False
    ).reset_index(drop=True)


def _write_sql_results(
    database_path: Path,
    sql_path: Path,
    catalog: pd.DataFrame,
    review_queue: pd.DataFrame,
    output_path: Path,
) -> None:
    with sqlite3.connect(database_path) as connection:
        connection.executescript(sql_path.read_text(encoding="utf-8"))
        catalog.to_sql(
            "retention_action_catalog", connection, if_exists="append", index=False
        )
        review_queue.to_sql(
            "retention_review_queue", connection, if_exists="append", index=False
        )
        pd.read_sql_query(
            "SELECT * FROM retention_review_queue "
            "ORDER BY calibrated_churn_probability DESC",
            connection,
        ).to_csv(output_path, index=False)


def run_retention_strategy(
    explanation_path: Path,
    database_path: Path,
    sql_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if not explanation_path.exists():
        raise FileNotFoundError("Run Stage 11 before Stage 12 retention routing.")

    explanations = pd.read_csv(explanation_path)
    catalog = _catalog()
    review_queue = _route(explanations, catalog)

    output_dir.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(output_dir / "retention_action_catalog.csv", index=False)
    review_queue.to_csv(output_dir / "retention_review_queue.csv", index=False)
    _write_sql_results(
        database_path,
        sql_path,
        catalog,
        review_queue,
        output_dir / "sql_retention_review_queue.csv",
    )

    counts = review_queue["review_queue"].value_counts().sort_index()
    summary = {
        "stage": "Stage 12 - Retention strategy review framework",
        "customers_routed_for_review": int(len(review_queue)),
        "review_queue_counts": {key: int(value) for key, value in counts.items()},
        "selection_rule": (
            "Use the first positive, non-demographic/non-geographic driver among "
            "the three Stage 11 drivers; otherwise require human review."
        ),
        "threshold_policy": "No churn-probability threshold is created or applied.",
        "action_policy": (
            "Outputs are proposed review queues only. They do not authorize contact, "
            "offers, discounts, eligibility, or account changes."
        ),
        "fairness_policy": (
            "gender, age, and region_circle cannot determine automated routing."
        ),
        "interpretation_warning": (
            "SHAP drivers describe model behavior and are not causal conclusions."
        ),
        "deferred": [
            "Business approval of interventions and eligibility rules",
            "Experiment design and incremental-impact measurement",
            "Production deployment and monitoring",
        ],
    }
    (output_dir / "retention_strategy_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary