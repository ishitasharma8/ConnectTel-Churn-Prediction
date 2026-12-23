from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def json_safe(value: Any) -> Any:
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


# ============================================================
# File helpers
# ============================================================


def require_file(
    path: Path,
    description: str,
) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"\nRequired {description} was not found.\n\n"
            f"Expected path:\n{path}\n"
        )

    return path


def load_csv(
    path: Path,
    description: str,
) -> pd.DataFrame:
    require_file(
        path,
        description,
    )

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(
            f"{description} is empty:\n{path}"
        )

    return df


def load_json(
    path: Path,
    description: str,
) -> dict[str, Any]:
    require_file(
        path,
        description,
    )

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


# ============================================================
# Silent churn section
# ============================================================


def build_silent_churn_summary(
    silent_summary: dict[str, Any],
) -> pd.DataFrame:

    summary = silent_summary.get(
        "summary",
        {}
    )

    return pd.DataFrame(
        [
            {
                "business_area":
                    "Silent Churn",

                "metric":
                    "Total churners",

                "value":
                    summary.get(
                        "total_churners"
                    ),
            },
            {
                "business_area":
                    "Silent Churn",

                "metric":
                    "Silent churners",

                "value":
                    summary.get(
                        "silent_churners"
                    ),
            },
            {
                "business_area":
                    "Silent Churn",

                "metric":
                    "Silent share of all churners",

                "value":
                    summary.get(
                        "silent_share_of_all_churners"
                    ),
            },
            {
                "business_area":
                    "Silent Churn",

                "metric":
                    "Churners with complaints",

                "value":
                    summary.get(
                        "churners_with_complaints"
                    ),
            },
        ]
    )


# ============================================================
# Customer prioritization section
# ============================================================


def build_prioritization_summary(
    prioritization_summary: dict[str, Any],
) -> pd.DataFrame:

    counts = prioritization_summary.get(
        "customer_counts",
        {}
    )

    exposure = prioritization_summary.get(
        "value_exposure",
        {}
    )

    return pd.DataFrame(
        [
            {
                "business_area":
                    "Customer Prioritization",

                "metric":
                    "High-risk customers",

                "value":
                    counts.get(
                        "high_risk_customers"
                    ),
            },
            {
                "business_area":
                    "Customer Prioritization",

                "metric":
                    "High-value customers",

                "value":
                    counts.get(
                        "high_value_customers"
                    ),
            },
            {
                "business_area":
                    "Customer Prioritization",

                "metric":
                    "P1 High Risk + High Value",

                "value":
                    counts.get(
                        "p1_high_risk_high_value"
                    ),
            },
            {
                "business_area":
                    "Customer Prioritization",

                "metric":
                    "P2 High Risk + Standard Value",

                "value":
                    counts.get(
                        "p2_high_risk_standard_value"
                    ),
            },
            {
                "business_area":
                    "Customer Prioritization",

                "metric":
                    "P1 share of total ARPU",

                "value":
                    exposure.get(
                        "p1_share_of_total_arpu"
                    ),
            },
        ]
    )


# ============================================================
# Segment driver section
# ============================================================


def build_top_driver_summary(
    top_drivers: pd.DataFrame,
) -> pd.DataFrame:

    required = {
        "segment_column",
        "segment_value",
        "feature",
        "driver_rank",
        "business_domain",
        "direction",
    }

    missing = required.difference(
        top_drivers.columns
    )

    if missing:
        raise KeyError(
            "Missing columns in top_segment_churn_drivers.csv: "
            f"{sorted(missing)}"
        )

    top = top_drivers.loc[
        top_drivers[
            "driver_rank"
        ] == 1
    ].copy()

    columns = [
        "segment_column",
        "segment_value",
        "feature",
        "business_domain",
        "direction",
    ]

    optional = [
        "segment_churn_rate",
        "absolute_effect",
        "driver_strength",
    ]

    for column in optional:
        if column in top.columns:
            columns.append(column)

    return top[
        columns
    ].reset_index(
        drop=True
    )


# ============================================================
# QoS section
# ============================================================


def build_qos_summary(
    top_qos_regions: pd.DataFrame,
) -> pd.DataFrame:

    required = {
        "region_column",
        "region_value",
        "qos_feature",
        "churn_rate",
        "absolute_effect",
        "direction",
    }

    missing = required.difference(
        top_qos_regions.columns
    )

    if missing:
        raise KeyError(
            "Missing columns in top_qos_risk_regions.csv: "
            f"{sorted(missing)}"
        )

    result = top_qos_regions.copy()

    columns = [
        "region_column",
        "region_value",
        "qos_feature",
        "churn_rate",
        "absolute_effect",
        "direction",
    ]

    if (
        "qos_signal_strength"
        in result.columns
    ):
        columns.append(
            "qos_signal_strength"
        )

    return result[
        columns
    ].reset_index(
        drop=True
    )


# ============================================================
# Operational threshold section
# ============================================================


def build_threshold_summary(
    threshold_df: pd.DataFrame,
) -> pd.DataFrame:

    required = {
        "threshold",
        "targeted_customers",
        "precision",
        "recall",
        "f1",
        "false_positives",
        "false_negatives",
        "contact_rate",
    }

    missing = required.difference(
        threshold_df.columns
    )

    if missing:
        raise KeyError(
            "Missing columns in existing_threshold_performance.csv: "
            f"{sorted(missing)}"
        )

    return threshold_df[
        [
            "threshold",
            "targeted_customers",
            "contact_rate",
            "true_positives",
            "false_positives",
            "false_negatives",
            "precision",
            "recall",
            "f1",
            "false_contact_rate",
        ]
    ].copy()


# ============================================================
# Retention action section
# ============================================================


def build_retention_action_summary(
    primary_actions: pd.DataFrame,
) -> pd.DataFrame:

    required = {
        "segment_column",
        "segment_value",
        "feature",
        "business_domain",
        "business_team",
        "intervention_type",
        "retention_action",
        "recommended_next_step",
    }

    missing = required.difference(
        primary_actions.columns
    )

    if missing:
        raise KeyError(
            "Missing columns in "
            "primary_retention_action_by_segment.csv: "
            f"{sorted(missing)}"
        )

    columns = [
        "segment_column",
        "segment_value",
        "feature",
        "business_domain",
        "business_team",
        "intervention_type",
        "retention_action",
        "recommended_next_step",
    ]

    optional = [
        "segment_churn_rate",
        "driver_strength",
        "action_priority",
    ]

    for column in optional:
        if column in primary_actions.columns:
            columns.insert(
                2,
                column,
            )

    return primary_actions[
        columns
    ].copy()


# ============================================================
# Executive decision table
# ============================================================


def build_executive_decision_table(
    silent_summary: dict[str, Any],
    prioritization_summary: dict[str, Any],
    threshold_df: pd.DataFrame,
) -> pd.DataFrame:

    silent = silent_summary.get(
        "summary",
        {}
    )

    priority_counts = (
        prioritization_summary.get(
            "customer_counts",
            {}
        )
    )

    exposure = (
        prioritization_summary.get(
            "value_exposure",
            {}
        )
    )

    threshold_row = (
        threshold_df.iloc[0]
        .to_dict()
    )

    rows = [
        {
            "decision_area":
                "Silent churn",

            "business_question":
                (
                    "How many customers churn without "
                    "complaint evidence?"
                ),

            "result":
                silent.get(
                    "silent_churners"
                ),

            "business_use":
                (
                    "Identify customers who cannot be detected "
                    "through complaint-based retention alone."
                ),
        },

        {
            "decision_area":
                "Customer prioritization",

            "business_question":
                (
                    "How many customers are both high risk "
                    "and high value?"
                ),

            "result":
                priority_counts.get(
                    "p1_high_risk_high_value"
                ),

            "business_use":
                (
                    "Prioritize highest-value churn-risk customers "
                    "for first retention attention."
                ),
        },

        {
            "decision_area":
                "Revenue/value exposure",

            "business_question":
                (
                    "What share of scored ARPU is represented "
                    "by P1 customers?"
                ),

            "result":
                exposure.get(
                    "p1_share_of_total_arpu"
                ),

            "business_use":
                (
                    "Estimate how much commercial value is "
                    "concentrated in the highest-priority queue."
                ),
        },

        {
            "decision_area":
                "Operational targeting",

            "business_question":
                (
                    "How many customers are contacted at the "
                    "current model threshold?"
                ),

            "result":
                threshold_row.get(
                    "targeted_customers"
                ),

            "business_use":
                (
                    "Compare model targeting volume with actual "
                    "retention-team capacity."
                ),
        },

        {
            "decision_area":
                "Churn capture",

            "business_question":
                (
                    "What proportion of actual churners are "
                    "captured at the current threshold?"
                ),

            "result":
                threshold_row.get(
                    "recall"
                ),

            "business_use":
                (
                    "Measure whether the current threshold provides "
                    "sufficient early churn coverage."
                ),
        },

        {
            "decision_area":
                "Retention efficiency",

            "business_question":
                (
                    "What proportion of targeted customers are "
                    "actually churners?"
                ),

            "result":
                threshold_row.get(
                    "precision"
                ),

            "business_use":
                (
                    "Measure how efficiently retention resources "
                    "are being allocated."
                ),
        },
    ]

    return pd.DataFrame(
        rows
    )


# ============================================================
# Final strategy table
# ============================================================


def build_final_strategy_table(
    actions: pd.DataFrame,
) -> pd.DataFrame:
    """
    Produce a business-ready strategy table.

    This preserves actual detected segments and actions.
    """

    result = actions.copy()

    result["strategy_sequence"] = np.arange(
        1,
        len(result) + 1,
    )

    preferred = [
        "strategy_sequence",
        "segment_column",
        "segment_value",
        "segment_churn_rate",
        "action_priority",
        "feature",
        "business_domain",
        "driver_strength",
        "business_team",
        "intervention_type",
        "retention_action",
        "recommended_next_step",
    ]

    existing = [
        column
        for column in preferred
        if column in result.columns
    ]

    remaining = [
        column
        for column in result.columns
        if column not in existing
    ]

    return result[
        existing
        + remaining
    ]


# ============================================================
# Main
# ============================================================


def run_final_business_summary(
    project_root: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:

    project_root = Path(
        project_root
    )

    output_dir = Path(
        output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # Problem 1
    # ========================================================

    silent_json_path = (
        project_root
        / "reports"
        / "silent_churn_analysis"
        / "silent_churn_summary.json"
    )

    silent_summary = load_json(
        silent_json_path,
        "Problem 1 silent churn summary",
    )

    # ========================================================
    # Problem 2
    # ========================================================

    prioritization_json_path = (
        project_root
        / "reports"
        / "customer_prioritization"
        / "customer_prioritization_summary.json"
    )

    prioritization_summary = load_json(
        prioritization_json_path,
        "Problem 2 customer prioritization summary",
    )

    # ========================================================
    # Problem 3
    # ========================================================

    top_drivers_path = (
        project_root
        / "reports"
        / "segment_churn_drivers"
        / "top_segment_churn_drivers.csv"
    )

    top_drivers = load_csv(
        top_drivers_path,
        "Problem 3 segment churn drivers",
    )

    # ========================================================
    # Problem 4
    # ========================================================

    top_qos_path = (
        project_root
        / "reports"
        / "region_qos_analysis"
        / "top_qos_risk_regions.csv"
    )

    top_qos = load_csv(
        top_qos_path,
        "Problem 4 region/QoS analysis",
    )

    # ========================================================
    # Problem 5
    # ========================================================

    threshold_path = (
        project_root
        / "reports"
        / "operational_threshold_analysis"
        / "existing_threshold_performance.csv"
    )

    threshold_df = load_csv(
        threshold_path,
        "Problem 5 threshold performance",
    )

    # ========================================================
    # Problem 6
    # ========================================================

    primary_actions_path = (
        project_root
        / "reports"
        / "retention_actions"
        / "primary_retention_action_by_segment.csv"
    )

    primary_actions = load_csv(
        primary_actions_path,
        "Problem 6 retention actions",
    )

    # ========================================================
    # Build consolidated outputs
    # ========================================================

    silent_metrics = (
        build_silent_churn_summary(
            silent_summary
        )
    )

    prioritization_metrics = (
        build_prioritization_summary(
            prioritization_summary
        )
    )

    headline_metrics = pd.concat(
        [
            silent_metrics,
            prioritization_metrics,
        ],
        ignore_index=True,
    )

    top_driver_summary = (
        build_top_driver_summary(
            top_drivers
        )
    )

    qos_summary = (
        build_qos_summary(
            top_qos
        )
    )

    threshold_summary = (
        build_threshold_summary(
            threshold_df
        )
    )

    retention_summary = (
        build_retention_action_summary(
            primary_actions
        )
    )

    executive_decisions = (
        build_executive_decision_table(
            silent_summary,
            prioritization_summary,
            threshold_df,
        )
    )

    final_strategy = (
        build_final_strategy_table(
            retention_summary
        )
    )

    # ========================================================
    # Save outputs
    # ========================================================

    headline_metrics.to_csv(
        output_dir
        / "executive_headline_metrics.csv",
        index=False,
    )

    executive_decisions.to_csv(
        output_dir
        / "executive_decision_summary.csv",
        index=False,
    )

    top_driver_summary.to_csv(
        output_dir
        / "final_top_churn_drivers_by_segment.csv",
        index=False,
    )

    qos_summary.to_csv(
        output_dir
        / "final_qos_risk_regions.csv",
        index=False,
    )

    threshold_summary.to_csv(
        output_dir
        / "final_operational_threshold_summary.csv",
        index=False,
    )

    final_strategy.to_csv(
        output_dir
        / "final_retention_strategy.csv",
        index=False,
    )

    # ========================================================
    # Final JSON
    # ========================================================

    final_summary = {
        "project":
            "ConnectTel Churn Prediction and Retention Strategy",

        "completed_business_problems": [
            "Silent churn analysis",
            "High-risk × high-value prioritization",
            "Segment-level churn-driver analysis",
            "Region/Circle × QoS churn analysis",
            "Operational threshold and retention-capacity analysis",
            "Driver-to-retention-action mapping",
            "Final business consolidation",
        ],

        "business_objective_status": {
            "identify_high_risk_customers":
                "Completed",

            "identify_silent_churn":
                "Completed",

            "prioritize_high_value_customers":
                "Completed",

            "understand_segment_drivers":
                "Completed",

            "assess_qos_by_region":
                "Completed",

            "evaluate_operational_threshold":
                "Completed",

            "define_targeted_retention_actions":
                "Completed",
        },

        "important_limitations": [
            (
                "Observed feature relationships are associations "
                "and should not automatically be interpreted as causal."
            ),
            (
                "Retention campaign uplift cannot be claimed until "
                "interventions are tested using controlled campaign results."
            ),
            (
                "The operational threshold should ultimately be selected "
                "using real retention-team capacity and intervention cost."
            ),
        ],

        "outputs": {
            "headline_metrics":
                "executive_headline_metrics.csv",

            "executive_decisions":
                "executive_decision_summary.csv",

            "segment_drivers":
                "final_top_churn_drivers_by_segment.csv",

            "qos_regions":
                "final_qos_risk_regions.csv",

            "threshold_summary":
                "final_operational_threshold_summary.csv",

            "final_retention_strategy":
                "final_retention_strategy.csv",
        },
    }

    with open(
        output_dir
        / "final_business_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            final_summary,
            file,
            indent=4,
            default=json_safe,
        )

    return final_summary