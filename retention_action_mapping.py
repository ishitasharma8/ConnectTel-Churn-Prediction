from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ============================================================
# CONNECTTEL
# DRIVER -> RETENTION ACTION MAPPING
# ============================================================

REQUIRED_COLUMNS = {
    "segment_column",
    "segment_value",
    "feature",
    "direction",
    "driver_rank",
    "driver_strength",
    "business_domain",
}

# ============================================================
# Retention-action policies
# ============================================================

ACTION_POLICY = {
    "Usage Behaviour": {
        "retention_action": (
            "Review usage decline and contact the customer before "
            "activity moves further away from ConnectTel."
        ),
        "business_team": (
            "Customer Experience & Retention"
        ),
        "intervention_type": (
            "Usage re-engagement"
        ),
        "recommended_next_step": (
            "Check recent usage trends and offer a plan or bundle "
            "better aligned with actual usage behaviour."
        ),
    },

    "Billing & Payment": {
        "retention_action": (
            "Investigate billing friction, payment difficulty, "
            "unexpected charges or plan-cost mismatch."
        ),
        "business_team": (
            "Billing / Customer Experience"
        ),
        "intervention_type": (
            "Billing and payment intervention"
        ),
        "recommended_next_step": (
            "Review recent billing history and offer an appropriate "
            "billing clarification, payment option or plan adjustment."
        ),
    },

    "Service / QoS": {
        "retention_action": (
            "Prioritize network-quality investigation for customers "
            "showing churn risk associated with service quality."
        ),
        "business_team": (
            "Network Operations & QoS"
        ),
        "intervention_type": (
            "Service-quality intervention"
        ),
        "recommended_next_step": (
            "Check dropped calls, network speed, outages or other "
            "available QoS indicators before retention outreach."
        ),
    },

    "Complaint / Service": {
        "retention_action": (
            "Prioritize unresolved or repeated service issues before "
            "offering commercial incentives."
        ),
        "business_team": (
            "Customer Experience & Retention"
        ),
        "intervention_type": (
            "Complaint-resolution intervention"
        ),
        "recommended_next_step": (
            "Review complaint history and resolution status, then "
            "close outstanding service issues with priority handling."
        ),
    },

    "Engagement": {
        "retention_action": (
            "Re-engage customers showing declining interaction with "
            "ConnectTel channels, campaigns or digital services."
        ),
        "business_team": (
            "Marketing & Customer Engagement"
        ),
        "intervention_type": (
            "Engagement recovery"
        ),
        "recommended_next_step": (
            "Use personalized communication or relevant loyalty "
            "offers rather than broad promotional messaging."
        ),
    },

    "Customer Value": {
        "retention_action": (
            "Prioritize commercially valuable customers for proactive "
            "retention before applying broad discounting."
        ),
        "business_team": (
            "Finance / Retention / Marketing"
        ),
        "intervention_type": (
            "Value-protection intervention"
        ),
        "recommended_next_step": (
            "Review ARPU/value contribution and route high-value "
            "customers into a higher-priority save workflow."
        ),
    },

    "Tenure / Lifecycle": {
        "retention_action": (
            "Use lifecycle-specific retention treatment because "
            "new and long-tenure customers may require different actions."
        ),
        "business_team": (
            "Customer Experience & Loyalty"
        ),
        "intervention_type": (
            "Lifecycle retention"
        ),
        "recommended_next_step": (
            "Use onboarding support for short-tenure customers and "
            "loyalty recognition for established customers where appropriate."
        ),
    },

    "Competitor": {
        "retention_action": (
            "Review plan competitiveness and value proposition for "
            "segments showing competitor-related churn signals."
        ),
        "business_team": (
            "Marketing & Product"
        ),
        "intervention_type": (
            "Competitive retention"
        ),
        "recommended_next_step": (
            "Compare current plan fit and available competitor-facing "
            "offers before making a targeted retention proposal."
        ),
    },

    "Other": {
        "retention_action": (
            "Review the identified feature before assigning a specific "
            "retention treatment."
        ),
        "business_team": (
            "Customer Experience & Analytics"
        ),
        "intervention_type": (
            "Analyst review"
        ),
        "recommended_next_step": (
            "Validate the feature's business meaning and confirm that "
            "the observed association is suitable for operational action."
        ),
    },
}


# ============================================================
# Utility functions
# ============================================================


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

    if pd.isna(value):
        return None

    return value


# ============================================================
# Validation
# ============================================================


def validate_driver_data(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Validate Problem 3 driver output.
    """

    if df.empty:
        raise ValueError(
            "top_segment_churn_drivers.csv is empty."
        )

    result = df.copy()

    result.columns = [
        str(column).strip()
        for column in result.columns
    ]

    missing = REQUIRED_COLUMNS.difference(
        result.columns
    )

    if missing:
        raise KeyError(
            "Required columns are missing from "
            "top_segment_churn_drivers.csv:\n"
            f"{sorted(missing)}"
        )

    result["driver_rank"] = pd.to_numeric(
        result["driver_rank"],
        errors="coerce",
    )

    if result["driver_rank"].isna().any():
        raise ValueError(
            "driver_rank contains missing or invalid values."
        )

    if "absolute_effect" in result.columns:
        result["absolute_effect"] = pd.to_numeric(
            result["absolute_effect"],
            errors="coerce",
        )

    return result


# ============================================================
# Action mapping
# ============================================================


def map_action_policy(
    row: pd.Series,
) -> pd.Series:
    """
    Map an already-detected business domain to a retention action.

    No churn reason is inferred here.
    """

    domain = str(
        row["business_domain"]
    ).strip()

    policy = ACTION_POLICY.get(
        domain,
        ACTION_POLICY["Other"],
    )

    return pd.Series(
        {
            "retention_action":
                policy["retention_action"],

            "business_team":
                policy["business_team"],

            "intervention_type":
                policy["intervention_type"],

            "recommended_next_step":
                policy["recommended_next_step"],
        }
    )


def build_action_mapping(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add operational retention recommendations to every
    segment-driver result.
    """

    result = df.copy()

    mapped = result.apply(
        map_action_policy,
        axis=1,
    )

    result = pd.concat(
        [
            result,
            mapped,
        ],
        axis=1,
    )

    return result


# ============================================================
# Priority logic
# ============================================================


def add_action_priority(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Determine recommendation priority using existing analytical
    strength and driver rank.

    No random weighting is used.
    """

    result = df.copy()

    result["action_priority"] = np.select(
        [
            (
                result["driver_rank"] == 1
            )
            & (
                result["driver_strength"].isin(
                    [
                        "Large separation",
                        "Moderate separation",
                    ]
                )
            ),

            (
                result["driver_rank"] <= 3
            )
            & (
                result["driver_strength"].isin(
                    [
                        "Large separation",
                        "Moderate separation",
                        "Small separation",
                    ]
                )
            ),
        ],
        [
            "Priority 1",
            "Priority 2",
        ],
        default="Priority 3",
    )

    result["action_priority_level"] = np.select(
        [
            result["action_priority"]
            == "Priority 1",

            result["action_priority"]
            == "Priority 2",
        ],
        [
            1,
            2,
        ],
        default=3,
    ).astype(int)

    return result


# ============================================================
# Segment recommendation summary
# ============================================================


def build_segment_recommendations(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Produce the most important operational recommendations
    for every segment.
    """

    if df.empty:
        return pd.DataFrame()

    result = (
        df.sort_values(
            by=[
                "segment_column",
                "segment_value",
                "action_priority_level",
                "driver_rank",
            ],
            ascending=[
                True,
                True,
                True,
                True,
            ],
        )
        .copy()
    )

    selected_columns = [
        "segment_column",
        "segment_value",
        "driver_rank",
        "feature",
        "business_domain",
        "direction",
        "driver_strength",
        "action_priority",
        "intervention_type",
        "retention_action",
        "recommended_next_step",
        "business_team",
    ]

    if "segment_churn_rate" in result.columns:
        selected_columns.insert(
            2,
            "segment_churn_rate",
        )

    if "absolute_effect" in result.columns:
        insert_position = (
            selected_columns.index(
                "direction"
            )
            + 1
        )

        selected_columns.insert(
            insert_position,
            "absolute_effect",
        )

    selected_columns = [
        column
        for column in selected_columns
        if column in result.columns
    ]

    return result[
        selected_columns
    ].reset_index(
        drop=True
    )


# ============================================================
# Primary recommendation
# ============================================================


def build_primary_segment_action(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Select one primary retention action per segment.

    The action is chosen deterministically from driver_rank = 1.
    """

    if df.empty:
        return pd.DataFrame()

    result = (
        df.sort_values(
            by=[
                "segment_column",
                "segment_value",
                "driver_rank",
            ]
        )
        .groupby(
            [
                "segment_column",
                "segment_value",
            ],
            as_index=False,
            dropna=False,
        )
        .first()
    )

    columns = [
        "segment_column",
        "segment_value",
        "feature",
        "business_domain",
        "direction",
        "driver_strength",
        "action_priority",
        "business_team",
        "intervention_type",
        "retention_action",
        "recommended_next_step",
    ]

    if "segment_churn_rate" in result.columns:
        columns.insert(
            2,
            "segment_churn_rate",
        )

    if "absolute_effect" in result.columns:
        columns.insert(
            columns.index(
                "direction"
            )
            + 1,
            "absolute_effect",
        )

    columns = [
        column
        for column in columns
        if column in result.columns
    ]

    return result[
        columns
    ]


# ============================================================
# Business-team summary
# ============================================================


def build_team_action_summary(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Show which teams own the largest number of retention actions.
    """

    if df.empty:
        return pd.DataFrame()

    summary = (
        df.groupby(
            [
                "business_team",
                "intervention_type",
                "action_priority",
            ],
            dropna=False,
        )
        .agg(
            recommended_actions=(
                "feature",
                "count",
            ),
            affected_segments=(
                "segment_value",
                "nunique",
            ),
        )
        .reset_index()
    )

    priority_order = {
        "Priority 1": 1,
        "Priority 2": 2,
        "Priority 3": 3,
    }

    summary[
        "_priority_order"
    ] = (
        summary[
            "action_priority"
        ]
        .map(
            priority_order
        )
        .fillna(99)
    )

    summary = (
        summary.sort_values(
            by=[
                "_priority_order",
                "recommended_actions",
            ],
            ascending=[
                True,
                False,
            ],
        )
        .drop(
            columns=[
                "_priority_order"
            ]
        )
        .reset_index(
            drop=True
        )
    )

    return summary


# ============================================================
# Domain summary
# ============================================================


def build_domain_action_summary(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Summarize how frequently each business driver domain appears.
    """

    if df.empty:
        return pd.DataFrame()

    summary = (
        df.groupby(
            "business_domain",
            dropna=False,
        )
        .agg(
            driver_occurrences=(
                "feature",
                "count",
            ),
            affected_segments=(
                "segment_value",
                "nunique",
            ),
            strongest_driver_rank=(
                "driver_rank",
                "min",
            ),
        )
        .reset_index()
        .sort_values(
            by=[
                "driver_occurrences",
                "affected_segments",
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

    return summary


# ============================================================
# Main runner
# ============================================================


def run_retention_action_mapping(
    driver_df: pd.DataFrame,
    output_dir: str | Path,
) -> dict[str, Any]:
    """
    Run complete driver -> retention action mapping.
    """

    output_dir = Path(
        output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Validate Problem 3 output
    # --------------------------------------------------------

    df = validate_driver_data(
        driver_df
    )

    # --------------------------------------------------------
    # Map driver domains to retention actions
    # --------------------------------------------------------

    df = build_action_mapping(
        df
    )

    # --------------------------------------------------------
    # Add action priority
    # --------------------------------------------------------

    df = add_action_priority(
        df
    )

    # --------------------------------------------------------
    # Build business outputs
    # --------------------------------------------------------

    segment_recommendations = (
        build_segment_recommendations(
            df
        )
    )

    primary_actions = (
        build_primary_segment_action(
            df
        )
    )

    team_summary = (
        build_team_action_summary(
            df
        )
    )

    domain_summary = (
        build_domain_action_summary(
            df
        )
    )

    # --------------------------------------------------------
    # Save full action mapping
    # --------------------------------------------------------

    df.to_csv(
        output_dir
        / "all_driver_retention_actions.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Save segment recommendations
    # --------------------------------------------------------

    segment_recommendations.to_csv(
        output_dir
        / "segment_retention_recommendations.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Save primary action per segment
    # --------------------------------------------------------

    primary_actions.to_csv(
        output_dir
        / "primary_retention_action_by_segment.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Save team-level action summary
    # --------------------------------------------------------

    team_summary.to_csv(
        output_dir
        / "retention_actions_by_business_team.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Save domain summary
    # --------------------------------------------------------

    domain_summary.to_csv(
        output_dir
        / "retention_action_domain_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Metadata summary
    # --------------------------------------------------------

    priority_counts = (
        df[
            "action_priority"
        ]
        .value_counts()
        .to_dict()
    )

    summary = {
        "analysis":
            "ConnectTel Driver to Retention Action Mapping",

        "source":
            "Problem 3 - top_segment_churn_drivers.csv",

        "total_driver_records":
            int(
                len(df)
            ),

        "segments_analyzed":
            int(
                df[
                    [
                        "segment_column",
                        "segment_value",
                    ]
                ]
                .drop_duplicates()
                .shape[0]
            ),

        "business_domains_found":
            sorted(
                df[
                    "business_domain"
                ]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            ),

        "priority_counts": {
            key:
                int(value)
            for key, value
            in priority_counts.items()
        },

        "priority_logic": {
            "Priority 1":
                (
                    "Rank 1 driver with moderate or large "
                    "segment separation"
                ),

            "Priority 2":
                (
                    "Top 3 driver with at least small "
                    "segment separation"
                ),

            "Priority 3":
                (
                    "Remaining supporting driver findings"
                ),
        },

        "interpretation_warning":
            (
                "Retention actions are mapped from observed "
                "driver associations. The analysis does not "
                "claim that any feature is proven to cause churn."
            ),

        "outputs": {
            "all_actions":
                "all_driver_retention_actions.csv",

            "segment_recommendations":
                "segment_retention_recommendations.csv",

            "primary_segment_action":
                "primary_retention_action_by_segment.csv",

            "business_team_summary":
                "retention_actions_by_business_team.csv",

            "domain_summary":
                "retention_action_domain_summary.csv",
        },
    }

    with open(
        output_dir
        / "retention_action_summary.json",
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