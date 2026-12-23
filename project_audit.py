from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


# ============================================================
# CONNECTTEL
# FINAL PROJECT VALIDATION / BUSINESS REQUIREMENT AUDIT
# ============================================================

def check_file(
    path: Path,
    requirement_name: str,
    file_type: str,
) -> dict[str, Any]:
    """
    Check whether one required output exists and contains data.
    """

    result = {
        "requirement": requirement_name,
        "file": str(path),
        "exists": False,
        "not_empty": False,
        "status": "FAIL",
        "details": "",
    }

    if not path.exists():
        result["details"] = "Required output file does not exist."
        return result

    result["exists"] = True

    try:
        if file_type == "csv":
            df = pd.read_csv(path)

            if df.empty:
                result["details"] = "CSV exists but contains no rows."
                return result

            result["not_empty"] = True
            result["status"] = "PASS"
            result["details"] = (
                f"CSV valid: {df.shape[0]} rows x "
                f"{df.shape[1]} columns."
            )

        elif file_type == "json":
            with open(
                path,
                "r",
                encoding="utf-8",
            ) as file:
                data = json.load(file)

            if not data:
                result["details"] = "JSON exists but is empty."
                return result

            result["not_empty"] = True
            result["status"] = "PASS"
            result["details"] = "JSON exists and contains data."

        else:
            result["details"] = (
                f"Unsupported audit file type: {file_type}"
            )

    except Exception as error:
        result["details"] = (
            f"File exists but could not be validated: {error}"
        )

    return result


def audit_required_outputs(
    project_root: Path,
) -> pd.DataFrame:
    """
    Validate all major outputs from Problems 1-7.
    """

    requirements = [
        (
            "Problem 1 - Silent churn summary",
            project_root
            / "reports"
            / "silent_churn_analysis"
            / "silent_churn_summary.json",
            "json",
        ),

        (
            "Problem 1 - Silent churn customers",
            project_root
            / "reports"
            / "silent_churn_analysis"
            / "silent_churn_customers.csv",
            "csv",
        ),

        (
            "Problem 2 - Customer prioritization summary",
            project_root
            / "reports"
            / "customer_prioritization"
            / "customer_prioritization_summary.json",
            "json",
        ),

        (
            "Problem 2 - P1 High Risk + High Value queue",
            project_root
            / "reports"
            / "customer_prioritization"
            / "p1_high_risk_high_value_customers.csv",
            "csv",
        ),

        (
            "Problem 3 - Segment churn rates",
            project_root
            / "reports"
            / "segment_churn_drivers"
            / "segment_churn_rates.csv",
            "csv",
        ),

        (
            "Problem 3 - Top segment churn drivers",
            project_root
            / "reports"
            / "segment_churn_drivers"
            / "top_segment_churn_drivers.csv",
            "csv",
        ),

        (
            "Problem 4 - Region churn summary",
            project_root
            / "reports"
            / "region_qos_analysis"
            / "region_churn_summary.csv",
            "csv",
        ),

        (
            "Problem 4 - Top QoS risk regions",
            project_root
            / "reports"
            / "region_qos_analysis"
            / "top_qos_risk_regions.csv",
            "csv",
        ),

        (
            "Problem 5 - Existing threshold performance",
            project_root
            / "reports"
            / "operational_threshold_analysis"
            / "existing_threshold_performance.csv",
            "csv",
        ),

        (
            "Problem 5 - Retention capacity lookup",
            project_root
            / "reports"
            / "operational_threshold_analysis"
            / "retention_capacity_lookup.csv",
            "csv",
        ),

        (
            "Problem 6 - Primary retention action by segment",
            project_root
            / "reports"
            / "retention_actions"
            / "primary_retention_action_by_segment.csv",
            "csv",
        ),

        (
            "Problem 6 - Segment retention recommendations",
            project_root
            / "reports"
            / "retention_actions"
            / "segment_retention_recommendations.csv",
            "csv",
        ),

        (
            "Problem 7 - Executive decision summary",
            project_root
            / "reports"
            / "final_business_summary"
            / "executive_decision_summary.csv",
            "csv",
        ),

        (
            "Problem 7 - Final retention strategy",
            project_root
            / "reports"
            / "final_business_summary"
            / "final_retention_strategy.csv",
            "csv",
        ),

        (
            "Problem 7 - Final business summary",
            project_root
            / "reports"
            / "final_business_summary"
            / "final_business_summary.json",
            "json",
        ),
    ]

    rows = []

    for (
        requirement,
        path,
        file_type,
    ) in requirements:
        rows.append(
            check_file(
                path=path,
                requirement_name=requirement,
                file_type=file_type,
            )
        )

    return pd.DataFrame(rows)


def audit_business_requirements(
    project_root: Path,
) -> pd.DataFrame:
    """
    Check whether original business requirements are covered
    by concrete project outputs.
    """

    checks = [
        {
            "business_requirement":
                "Identify customers likely to churn",

            "evidence_file":
                project_root
                / "outputs"
                / "customer_scoring"
                / "heldout_customer_churn_scores.csv",

            "business_status":
                "Covered by churn probability scoring",
        },

        {
            "business_requirement":
                "Identify silent churners",

            "evidence_file":
                project_root
                / "reports"
                / "silent_churn_analysis"
                / "silent_churn_customers.csv",

            "business_status":
                "Covered by silent churn analysis",
        },

        {
            "business_requirement":
                "Prioritize high-value churn-risk customers",

            "evidence_file":
                project_root
                / "reports"
                / "customer_prioritization"
                / "p1_high_risk_high_value_customers.csv",

            "business_status":
                "Covered by P1 retention queue",
        },

        {
            "business_requirement":
                "Understand churn drivers by customer segment",

            "evidence_file":
                project_root
                / "reports"
                / "segment_churn_drivers"
                / "top_segment_churn_drivers.csv",

            "business_status":
                "Covered by segment driver analysis",
        },

        {
            "business_requirement":
                "Assess QoS-related churn by region/circle",

            "evidence_file":
                project_root
                / "reports"
                / "region_qos_analysis"
                / "top_qos_risk_regions.csv",

            "business_status":
                "Covered by region/QoS analysis",
        },

        {
            "business_requirement":
                "Choose retention threshold based on operations",

            "evidence_file":
                project_root
                / "reports"
                / "operational_threshold_analysis"
                / "retention_capacity_lookup.csv",

            "business_status":
                "Covered by capacity/threshold analysis",
        },

        {
            "business_requirement":
                "Provide targeted retention recommendations",

            "evidence_file":
                project_root
                / "reports"
                / "retention_actions"
                / "segment_retention_recommendations.csv",

            "business_status":
                "Covered by driver-to-action mapping",
        },

        {
            "business_requirement":
                "Provide consolidated business summary",

            "evidence_file":
                project_root
                / "reports"
                / "final_business_summary"
                / "executive_decision_summary.csv",

            "business_status":
                "Covered by final business summary",
        },
    ]

    rows = []

    for check in checks:
        path = check["evidence_file"]

        exists = path.exists()

        rows.append(
            {
                "business_requirement":
                    check["business_requirement"],

                "evidence_file":
                    str(path),

                "exists":
                    exists,

                "status":
                    "PASS"
                    if exists
                    else "FAIL",

                "business_status":
                    (
                        check["business_status"]
                        if exists
                        else
                        "Required supporting output is missing"
                    ),
            }
        )

    return pd.DataFrame(rows)


def build_completion_summary(
    file_audit: pd.DataFrame,
    business_audit: pd.DataFrame,
) -> dict[str, Any]:
    """
    Determine final project completion status.
    """

    total_files = len(file_audit)

    passed_files = int(
        (
            file_audit["status"]
            == "PASS"
        ).sum()
    )

    failed_files = int(
        (
            file_audit["status"]
            == "FAIL"
        ).sum()
    )

    total_business = len(
        business_audit
    )

    passed_business = int(
        (
            business_audit["status"]
            == "PASS"
        ).sum()
    )

    failed_business = int(
        (
            business_audit["status"]
            == "FAIL"
        ).sum()
    )

    file_completion_rate = (
        passed_files / total_files
        if total_files > 0
        else 0
    )

    business_completion_rate = (
        passed_business / total_business
        if total_business > 0
        else 0
    )

    complete = (
        failed_files == 0
        and failed_business == 0
    )

    return {
        "project":
            "ConnectTel Churn Prediction and Retention Strategy",

        "file_audit": {
            "total_required_outputs":
                total_files,

            "passed":
                passed_files,

            "failed":
                failed_files,

            "completion_rate":
                file_completion_rate,
        },

        "business_requirement_audit": {
            "total_business_requirements":
                total_business,

            "passed":
                passed_business,

            "failed":
                failed_business,

            "completion_rate":
                business_completion_rate,
        },

        "project_complete":
            complete,

        "final_status":
            (
                "COMPLETE"
                if complete
                else "INCOMPLETE"
            ),

        "important_limitations": [
            (
                "Churn drivers identified from observational data "
                "must not be interpreted as proven causal effects."
            ),
            (
                "Real retention uplift cannot be claimed until "
                "campaign interventions are tested."
            ),
            (
                "The final operating threshold should use actual "
                "retention-team capacity and intervention cost."
            ),
            (
                "Model performance should be monitored when new "
                "customer data becomes available."
            ),
        ],
    }


def run_final_project_audit(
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

    # --------------------------------------------------------
    # File-level audit
    # --------------------------------------------------------

    file_audit = (
        audit_required_outputs(
            project_root
        )
    )

    # --------------------------------------------------------
    # Business requirement audit
    # --------------------------------------------------------

    business_audit = (
        audit_business_requirements(
            project_root
        )
    )

    # --------------------------------------------------------
    # Completion summary
    # --------------------------------------------------------

    completion_summary = (
        build_completion_summary(
            file_audit,
            business_audit,
        )
    )

    # --------------------------------------------------------
    # Failed-only views
    # --------------------------------------------------------

    failed_files = (
        file_audit.loc[
            file_audit[
                "status"
            ]
            == "FAIL"
        ]
        .copy()
    )

    failed_business = (
        business_audit.loc[
            business_audit[
                "status"
            ]
            == "FAIL"
        ]
        .copy()
    )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    file_audit.to_csv(
        output_dir
        / "required_output_audit.csv",
        index=False,
    )

    business_audit.to_csv(
        output_dir
        / "business_requirement_audit.csv",
        index=False,
    )

    failed_files.to_csv(
        output_dir
        / "failed_output_checks.csv",
        index=False,
    )

    failed_business.to_csv(
        output_dir
        / "failed_business_requirements.csv",
        index=False,
    )

    with open(
        output_dir
        / "final_project_audit.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            completion_summary,
            file,
            indent=4,
        )

    return completion_summary