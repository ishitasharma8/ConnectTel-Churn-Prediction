from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd


STAGES = [
    (1, "Data validation and raw preservation", "outputs/validation/validation_report.json"),
    (2, "Exploratory data analysis", "outputs/eda/eda_summary.json"),
    (3, "Feature engineering", "outputs/features/feature_manifest.json"),
    (3, "Leakage-safe preprocessing", "outputs/preprocessing/preprocessing_manifest.json"),
    (4, "Untuned model comparison", "outputs/models/model_training_manifest.json"),
    (5, "Training-only model tuning", "outputs/tuning/tuning_manifest.json"),
    (6, "Tuned-model evaluation", "outputs/final_evaluation/stage6_summary.json"),
    (7, "Probability calibration", "outputs/calibration/calibration_summary.json"),
    (8, "Training-derived threshold analysis", "outputs/threshold_analysis/threshold_summary.json"),
    (9, "Global model explainability", "outputs/explainability/explainability_summary.json"),
    (10, "Held-out customer scoring", "outputs/customer_scoring/scoring_summary.json"),
    (11, "Customer-level explanations", "outputs/customer_explanations/customer_explanation_summary.json"),
    (12, "Retention review framework", "outputs/retention_strategy/retention_strategy_summary.json"),
    (13, "Production-readiness validation", "outputs/production_readiness/production_readiness_summary.json"),
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_stage_registry(project_root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows = []
    summaries: dict[str, Any] = {}
    for sequence, name, relative_path in STAGES:
        path = project_root / relative_path
        if not path.exists():
            raise FileNotFoundError(f"Required prior-stage output missing: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        key = f"{sequence}:{name}"
        summaries[key] = payload
        rows.append(
            {
                "sequence": sequence,
                "stage_name": name,
                "status": "COMPLETE",
                "evidence_path": relative_path,
                "evidence_sha256": _sha256(path),
            }
        )
    return pd.DataFrame(rows), summaries


def _deliverable_inventory(project_root: Path) -> pd.DataFrame:
    rows = []
    for folder in ("outputs", "sql", "src"):
        for path in sorted((project_root / folder).rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if "final_handoff" in path.parts:
                # Exclude Stage 14's self-generated files to keep checksums stable.
                continue
            rows.append(
                {
                    "relative_path": path.relative_to(project_root).as_posix(),
                    "file_type": path.suffix.lower() or "no_extension",
                    "size_bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
    return pd.DataFrame(rows)


def _find_summary(summaries: dict[str, Any], stage_prefix: str) -> dict[str, Any]:
    for key, value in summaries.items():
        if key.startswith(stage_prefix):
            return value
    raise KeyError(f"Summary not found for {stage_prefix}")


def _render_report(
    registry: pd.DataFrame,
    summaries: dict[str, Any],
    inventory: pd.DataFrame,
) -> str:
    evaluation = _find_summary(summaries, "6:")
    calibration = _find_summary(summaries, "7:")
    explanations = _find_summary(summaries, "11:")
    retention = _find_summary(summaries, "12:")
    readiness = _find_summary(summaries, "13:")

    lines = [
        "# ConnectTel Churn Analytics — Final Technical Handoff",
        "",
        "## Scope and outcome",
        "",
        "The sequential ConnectTel churn workflow is complete through Stage 14. "
        "The project validates and prepares the supplied data, compares and tunes "
        "models, evaluates and calibrates the selected model, explains predictions, "
        "creates human-review retention queues, and establishes a monitoring baseline.",
        "",
        "No production deployment, automated customer contact, discount, offer, "
        "eligibility decision, or account change is authorized by this handoff.",
        "",
        "## Sequential stage registry",
        "",
        "| Sequence | Stage | Status | Evidence |",
        "|---:|---|---|---|",
    ]
    for row in registry.to_dict("records"):
        label = "3A" if row["sequence"] == 3 and row["stage_name"] == "Feature engineering" else (
            "3B" if row["sequence"] == 3 else str(row["sequence"])
        )
        lines.append(
            f"| {label} | {row['stage_name']} | {row['status']} | `{row['evidence_path']}` |"
        )

    evaluation_metrics = evaluation.get("metrics", evaluation)
    metric_lines = []
    for key, label in (
        ("roc_auc", "ROC AUC"),
        ("pr_auc", "PR AUC"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
    ):
        if key in evaluation_metrics:
            metric_lines.append(f"- {label}: `{evaluation_metrics[key]}`")
    lines.extend(
        [
            "",
            "## Recorded analytical results",
            "",
            *metric_lines,
            f"- Calibrated Brier score: `{calibration.get('calibrated_brier_score', 'recorded in Stage 7 output')}`",
            f"- Customers explained: `{explanations.get('customers_explained')}`",
            f"- Customers routed for review: `{retention.get('customers_routed_for_review')}`",
            f"- Production-readiness checks: `{readiness.get('checks_passed')}/{readiness.get('checks_total')}`",
            "",
            "These values are copied from existing stage summaries; Stage 14 does not "
            "recalculate or improve them.",
            "",
            "## Leakage and governance controls",
            "",
            "- `customer_id` is retained only for reattachment and audit output, not as a predictor.",
            "- The churn target is excluded from predictors.",
            "- Post-treatment or timing-unverified fields remain excluded from model predictors.",
            "- Preprocessing and resampling are fitted on training data only.",
            "- Threshold analysis uses training-derived out-of-fold predictions.",
            "- Gender, age, and region cannot determine automated retention routing.",
            "- SHAP explanations describe model behavior and are not causal evidence.",
            "",
            "## Evaluation limitation",
            "",
            "Stage 4 used the comparison test cohort before Stage 5 tuning, and Stage 6 "
            "reused that cohort. Therefore, Stage 6 is a comparison-test evaluation, not "
            "a pristine final holdout estimate. A fresh untouched temporal or external "
            "validation cohort is required before production approval.",
            "",
            "## Monitoring handoff",
            "",
            f"Stage 13 readiness status: `{readiness.get('readiness_status')}`. Its baseline "
            f"uses `{readiness.get('reference_rows')}` training-partition rows. No live "
            "production batch was supplied, so no production drift result or alert cutoff exists.",
            "",
            "## Required approvals before deployment",
            "",
            "1. Validate on a fresh untouched temporal or external cohort.",
            "2. Approve retention eligibility, treatment, cost, fairness, and contact policies.",
            "3. Define production drift and performance alert limits using observed operations.",
            "4. Establish outcome collection, rollback, access control, and audit ownership.",
            "5. Run controlled incremental-impact testing before scaling retention treatment.",
            "",
            "## Artifact inventory",
            "",
            f"The generated inventory records `{len(inventory)}` project deliverables with "
            "byte size and SHA-256 checksum in `handoff_artifact_inventory.csv`.",
        ]
    )
    return "\n".join(lines) + "\n"


def _write_sql(
    database_path: Path,
    sql_path: Path,
    registry: pd.DataFrame,
    inventory: pd.DataFrame,
    output_path: Path,
) -> None:
    with sqlite3.connect(database_path) as connection:
        connection.executescript(sql_path.read_text(encoding="utf-8"))
        registry.to_sql("final_stage_registry", connection, if_exists="append", index=False)
        inventory.to_sql("final_handoff_inventory", connection, if_exists="append", index=False)
        pd.read_sql_query(
            "SELECT * FROM final_stage_registry ORDER BY sequence, stage_name", connection
        ).to_csv(output_path, index=False)


def run_final_handoff(
    project_root: Path,
    database_path: Path,
    sql_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    registry, summaries = _load_stage_registry(project_root)
    inventory = _deliverable_inventory(project_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    registry.to_csv(output_dir / "stage_registry.csv", index=False)
    inventory.to_csv(output_dir / "handoff_artifact_inventory.csv", index=False)
    (output_dir / "CONNECTTEL_FINAL_TECHNICAL_HANDOFF.md").write_text(
        _render_report(registry, summaries, inventory), encoding="utf-8"
    )
    _write_sql(
        database_path,
        sql_path,
        registry,
        inventory,
        output_dir / "sql_stage_registry.csv",
    )

    summary = {
        "stage": "Stage 14 - Final technical documentation and handoff",
        "status": "COMPLETE",
        "prior_stage_entries_verified": int(len(registry)),
        "unique_numbered_prior_stages": sorted(registry["sequence"].unique().tolist()),
        "inventoried_deliverables": int(len(inventory)),
        "model_changed": False,
        "deployment_performed": False,
        "critical_limitation": (
            "Stage 6 reused the Stage 4 comparison test cohort; fresh temporal or "
            "external validation is required before production approval."
        ),
    }
    (output_dir / "final_handoff_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary