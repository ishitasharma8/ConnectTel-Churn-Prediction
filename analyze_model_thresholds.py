import sys

from src.config import DATABASE_PATH, FEATURE_OUTPUT_DIR, PROJECT_ROOT, TUNING_OUTPUT_DIR
from src.threshold_analysis import run_threshold_analysis


def main() -> int:
    try:
        output_dir = PROJECT_ROOT / "outputs" / "threshold_analysis"
        summary = run_threshold_analysis(
            FEATURE_OUTPUT_DIR / "prepared_churn_features.csv",
            TUNING_OUTPUT_DIR / "artifacts" / "tuned_catboost.joblib",
            PROJECT_ROOT / "outputs" / "calibration" / "calibrated_catboost.joblib",
            DATABASE_PATH,
            PROJECT_ROOT / "sql" / "09_threshold_analysis.sql",
            output_dir,
        )
        print("ConnectTel Stage 8 threshold analysis completed.")
        print(f"Statistical candidate: {summary['candidate_threshold']:.6f}")
        print("Status: not approved as a business threshold")
        print(f"Outputs: {output_dir}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
