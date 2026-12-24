import sys
from src.config import DATABASE_PATH, FEATURE_OUTPUT_DIR, PROJECT_ROOT, TUNING_OUTPUT_DIR
from src.probability_calibration import run_probability_calibration

def main() -> int:
    try:
        output_dir = PROJECT_ROOT / "outputs" / "calibration"
        summary = run_probability_calibration(
            FEATURE_OUTPUT_DIR / "prepared_churn_features.csv",
            TUNING_OUTPUT_DIR / "artifacts" / "tuned_catboost.joblib",
            DATABASE_PATH,
            PROJECT_ROOT / "sql" / "08_probability_calibration.sql",
            output_dir,
        )
        print("ConnectTel Stage 7 probability calibration completed.")
        print(f"Raw Brier score: {summary['raw_brier_score']:.6f}")
        print(f"Calibrated Brier score: {summary['calibrated_brier_score']:.6f}")
        print(f"Brier score improved: {summary['brier_score_improved']}")
        print(f"Outputs: {output_dir}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())