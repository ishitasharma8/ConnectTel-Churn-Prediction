import sys
from src.config import DATABASE_PATH, FEATURE_OUTPUT_DIR, PROJECT_ROOT, TUNING_OUTPUT_DIR
from src.model_explainability import run_model_explainability

def main() -> int:
    try:
        output_dir = PROJECT_ROOT / "outputs" / "explainability"
        summary = run_model_explainability(
            FEATURE_OUTPUT_DIR / "prepared_churn_features.csv",
            TUNING_OUTPUT_DIR / "artifacts" / "tuned_catboost.joblib",
            PROJECT_ROOT / "outputs" / "calibration" / "calibrated_catboost.joblib",
            DATABASE_PATH,
            PROJECT_ROOT / "sql" / "10_model_explainability.sql",
            output_dir,
        )
        print("ConnectTel Stage 9 explainability completed.")
        print("Top permutation features:")
        for item in summary["top_permutation_features"][:5]:
            print(f"- {item['feature']}: {item['importance']:.6f}")
        print(f"Outputs: {output_dir}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())