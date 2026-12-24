import sys
from src.config import CSV_PATH, DATABASE_PATH, FEATURE_OUTPUT_DIR, PROJECT_ROOT
from src.customer_scoring import run_customer_scoring

def main() -> int:
    try:
        output_dir = PROJECT_ROOT / "outputs" / "customer_scoring"
        summary = run_customer_scoring(
            CSV_PATH,
            FEATURE_OUTPUT_DIR / "prepared_churn_features.csv",
            PROJECT_ROOT / "outputs" / "calibration" / "calibrated_catboost.joblib",
            DATABASE_PATH,
            PROJECT_ROOT / "sql" / "11_customer_scoring.sql",
            output_dir,
        )
        print("ConnectTel Stage 10 customer scoring completed.")
        print(f"Customers scored: {summary['customers_scored']:,}")
        print(f"Mean probability: {summary['mean_probability']:.6f}")
        print(f"Outputs: {output_dir}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())