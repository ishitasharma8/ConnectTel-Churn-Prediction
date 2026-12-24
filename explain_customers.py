import sys
from src.config import CSV_PATH, DATABASE_PATH, FEATURE_OUTPUT_DIR, PROJECT_ROOT, TUNING_OUTPUT_DIR
from src.customer_explanations import run_customer_explanations

def main() -> int:
    try:
        output_dir = PROJECT_ROOT / "outputs" / "customer_explanations"
        summary = run_customer_explanations(
            CSV_PATH,
            FEATURE_OUTPUT_DIR / "prepared_churn_features.csv",
            TUNING_OUTPUT_DIR / "artifacts" / "tuned_catboost.joblib",
            PROJECT_ROOT / "outputs" / "calibration" / "calibrated_catboost.joblib",
            DATABASE_PATH,
            PROJECT_ROOT / "sql" / "12_customer_explanations.sql",
            output_dir,
        )
        print("ConnectTel Stage 11 customer explanations completed.")
        print(f"Customers explained: {summary['customers_explained']:,}")
        print(f"Drivers per customer: {summary['drivers_per_customer']}")
        print(f"Outputs: {output_dir}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())