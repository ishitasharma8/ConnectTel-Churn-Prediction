import sys
from src.config import DATABASE_PATH, FEATURE_OUTPUT_DIR, PROJECT_ROOT, TUNING_OUTPUT_DIR
from src.model_evaluation import run_final_evaluation

def main() -> int:
    try:
        output_dir = PROJECT_ROOT / "outputs" / "final_evaluation"
        summary = run_final_evaluation(
            FEATURE_OUTPUT_DIR / "prepared_churn_features.csv",
            TUNING_OUTPUT_DIR / "artifacts" / "tuned_catboost.joblib",
            DATABASE_PATH,
            PROJECT_ROOT / "sql" / "07_tuned_model_evaluation.sql",
            output_dir,
        )
        metrics = summary["metrics"]
        print("ConnectTel Stage 6 tuned-model evaluation completed.")
        print(f"Test rows: {metrics['test_rows']:,}")
        print(f"PR-AUC: {metrics['pr_auc']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"Outputs: {output_dir}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())