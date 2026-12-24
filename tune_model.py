import json
import sys

from src.config import (
    DATABASE_PATH,
    FEATURE_OUTPUT_DIR,
    PREPROCESSING_OUTPUT_DIR,
    PROJECT_ROOT,
    TUNING_OUTPUT_DIR,
)
from src.model_tuning import run_model_tuning

def main() -> int:
    try:
        manifest = run_model_tuning(
            FEATURE_OUTPUT_DIR / "prepared_churn_features.csv",
            PREPROCESSING_OUTPUT_DIR / "preprocessing_manifest.json",
            DATABASE_PATH,
            PROJECT_ROOT / "sql" / "06_model_tuning.sql",
            TUNING_OUTPUT_DIR,
        )
        print("ConnectTel Stage 5 cross-validated tuning completed.")
        print(f"Training rows: {manifest['training_rows']:,}")
        print(f"Test rows used: {manifest['test_rows_used']}")
        print(f"Leading tuned candidate: {manifest['leading_tuned_candidate']}")
        print(f"Outputs: {TUNING_OUTPUT_DIR}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())