import json
import sys

from src.config import (
    DATABASE_PATH,
    FEATURE_OUTPUT_DIR,
    PREPROCESSING_OUTPUT_DIR,
    PROJECT_ROOT,
)
from src.preprocessing import run_preprocessing

def main() -> int:
    try:
        feature_manifest_path = FEATURE_OUTPUT_DIR / "feature_manifest.json"
        if not feature_manifest_path.exists():
            raise FileNotFoundError(
                "Run feature engineering with `python build_features.py` first."
            )
        feature_manifest = json.loads(
            feature_manifest_path.read_text(encoding="utf-8")
        )
        if not feature_manifest.get("quality_checks", {}).get("target_unchanged"):
            raise RuntimeError("Preprocessing blocked: Stage 3 feature checks failed.")
        if not DATABASE_PATH.exists():
            raise FileNotFoundError("SQLite snapshot missing. Run Stage 1 first.")

        manifest = run_preprocessing(
            FEATURE_OUTPUT_DIR / "prepared_churn_features.csv",
            DATABASE_PATH,
            PROJECT_ROOT / "sql" / "04_preprocessing_audit.sql",
            PREPROCESSING_OUTPUT_DIR,
        )
        print("ConnectTel Stage 3B preprocessing completed.")
        print(f"Training rows: {manifest['split']['train_rows']:,}")
        print(f"Test rows: {manifest['split']['test_rows']:,}")
        print(
            "Resampled training rows: "
            f"{manifest['resampling']['resampled_train_rows']:,}"
        )
        print(
            "Transformed features: "
            f"{manifest['transformations']['transformed_feature_count']}"
        )
        print(f"Outputs: {PREPROCESSING_OUTPUT_DIR}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())