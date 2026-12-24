import json
import sys

from src.config import (
    DATABASE_PATH,
    MODEL_OUTPUT_DIR,
    PREPROCESSING_OUTPUT_DIR,
    PROJECT_ROOT,
)
from src.model_training import run_model_training

def main() -> int:
    try:
        preprocessing_manifest_path = (
            PREPROCESSING_OUTPUT_DIR / "preprocessing_manifest.json"
        )
        if not preprocessing_manifest_path.exists():
            raise FileNotFoundError(
                "Run Stage 3B with `python preprocess_data.py` first."
            )
        preprocessing_manifest = json.loads(
            preprocessing_manifest_path.read_text(encoding="utf-8")
        )
        if preprocessing_manifest.get("split", {}).get("train_test_overlap") != 0:
            raise RuntimeError("Stage 4 blocked because Stage 3B leakage checks failed.")
        if not DATABASE_PATH.exists():
            raise FileNotFoundError("SQLite database is missing. Run Stage 1 first.")

        manifest = run_model_training(
            PREPROCESSING_OUTPUT_DIR,
            DATABASE_PATH,
            PROJECT_ROOT / "sql" / "05_model_evaluation.sql",
            MODEL_OUTPUT_DIR,
        )
        print("ConnectTel Stage 4 model comparison completed.")
        print(f"Models compared: {len(manifest['models_compared'])}")
        print(f"Leading untuned candidate: {manifest['leading_untuned_candidate']}")
        print(f"Outputs: {MODEL_OUTPUT_DIR}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())