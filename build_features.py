import json
import sys

from src.config import (
    CSV_PATH,
    DATABASE_PATH,
    EDA_OUTPUT_DIR,
    FEATURE_OUTPUT_DIR,
    OUTPUT_DIR,
    PROJECT_ROOT,
)
from src.data_loader import load_churn_data
from src.feature_engineering import run_feature_preparation

def main() -> int:
    try:
        validation_path = OUTPUT_DIR / "validation_report.json"
        eda_summary_path = EDA_OUTPUT_DIR / "eda_summary.json"
        if not validation_path.exists():
            raise FileNotFoundError("Run Stage 1 with `python main.py` first.")
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        if validation.get("validation_status") != "PASS":
            raise RuntimeError("Stage 3 blocked because Stage 1 validation did not pass.")
        if not eda_summary_path.exists():
            raise FileNotFoundError("Run exploratory analysis with `python analyze_exploratory_data.py` first.")
        if not DATABASE_PATH.exists():
            raise FileNotFoundError("SQLite snapshot missing. Run Stage 1 first.")

        dataframe = load_churn_data(CSV_PATH)
        manifest = run_feature_preparation(
            dataframe,
            DATABASE_PATH,
            PROJECT_ROOT / "sql" / "03_prepare_features.sql",
            FEATURE_OUTPUT_DIR,
        )
        print("ConnectTel Stage 3 feature preparation completed.")
        print(f"Rows prepared: {manifest['row_count']:,}")
        print(f"Final predictors: {manifest['final_predictor_count']}")
        print(f"Outputs: {FEATURE_OUTPUT_DIR}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())