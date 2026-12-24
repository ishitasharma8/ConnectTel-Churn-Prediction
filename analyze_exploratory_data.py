import json
import sys

from src.config import (
    CSV_PATH,
    DATABASE_PATH,
    EDA_OUTPUT_DIR,
    OUTPUT_DIR,
    PROJECT_ROOT,
)
from src.data_loader import load_churn_data
from src.eda import run_eda


def main() -> int:
    try:
        validation_path = OUTPUT_DIR / "validation_report.json"
        if not validation_path.exists():
            raise FileNotFoundError("Run Stage 1 with `python main.py` before EDA.")
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        if validation.get("validation_status") != "PASS":
            raise RuntimeError("EDA blocked because Stage 1 validation did not pass.")
        if not DATABASE_PATH.exists():
            raise FileNotFoundError("SQLite snapshot missing. Run `python main.py` first.")

        dataframe = load_churn_data(CSV_PATH)
        summary = run_eda(
            dataframe,
            DATABASE_PATH,
            PROJECT_ROOT / "sql" / "02_eda_queries.sql",
            EDA_OUTPUT_DIR,
        )
        print("ConnectTel Stage 2 EDA completed.")
        print(f"Rows analyzed: {summary['row_count']:,}")
        print(f"Reports: {EDA_OUTPUT_DIR}")
        print(f"Figures: {EDA_OUTPUT_DIR / 'figures'}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())