import json
import sys
from pathlib import Path

from src.config import (
    CSV_PATH,
    DATABASE_PATH,
    DATA_DEFINITION_PATH,
    OUTPUT_DIR,
    PROJECT_ROOT,
)
from src.data_loader import load_churn_data, load_data_definition
from src.data_validation import validate_data
from src.database import create_raw_snapshot

def main() -> int:
    try:
        churn_data = load_churn_data(CSV_PATH)
        data_definition = load_data_definition(DATA_DEFINITION_PATH)
        report = validate_data(churn_data, data_definition)

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        report_path = OUTPUT_DIR / "validation_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        create_raw_snapshot(
            churn_data,
            PROJECT_ROOT / "sql" / "01_create_raw_table.sql",
            DATABASE_PATH,
        )

        print("ConnectTel raw-data validation completed.")
        print(f"Status: {report['validation_status']}")
        print(f"Rows: {report['row_count']:,}")
        print(f"Columns: {report['column_count']}")
        print(f"Validation report: {report_path}")
        print(f"SQLite snapshot: {DATABASE_PATH}")
        return 0 if report["validation_status"] == "PASS" else 1
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())