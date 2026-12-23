import sqlite3
from pathlib import Path

import pandas as pd


def create_raw_snapshot(df: pd.DataFrame, ddl_path: Path, database_path: Path) -> None:
    if not ddl_path.exists():
        raise FileNotFoundError(f"SQL schema file not found: {ddl_path}")

    sql = ddl_path.read_text(encoding="utf-8")
    database_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(database_path) as connection:
        connection.executescript(sql)
        connection.execute("DELETE FROM raw_telecom_churn")
        df.to_sql("raw_telecom_churn", connection, if_exists="append", index=False)
        loaded_count = connection.execute(
            "SELECT COUNT(*) FROM raw_telecom_churn"
        ).fetchone()[0]

    if loaded_count != len(df):
        raise RuntimeError(
            f"SQLite row-count mismatch: CSV={len(df)}, SQLite={loaded_count}"
        )

