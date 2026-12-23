from pathlib import Path

import pandas as pd


def _require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required input file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a file but found: {path}")


def load_churn_data(path: Path) -> pd.DataFrame:
    _require_file(path)
    try:
        dataframe = pd.read_csv(path, low_memory=False)
    except (UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise ValueError(f"Could not parse CSV file {path}: {exc}") from exc

    if dataframe.empty:
        raise ValueError(f"CSV file contains no records: {path}")
    return dataframe


def load_data_definition(path: Path) -> pd.DataFrame:
    _require_file(path)
    try:
        definition = pd.read_excel(path, sheet_name=0)
    except (ValueError, ImportError) as exc:
        raise ValueError(f"Could not read Excel definition {path}: {exc}") from exc

    required = {"Column Name", "Description", "Business Meaning"}
    missing = required.difference(definition.columns)
    if missing:
        raise ValueError(
            "Data Definition is missing required columns: "
            + ", ".join(sorted(missing))
        )
    return definition

