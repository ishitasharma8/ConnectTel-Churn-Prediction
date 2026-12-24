from pathlib import Path
import pandas as pd
from src.segment_churn_drivers import (
    run_segment_churn_driver_analysis,
)

# ============================================================
# CONNECTTEL
# SEGMENT CHURN DRIVER ANALYSIS RUNNER
# ============================================================


# ------------------------------------------------------------
# PROJECT PATHS
# ------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "telecom_churn.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "segment_churn_drivers"
)

# ------------------------------------------------------------
# LOAD DATASET
# ------------------------------------------------------------

def load_dataset() -> pd.DataFrame:
    """
    Load the original ConnectTel telecom churn dataset.
    """

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "\ntelecom_churn.csv was not found.\n\n"
            f"Expected location:\n{DATA_FILE}\n"
        )

    df = pd.read_csv(DATA_FILE)

    if df.empty:
        raise ValueError(
            "telecom_churn.csv is empty."
        )

    return df


# ------------------------------------------------------------
# PRINT RESULTS
# ------------------------------------------------------------

def print_results(results: dict) -> None:
    """
    Print a simple execution summary.
    """

    print()
    print("=" * 78)
    print("CONNECTTEL - SEGMENT-LEVEL CHURN DRIVER ANALYSIS")
    print("=" * 78)

    print()
    print("Analysis completed successfully.")

    print()
    print("Output directory:")
    print(OUTPUT_DIR)

    print()
    print("Returned analysis sections:")

    if isinstance(results, dict):
        for key in results.keys():
            print(f"  - {key}")
    else:
        print("  Analysis function completed.")

    print()
    print("=" * 78)


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def main() -> None:

    print()
    print("Loading ConnectTel dataset...")

    print(f"Project root : {PROJECT_ROOT}")
    print(f"Dataset path : {DATA_FILE}")

    df = load_dataset()

    print(
        f"Dataset loaded successfully: "
        f"{df.shape[0]:,} rows × {df.shape[1]} columns"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("Running segment-level churn driver analysis...")

    results = run_segment_churn_driver_analysis(
        df=df,
        output_dir=OUTPUT_DIR,
    )

    print_results(results)


# ------------------------------------------------------------
# ENTRY POINT
# ------------------------------------------------------------

if __name__ == "__main__":
    main()