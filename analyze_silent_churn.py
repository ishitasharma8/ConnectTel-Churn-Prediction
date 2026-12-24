from pathlib import Path
import pandas as pd
from src.silent_churn_analysis import (
    run_silent_churn_analysis,
)

# ============================================================
# CONNECTTEL - SILENT CHURN ANALYSIS RUNNER
# ============================================================


PROJECT_ROOT = Path(__file__).resolve().parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "telecom_churn.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "silent_churn_analysis"
)


def load_dataset() -> pd.DataFrame:
    """
    Load the original ConnectTel churn dataset.
    """

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "ConnectTel dataset was not found.\n"
            f"Expected path:\n{DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    if df.empty:
        raise ValueError(
            "telecom_churn.csv is empty."
        )

    return df


def print_summary(
    results: dict,
) -> None:
    """
    Print the main business results after analysis.
    """

    summary = results["summary"]

    print()
    print("=" * 70)
    print("CONNECTTEL - SILENT CHURN ANALYSIS")
    print("=" * 70)

    print(
        f"Total customers             : "
        f"{summary['total_customers']:,}"
    )

    print(
        f"Total churners              : "
        f"{summary['total_churners']:,}"
    )

    print(
        f"Silent churners             : "
        f"{summary['silent_churners']:,}"
    )

    print(
        f"Churners with complaints    : "
        f"{summary['churners_with_complaints']:,}"
    )

    overall_rate = (
        summary["overall_churn_rate"]
    )

    silent_base_rate = (
        summary[
            "silent_churn_rate_customer_base"
        ]
    )

    silent_share = (
        summary[
            "silent_share_of_all_churners"
        ]
    )

    if overall_rate is not None:
        print(
            f"Overall churn rate          : "
            f"{overall_rate:.2%}"
        )

    if silent_base_rate is not None:
        print(
            f"Silent churn / customer base: "
            f"{silent_base_rate:.2%}"
        )

    if silent_share is not None:
        print(
            f"Silent share of all churn   : "
            f"{silent_share:.2%}"
        )

    print()
    print("Complaint columns used:")

    complaint_columns = (
        results["metadata"][
            "complaint_columns_used"
        ]
    )

    for column in complaint_columns:
        print(f"  - {column}")

    ignored = (
        results["metadata"][
            "complaint_columns_ignored"
        ]
    )

    if ignored:
        print()
        print(
            "Complaint-related columns ignored "
            "because they were not valid activity/count fields:"
        )

        for column in ignored:
            print(f"  - {column}")

    high_value = (
        results["high_value_analysis"]
    )

    print()
    print("High-value silent churn analysis:")

    if high_value.get(
        "value_analysis_available"
    ):
        print(
            f"  Value column              : "
            f"{high_value['value_column_used']}"
        )

        print(
            f"  High-value threshold      : "
            f"{high_value['high_value_threshold']:.2f}"
        )

        print(
            f"  High-value silent churners: "
            f"{high_value['high_value_silent_churners']:,}"
        )

    else:
        print(
            "  Not calculated because the dataset "
            "does not contain a defensible numeric "
            "ARPU/CLV/customer-value/revenue field."
        )

    print()
    print("Reports saved to:")
    print(OUTPUT_DIR)

    print()
    print("Generated outputs:")

    for output_name, filename in (
        results["outputs"].items()
    ):
        print(
            f"  - {output_name}: {filename}"
        )

    print("=" * 70)


def main() -> None:
    df = load_dataset()

    print(
        f"Loaded telecom_churn.csv: "
        f"{df.shape[0]:,} rows x "
        f"{df.shape[1]} columns"
    )

    results = run_silent_churn_analysis(
        df=df,
        output_dir=OUTPUT_DIR,
    )

    print_summary(results)


if __name__ == "__main__":
    main()