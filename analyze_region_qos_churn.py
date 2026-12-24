from pathlib import Path
import pandas as pd
from src.region_qos_churn_analysis import (
    run_region_qos_analysis,
)

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
)

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "telecom_churn.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "region_qos_analysis"
)


def load_dataset() -> pd.DataFrame:

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "\ntelecom_churn.csv not found.\n\n"
            "Expected path:\n"
            f"{DATA_FILE}"
        )

    df = pd.read_csv(
        DATA_FILE
    )

    if df.empty:
        raise ValueError(
            "telecom_churn.csv is empty."
        )

    return df


def print_summary(
    results: dict,
) -> None:

    print()
    print("=" * 78)
    print(
        "CONNECTTEL - REGION/CIRCLE × QOS CHURN ANALYSIS"
    )
    print("=" * 78)

    print()

    print(
        f"Total customers     : "
        f"{results['total_customers']:,}"
    )

    print(
        f"Overall churn rate  : "
        f"{results['overall_churn_rate']:.2%}"
    )

    print()
    print(
        "REGION COLUMNS DETECTED"
    )
    print("-" * 78)

    for column in (
        results[
            "region_columns_detected"
        ]
    ):
        print(
            f"- {column}"
        )

    print()
    print(
        "QOS COLUMNS DETECTED"
    )
    print("-" * 78)

    for column in (
        results[
            "qos_columns_detected"
        ]
    ):
        print(
            f"- {column}"
        )

    print()
    print(
        "OUTPUT DIRECTORY"
    )
    print("-" * 78)

    print(
        OUTPUT_DIR
    )

    print()
    print(
        "GENERATED FILES"
    )
    print("-" * 78)

    for (
        key,
        value,
    ) in (
        results[
            "outputs"
        ].items()
    ):

        print(
            f"{key:<26}: {value}"
        )

    print()
    print("=" * 78)


def main() -> None:

    print()
    print(
        "Loading ConnectTel dataset..."
    )

    df = load_dataset()

    print(
        f"Loaded {df.shape[0]:,} rows "
        f"x {df.shape[1]} columns."
    )

    print()
    print(
        "Running region/circle × QoS analysis..."
    )

    results = run_region_qos_analysis(
        df=df,
        output_dir=OUTPUT_DIR,
    )

    print_summary(
        results
    )


if __name__ == "__main__":
    main()