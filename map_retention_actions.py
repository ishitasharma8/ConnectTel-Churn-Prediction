from pathlib import Path

import pandas as pd

from src.retention_action_mapping import (
    run_retention_action_mapping,
)

# ============================================================
# CONNECTTEL
# RETENTION ACTION MAPPING RUNNER
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
)


DRIVER_FILE = (
    PROJECT_ROOT
    / "reports"
    / "segment_churn_drivers"
    / "top_segment_churn_drivers.csv"
)


OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "retention_actions"
)


def load_driver_data() -> pd.DataFrame:
    """
    Load Problem 3 top churn-driver output.
    """

    if not DRIVER_FILE.exists():
        raise FileNotFoundError(
            "\nProblem 3 driver output was not found.\n\n"
            "Expected file:\n"
            f"{DRIVER_FILE}\n\n"
            "Run the segment churn-driver analysis first."
        )

    df = pd.read_csv(
        DRIVER_FILE
    )

    if df.empty:
        raise ValueError(
            "top_segment_churn_drivers.csv is empty."
        )

    return df


def print_summary(
    results: dict,
) -> None:

    print()
    print("=" * 80)

    print(
        "CONNECTTEL - DRIVER -> RETENTION ACTION MAPPING"
    )

    print("=" * 80)

    print()

    print(
        f"Driver records analyzed : "
        f"{results['total_driver_records']:,}"
    )

    print(
        f"Segments analyzed       : "
        f"{results['segments_analyzed']:,}"
    )

    print()

    print(
        "BUSINESS DOMAINS FOUND"
    )

    print("-" * 80)

    for domain in (
        results[
            "business_domains_found"
        ]
    ):
        print(
            f"- {domain}"
        )

    print()

    print(
        "ACTION PRIORITIES"
    )

    print("-" * 80)

    priority_counts = (
        results[
            "priority_counts"
        ]
    )

    for priority in [
        "Priority 1",
        "Priority 2",
        "Priority 3",
    ]:

        count = int(
            priority_counts.get(
                priority,
                0,
            )
        )

        print(
            f"{priority:<15}: {count:,}"
        )

    print()

    print(
        "OUTPUT DIRECTORY"
    )

    print("-" * 80)

    print(
        OUTPUT_DIR
    )

    print()

    print(
        "GENERATED FILES"
    )

    print("-" * 80)

    for (
        key,
        filename,
    ) in (
        results[
            "outputs"
        ].items()
    ):

        print(
            f"{key:<28}: {filename}"
        )

    print()

    print("=" * 80)


def main() -> None:

    print()

    print(
        "Loading segment-level churn drivers..."
    )

    driver_df = (
        load_driver_data()
    )

    print(
        f"Loaded {len(driver_df):,} driver records."
    )

    print()

    print(
        "Mapping churn drivers to retention actions..."
    )

    results = (
        run_retention_action_mapping(
            driver_df=driver_df,
            output_dir=OUTPUT_DIR,
        )
    )

    print_summary(
        results
    )


if __name__ == "__main__":
    main()