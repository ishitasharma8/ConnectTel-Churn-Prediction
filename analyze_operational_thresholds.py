from pathlib import Path

import pandas as pd

from src.operational_threshold_analysis import (
    run_operational_threshold_analysis,
)

# ============================================================
# CONNECTTEL
# OPERATIONAL THRESHOLD ANALYSIS RUNNER
# ============================================================


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
)


SCORING_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "customer_scoring"
    / "heldout_customer_churn_scores.csv"
)


RAW_DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "telecom_churn.csv"
)


OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "operational_threshold_analysis"
)


def load_scoring_data() -> pd.DataFrame:

    if not SCORING_FILE.exists():
        raise FileNotFoundError(
            "\nCustomer scoring file was not found.\n\n"
            "Expected path:\n"
            f"{SCORING_FILE}"
        )

    df = pd.read_csv(
        SCORING_FILE
    )

    if df.empty:
        raise ValueError(
            "heldout_customer_churn_scores.csv is empty."
        )

    return df


def load_raw_data() -> pd.DataFrame:

    if not RAW_DATA_FILE.exists():
        raise FileNotFoundError(
            "\ntelecom_churn.csv was not found.\n\n"
            "Expected path:\n"
            f"{RAW_DATA_FILE}"
        )

    df = pd.read_csv(
        RAW_DATA_FILE
    )

    if df.empty:
        raise ValueError(
            "telecom_churn.csv is empty."
        )

    return df


def print_summary(
    results: dict,
) -> None:

    current = results[
        "existing_threshold_performance"
    ]

    print()
    print("=" * 80)

    print(
        "CONNECTTEL - OPERATIONAL THRESHOLD / "
        "RETENTION CAPACITY ANALYSIS"
    )

    print("=" * 80)

    print()

    print(
        f"Total scored customers      : "
        f"{results['total_scored_customers']:,}"
    )

    print(
        f"Actual churners             : "
        f"{results['total_actual_churners']:,}"
    )

    print()

    print(
        "EXISTING STAGE 8 THRESHOLD"
    )

    print("-" * 80)

    print(
        f"Threshold                   : "
        f"{results['existing_model_threshold']:.5f}"
    )

    print(
        f"Customers to contact        : "
        f"{int(current['targeted_customers']):,}"
    )

    if (
        current[
            "contact_rate"
        ]
        is not None
    ):
        print(
            f"Share of scored customers   : "
            f"{current['contact_rate']:.2%}"
        )

    print(
        f"True churners captured      : "
        f"{int(current['true_positives']):,}"
    )

    print(
        f"Non-churners contacted      : "
        f"{int(current['false_positives']):,}"
    )

    print(
        f"Missed churners             : "
        f"{int(current['false_negatives']):,}"
    )

    if (
        current[
            "precision"
        ]
        is not None
    ):
        print(
            f"Precision                   : "
            f"{current['precision']:.2%}"
        )

    if (
        current[
            "recall"
        ]
        is not None
    ):
        print(
            f"Recall                      : "
            f"{current['recall']:.2%}"
        )

    if (
        current[
            "f1"
        ]
        is not None
    ):
        print(
            f"F1                          : "
            f"{current['f1']:.4f}"
        )

    if (
        current[
            "false_contact_rate"
        ]
        is not None
    ):
        print(
            f"False-contact rate          : "
            f"{current['false_contact_rate']:.2%}"
        )

    if (
        current[
            "total_targeted_arpu"
        ]
        is not None
    ):
        print(
            f"Targeted ARPU exposure      : "
            f"{current['total_targeted_arpu']:,.2f}"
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
            f"{key:<30}: {filename}"
        )

    print()
    print("=" * 80)


def main() -> None:

    print()
    print(
        "Loading held-out customer scoring output..."
    )

    scoring_df = (
        load_scoring_data()
    )

    print(
        f"Loaded {len(scoring_df):,} scored customers."
    )

    print()

    print(
        "Loading original ConnectTel dataset..."
    )

    raw_df = (
        load_raw_data()
    )

    print(
        f"Loaded {len(raw_df):,} original customer records."
    )

    print()

    print(
        "Evaluating operational thresholds..."
    )

    results = (
        run_operational_threshold_analysis(
            scoring_df=scoring_df,
            raw_df=raw_df,
            output_dir=OUTPUT_DIR,
        )
    )

    print_summary(
        results
    )


if __name__ == "__main__":
    main()