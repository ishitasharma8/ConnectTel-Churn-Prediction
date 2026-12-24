from pathlib import Path

from src.final_business_summary import (
    run_final_business_summary,
)

# ============================================================
# CONNECTTEL
# FINAL BUSINESS SUMMARY RUNNER
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "final_business_summary"
)

def print_summary(
    results: dict,
) -> None:

    print()
    print("=" * 82)

    print(
        "CONNECTTEL - FINAL BUSINESS IMPACT / "
        "RETENTION STRATEGY SUMMARY"
    )

    print("=" * 82)

    print()
    print(
        "COMPLETED BUSINESS PROBLEMS"
    )

    print("-" * 82)

    for item in (
        results[
            "completed_business_problems"
        ]
    ):
        print(
            f"- {item}"
        )

    print()
    print(
        "BUSINESS OBJECTIVE STATUS"
    )

    print("-" * 82)

    for (
        objective,
        status,
    ) in (
        results[
            "business_objective_status"
        ].items()
    ):

        readable = (
            objective
            .replace("_", " ")
            .title()
        )

        print(
            f"{readable:<45}: {status}"
        )

    print()
    print(
        "IMPORTANT LIMITATIONS"
    )

    print("-" * 82)

    for limitation in (
        results[
            "important_limitations"
        ]
    ):
        print(
            f"- {limitation}"
        )

    print()
    print(
        "OUTPUT DIRECTORY"
    )

    print("-" * 82)

    print(
        OUTPUT_DIR
    )

    print()
    print(
        "GENERATED FILES"
    )

    print("-" * 82)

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
    print("=" * 82)


def main() -> None:

    print()
    print(
        "Building final ConnectTel business summary..."
    )

    results = (
        run_final_business_summary(
            project_root=PROJECT_ROOT,
            output_dir=OUTPUT_DIR,
        )
    )

    print_summary(
        results
    )


if __name__ == "__main__":
    main()