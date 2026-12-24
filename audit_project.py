from pathlib import Path

from src.project_audit import (
    run_final_project_audit,
)

# ============================================================
# CONNECTTEL
# FINAL PROJECT AUDIT RUNNER
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "final_project_audit"
)

def print_summary(
    results: dict,
) -> None:

    file_audit = results[
        "file_audit"
    ]

    business_audit = results[
        "business_requirement_audit"
    ]

    print()
    print("=" * 82)

    print(
        "CONNECTTEL - FINAL PROJECT COMPLETION AUDIT"
    )

    print("=" * 82)

    print()
    print("OUTPUT FILE AUDIT")
    print("-" * 82)

    print(
        f"Required outputs : "
        f"{file_audit['total_required_outputs']}"
    )

    print(
        f"Passed           : "
        f"{file_audit['passed']}"
    )

    print(
        f"Failed           : "
        f"{file_audit['failed']}"
    )

    print(
        f"Completion       : "
        f"{file_audit['completion_rate']:.2%}"
    )

    print()
    print("BUSINESS REQUIREMENT AUDIT")
    print("-" * 82)

    print(
        f"Requirements     : "
        f"{business_audit['total_business_requirements']}"
    )

    print(
        f"Passed           : "
        f"{business_audit['passed']}"
    )

    print(
        f"Failed           : "
        f"{business_audit['failed']}"
    )

    print(
        f"Completion       : "
        f"{business_audit['completion_rate']:.2%}"
    )

    print()
    print("FINAL PROJECT STATUS")
    print("-" * 82)

    print(
        results[
            "final_status"
        ]
    )

    print()
    print("IMPORTANT LIMITATIONS")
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
    print("OUTPUT DIRECTORY")
    print("-" * 82)

    print(
        OUTPUT_DIR
    )

    print()
    print("=" * 82)


def main() -> None:

    print()
    print(
        "Running final ConnectTel project audit..."
    )

    results = (
        run_final_project_audit(
            project_root=PROJECT_ROOT,
            output_dir=OUTPUT_DIR,
        )
    )

    print_summary(
        results
    )


if __name__ == "__main__":
    main()