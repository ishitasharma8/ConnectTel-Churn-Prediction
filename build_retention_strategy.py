import sys
from src.config import DATABASE_PATH, PROJECT_ROOT
from src.retention_strategy import run_retention_strategy

def main() -> int:
    try:
        output_dir = PROJECT_ROOT / "outputs" / "retention_strategy"
        summary = run_retention_strategy(
            PROJECT_ROOT
            / "outputs"
            / "customer_explanations"
            / "customer_top_driver_explanations.csv",
            DATABASE_PATH,
            PROJECT_ROOT / "sql" / "13_retention_strategy.sql",
            output_dir,
        )
        print("ConnectTel Stage 12 retention strategy framework completed.")
        print(
            "Customers routed for review: "
            f"{summary['customers_routed_for_review']:,}"
        )
        print("No probability threshold or automatic retention action was applied.")
        print(f"Outputs: {output_dir}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
