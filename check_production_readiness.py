import sys
from src.config import DATABASE_PATH, PROJECT_ROOT
from src.production_readiness import run_production_readiness

def main() -> int:
    try:
        output_dir = PROJECT_ROOT / "outputs" / "production_readiness"
        summary = run_production_readiness(
            PROJECT_ROOT,
            DATABASE_PATH,
            PROJECT_ROOT / "sql" / "14_production_readiness.sql",
            output_dir,
        )
        print("ConnectTel Stage 13 production-readiness checks completed.")
        print(
            f"Status: {summary['readiness_status']} "
            f"({summary['checks_passed']}/{summary['checks_total']} checks passed)"
        )
        print("No deployment, retraining, or invented drift threshold was applied.")
        print(f"Outputs: {output_dir}")
        return 0 if summary["readiness_status"] == "PASS" else 2
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
