import sys
from src.config import DATABASE_PATH, PROJECT_ROOT
from src.production_handoff import run_final_handoff

def main() -> int:
    try:
        output_dir = PROJECT_ROOT / "outputs" / "final_handoff"
        summary = run_final_handoff(
            PROJECT_ROOT,
            DATABASE_PATH,
            PROJECT_ROOT / "sql" / "15_final_handoff.sql",
            output_dir,
        )
        print("ConnectTel Stage 14 final handoff completed.")
        print(f"Status: {summary['status']}")
        print(
            "Prior stage entries verified: "
            f"{summary['prior_stage_entries_verified']}"
        )
        print("No model change or deployment was performed.")
        print(f"Outputs: {output_dir}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())