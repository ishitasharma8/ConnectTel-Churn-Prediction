from __future__ import annotations
import sys
from pathlib import Path

def main() -> int:
    try:
        from streamlit.web import cli as streamlit_cli
    except ImportError:
        print(
            "ERROR: Streamlit is not installed. Run: "
            "python -m pip install -r requirements-dashboard.txt",
            file=sys.stderr,
        )
        return 2

    app_path = Path(__file__).resolve().parent / "ui" / "connecttel_dashboard.py"
    sys.argv = ["streamlit", "run", str(app_path)]
    return int(streamlit_cli.main() or 0)

if __name__ == "__main__":
    raise SystemExit(main())