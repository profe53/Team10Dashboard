"""
Launch the Cyclistic Streamlit dashboard (interactive frames in the browser).

Run from this folder:
    .venv/bin/python make_dashboard.py
"""
from __future__ import annotations

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VENV_PY = os.path.join(HERE, ".venv", "bin", "python")


def main() -> None:
    venv_root = os.path.realpath(os.path.join(HERE, ".venv"))
    if os.path.realpath(sys.prefix) != venv_root:
        raise SystemExit(
            "Run the dashboard with:\n"
            "    .venv/bin/python make_dashboard.py"
        )

    from dashboard.p2p import ensure_p2p_files

    ensure_p2p_files(HERE, python=sys.executable)
    app = os.path.join(HERE, "app.py")
    print("Starting Streamlit… your browser should open to the dashboard.")
    print("If it does not, open the Local URL shown below.")
    raise SystemExit(
        subprocess.call([sys.executable, "-m", "streamlit", "run", app], cwd=HERE)
    )


if __name__ == "__main__":
    main()