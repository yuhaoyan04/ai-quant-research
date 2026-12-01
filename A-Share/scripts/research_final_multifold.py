"""Ordered, resumable entry point; no concurrent writers for fold score files."""

import subprocess
import sys
from quant_research.ingest import ROOT


def main():
    stages = [
        ("fit_final_multifold.py", ["--phase", "fit", "--workers", "6"]),
        ("complete_final_multifold.py", ["--workers", "12"]),
        ("run_final_walkforward.py", []),
        ("analyze_final_factors.py", []),
        ("analyze_final_multifold.py", []),
        ("publish_final_multifold.py", []),
    ]
    for name, args in stages:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / name), *args], cwd=ROOT, check=True
        )


if __name__ == "__main__":
    main()
