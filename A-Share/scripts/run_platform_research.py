"""One research-only entry point; no holdout evaluation option."""

import argparse
import subprocess
import sys
import json
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file

PHASES = {
    "data": [
        "build_feature_expansion.py",
        "build_platform_labels.py",
        "audit_expanded_formulas.py",
        "audit_platform_targets.py",
    ],
    "fit": ["fit_platform_study.py"],
    "replay": ["run_platform_study.py"],
    "analysis": ["analyze_platform_study.py"],
    "report": ["update_platform_report.py"],
    "tests": [],
    "release": ["finalize_platform_study.py"],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=[*PHASES, "all"], default="all")
    args = p.parse_args()
    release_path = ROOT / "data/processed/a_share_platform_study_v28/release.json"
    if release_path.exists():
        release = json.loads(release_path.read_text())
        for rel, h in release["artifacts"].items():
            assert sha256_file(ROOT / rel) == h
        print("Published v28 verified. Use a new version for changed settings.")
        return
    for phase, scripts in PHASES.items():
        if args.phase not in (phase, "all"):
            continue
        if phase == "tests":
            path = ROOT / "data/processed/a_share_platform_study_v28/tests.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w") as log:
                subprocess.run(
                    [sys.executable, "-m", "pytest", "-q"],
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        for script in scripts:
            subprocess.run(
                [sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT, check=True
            )


if __name__ == "__main__":
    main()
