"""Sealed research-only repair, fit, account audit and report entry point."""

import argparse
import json
import os
import subprocess
import sys
import yaml
from quant_research.ingest import ROOT
from quant_research.research_boundary import require_sealed_research_policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=["data", "fit", "execution", "audit", "analysis", "all"],
        default="all",
    )
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "config/data_repair_v49.yaml").read_text())
    require_sealed_research_policy(config)
    if config["research_end_exclusive"] != "2025-01-01":
        raise ValueError("Only the sealed historical research period is permitted")
    output = ROOT / config["output"]
    frozen = (output / "release.json").exists()
    if frozen and args.phase in {"data", "fit", "execution", "all"}:
        raise ValueError(
            "This release is frozen. Create a new version to rebuild its data"
        )
    phases = {
        "data": [
            "collect_action_supplements_v49.py",
            ["build_audited_data_v48.py", "--stage", "raw"],
            "build_minute_overrides_v49.py",
            "build_raw_windows_v49.py",
            ["build_audited_data_v48.py", "--stage", "factors"],
            ["build_audited_data_v48.py", "--stage", "labels"],
            "audit_audited_data_v48.py",
        ],
        "fit": ["refit_audited_models_v48.py"],
        "execution": ["replay_audited_models_v48.py"],
        "audit": ["audit_audited_data_v48.py", "freeze_audited_research.py"],
        "analysis": ["publish_audited_research_v49.py"],
    }
    current = yaml.safe_load((ROOT / "config/current_research.yaml").read_text())
    if current.get("report_publisher") == "scripts/publish_holding_regression_v50.py":
        phases["analysis"] = ["publish_holding_regression_v50.py"]
    phases["all"] = (
        phases["data"]
        + phases["fit"]
        + phases["execution"]
        + ["freeze_audited_research.py"]
        + phases["analysis"]
    )
    if frozen:
        phases["audit"] = ["verify_frozen_research_v49.py"]
    env = dict(
        os.environ,
        AUDITED_RESEARCH_CONFIG="config/data_repair_v49.yaml",
        AUDITED_RESEARCH_ROOT=config["output"],
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    for script in phases[args.phase]:
        command = [script] if isinstance(script, str) else script
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / command[0]), *command[1:]],
            cwd=ROOT,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
