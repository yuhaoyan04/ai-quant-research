"""Reproduce the public validation path without licensed market inputs."""

import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
from subprocess import run
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parent
SYNTHETIC = ROOT / "enhancement/analysis/csi1000-weekly-cost-aware-v2/synthetic.csv"
CAPACITY = ROOT / "enhancement/analysis/csi1000-opening-capacity-v1/synthetic_capacity.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True)
    synthetic = output / "synthetic.csv"
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, check=True, env=env)
    run([sys.executable, "enhancement/scripts/check_cost_aware_execution.py", "--output", str(synthetic)],
        cwd=ROOT, check=True, env=env)
    pd.testing.assert_frame_equal(pd.read_csv(synthetic), pd.read_csv(SYNTHETIC), rtol=0, atol=1e-7)
    capacity = output / "synthetic_capacity.csv"
    run([sys.executable, "enhancement/scripts/check_opening_capacity.py", "--output", str(capacity)],
        cwd=ROOT, check=True, env=env)
    pd.testing.assert_frame_equal(pd.read_csv(capacity), pd.read_csv(CAPACITY), rtol=1e-11, atol=1e-7)
    run([sys.executable, "dashboard/build.py", "--check"], cwd=ROOT, check=True, env=env)
    inputs = [
        "requirements.lock", "PROJECT.md", "TECHNICAL_DESIGN.md", "dashboard/evidence.json",
        "enhancement/scripts/check_cost_aware_execution.py", "enhancement/scripts/study_index_execution.py",
        "enhancement/scripts/check_opening_capacity.py", "replication/src/index_build/opening_research.py",
        "replication/src/index_build/execution_costs.py", "replication/src/index_build/decision_ledger.py",
        "enhancement/analysis/csi1000-paired-evidence-v1/paired_sensitivity.csv",
        "enhancement/analysis/csi1000-signal-clock-v1/summary.json",
        SYNTHETIC.relative_to(ROOT).as_posix(),
        CAPACITY.relative_to(ROOT).as_posix(),
    ]
    digests = {}
    for name in inputs:
        with (ROOT / name).open("rb") as file:
            digests[name] = file_digest(file, "sha256").hexdigest()
    result = {"scope": "public_synthetic_and_report_artifacts", "python": sys.version.split()[0],
              "packages": {name: version(name) for name in ("numpy", "pandas", "scipy", "pyarrow")},
              "synthetic_absolute_tolerance": 1e-7, "sha256": digests, "status": "passed"}
    (output / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
