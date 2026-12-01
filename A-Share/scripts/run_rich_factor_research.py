"""Resume checkpointed candidate study; no holdout or automatic promotion."""

import argparse
import subprocess
import sys
from quant_research.ingest import ROOT


def run(fit_workers, replay_workers):
    commands = [
        ["fit_rich_factor_study.py", "--phase", "all", "--workers", str(fit_workers)],
        ["run_rich_factor_study.py", "--workers", str(replay_workers)],
        ["analyze_rich_factor_study.py"],
        ["publish_rich_factor_study.py"],
    ]
    for command in commands:
        print("Phase", command, flush=True)
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / command[0]), *command[1:]],
            cwd=ROOT,
            check=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit-workers", type=int, default=3)
    p.add_argument("--replay-workers", type=int, default=12)
    a = p.parse_args()
    run(a.fit_workers, a.replay_workers)
