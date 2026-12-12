"""Reproduce research inputs, fit and evaluate the preregistered depth comparison."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, verify_release
from rebuild_research_v81 import B

STAGES = [("data", "data_acceptance.json", "rebuild_research_v81.py"),
          ("train", "fit_acceptance.json", "train_research_v81.py"),
          ("model_audit", "model_audit_acceptance.json", "audit_fresh_forests_v81.py"),
          ("replay", "replay_acceptance.json", "replay_research_v81.py"),
          ("report", "delivery_release.json", "publish_research_v81.py")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["all", "data", "train", "replay", "report", "audit", "verify"], default="all")
    args = parser.parse_args()
    B.mkdir(parents=True, exist_ok=True)
    lock = (B / ".writer.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    release = B / "delivery_release.json"
    if release.exists():
        print(json.dumps(verify_release(ROOT, release, check_live=True)))
        return
    require(args.phase not in ["audit", "verify"], "Research revision has unfinished stages")
    require(__debug__, "Legacy replay requires assertions enabled")
    env = dict(os.environ, PYTHONPATH="src:scripts", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               PAIRED_RESEARCH_CONFIG="config/end_to_end_v60.yaml", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    for phase, acceptance, entry in STAGES:
        if args.phase not in ["all", phase]:
            continue
        if (B / acceptance).exists():
            print("Stage already complete", phase, flush=True)
            continue
        subprocess.run([sys.executable, str(ROOT / "scripts" / entry)], cwd=ROOT, env=env, check=True)
        if phase == "report":
            with (B / "tests.log").open("w") as log:
                subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            subprocess.run([sys.executable, str(ROOT / "scripts/seal_research_v81.py")],
                           cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
