"""Sequential company-action repair; a failed check prevents fitting/replay."""

import argparse
import os
import subprocess
import sys
from quant_research.ingest import ROOT


def run(resume=False):
    env = {
        **os.environ,
        "AUDITED_RESEARCH_CONFIG": "config/data_repair_v52.yaml",
        "AUDITED_RESEARCH_ROOT": "data/processed/a_share_audited_research_v52",
        "PYTHONPATH": "src:scripts",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    jobs = (
        []
        if resume
        else [
            ("prepare_action_rebuild_v52.py", []),
            ("build_audited_data_v48.py", ["--stage", "raw"]),
        ]
    )
    jobs += [
        ("build_audited_data_v48.py", ["--stage", "factors"]),
        ("build_audited_data_v48.py", ["--stage", "labels"]),
        ("audit_action_rebuild_v52.py", []),
    ]
    for name, args in jobs:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / name), *args],
            cwd=ROOT,
            env=env,
            check=True,
        )
    for statement in [
        "from refit_audited_models_v48 import prepare; prepare()",
        "from replay_audited_models_v48 import prepare_market; prepare_market()",
    ]:
        subprocess.run([sys.executable, "-c", statement], cwd=ROOT, env=env, check=True)
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/freeze_action_data_v52.py")],
        cwd=ROOT,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-after-raw", action="store_true")
    run(parser.parse_args().resume_after_raw)
