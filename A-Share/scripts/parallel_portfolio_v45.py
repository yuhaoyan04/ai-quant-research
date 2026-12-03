"""Scheduling-only companion: parallelize frozen static folds while parent collects continuous runs.

The source-frozen parent is paused (its numerical workers keep running), static
folds run without duplicate writers, then the parent resumes and verifies their
finished receipts. No model, portfolio, source or economic parameter is changed.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import multiprocessing
import os
from pathlib import Path
import signal
from quant_research.research_review import checked_file, digest
from fit_rich_factor_study import write_json
import research_portfolio_decisions_v45 as study


def run(parent):
    command = Path(f"/proc/{parent}/cmdline").read_bytes().decode().replace("\0", " ")
    if "research_portfolio_decisions_v45.py" not in command:
        raise ValueError("Not the owned study parent")
    registered = json.loads((study.P / "registered_plan.json").read_text())
    for name, sha in registered["sources"].items():
        checked_file(study.ROOT / name, sha)
    receipt = dict(
        scheduling_only=True,
        parent_pid=parent,
        started_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=digest(Path(__file__)),
        original_plan_sha256=digest(study.P / "registered_plan.json"),
        economic_parameters_changed=False,
        folds=study.CFG["folds"],
    )
    os.kill(parent, signal.SIGSTOP)
    try:
        for year in study.CFG["folds"]:
            folder = study.P / f"fold_{year}"
            if folder.exists() and not (folder / "receipt.json").exists():
                raise ValueError("Another writer owns a static fold")
        write_json(study.P / "parallel_schedule.json", receipt)
        with ProcessPoolExecutor(
            max_workers=study.CFG["parallel_batches"],
            mp_context=multiprocessing.get_context("fork"),
        ) as pool:
            list(pool.map(study.one, study.CFG["folds"]))
        receipt["static_folds_completed"] = True
    finally:
        os.kill(parent, signal.SIGCONT)
        receipt["parent_resumed"] = True
        receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(study.P / "parallel_schedule.json", receipt)
    print("Static folds complete; original source-frozen parent resumed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-pid", type=int, required=True)
    run(parser.parse_args().parent_pid)
