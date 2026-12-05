"""Primary-corrected paired study. No held-out outcome evaluation is available."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
from quant_research.ingest import ROOT
from quant_research.research_review import digest

ENV = {
    **os.environ,
    "PAIRED_RESEARCH_CONFIG": "config/end_to_end_v55.yaml",
    "AUDITED_RESEARCH_CONFIG": "config/data_repair_v54.yaml",
    "AUDITED_RESEARCH_ROOT": "data/processed/a_share_audited_research_v54",
    "PYTHONPATH": "src:scripts",
    "OPENBLAS_NUM_THREADS": "4",
    "OMP_NUM_THREADS": "4",
}
P = ROOT / "data/processed/a_share_end_to_end_v55"
DATA = ROOT / "data/processed/a_share_audited_research_v54"


def command(name, *args):
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / name), *args],
        cwd=ROOT,
        env=ENV,
        check=True,
    )


def run(stage):
    if (P / "REFERENCE_REPLAYS_SUPERSEDED.json").exists() and stage in {
        "replay", "audit", "report", "all"
    }:
        raise RuntimeError(
            "Reference-return replay superseded by the user-selected physical entitlement ledger. "
            "Model fitting remains valid; use the physical-account protocol for execution and final publication."
        )
    if (P / "research_release.json").exists() and stage != "report":
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from freeze_end_to_end_v51 import verify; verify()",
            ],
            cwd=ROOT,
            env=ENV,
            check=True,
        )
        print(
            "Frozen study verified; select a new version to change data or settings",
            flush=True,
        )
        return
    if stage in {"data", "all"}:
        release = json.loads((DATA / "release.json").read_text())
        assert (
            release["status"] == "FROZEN_FOR_RESEARCH"
            and not release["holdout_outcomes_accessed"]
        )
        if not (P / "data_release.json").exists():
            command("prepare_paired_study_v55.py")
            command("research_end_to_end_v51.py", "prepare")
            command("research_end_to_end_v51.py", "statistics")
            command("seal_dataset_v51.py")
    if stage in {"models", "all"}:
        jobs = [("run_all_fits_v55.py", []), ("materialize_training_table_v51.py", [])]
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(command, name, *args) for name, args in jobs]
            for f in futures:
                f.result()
    if stage in {"replay", "all"}:
        command("run_paired_replays_v55.py", "--workers", "40")
    if stage in {"audit", "all"}:
        command("audit_end_to_end_v51.py")
        command("audit_unconfirmed_exposure_v51.py")
        command("attribute_stock_pnl_v51.py")
        command("prepare_report_diagnostics_v55.py")
        command("freeze_end_to_end_v51.py")
    if stage in {"report", "all"}:
        command("publish_end_to_end_v55.py")
        subprocess.run(
            [
                "node",
                str(ROOT / "scripts/render_report_html.js"),
                os.environ.get(
                    "QUANT_REPORT_NODE_MODULES", "/tmp/quant-report-math/node_modules"
                ),
            ],
            cwd=ROOT,
            check=True,
        )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument(
        "stage", choices=["data", "models", "replay", "audit", "report", "all"]
    )
    run(a.parse_args().stage)
