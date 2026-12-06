"""Reproduce or verify the frozen repaired-data research chain, never the holdout."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml
from quant_research.ingest import ROOT
from quant_research.research_boundary import require_sealed_research_policy
from quant_research.research_review import digest

ENV = {**os.environ, "PAIRED_RESEARCH_CONFIG":"config/end_to_end_v60.yaml", "AUDITED_RESEARCH_CONFIG":"config/data_repair_v60.yaml",
       "AUDITED_RESEARCH_ROOT":"data/processed/a_share_audited_research_v60", "PYTHONPATH":"src:scripts", "OPENBLAS_NUM_THREADS":"4", "OMP_NUM_THREADS":"4"}
DATA = ROOT / "data/processed/a_share_audited_research_v60"
FITS = ROOT / "data/processed/a_share_end_to_end_v60"
REPLAY = ROOT / "data/processed/a_share_physical_replays_v61"


def verify(path, base):
    record = json.loads(path.read_text())
    assert not record.get("holdout_accessed", record.get("holdout_outcomes_accessed", False))
    def check(item):
        name, sha = item
        assert digest(base / name) == sha, name
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(check, record["files"].items()))
    print("Verified immutable release", path.relative_to(ROOT), flush=True)


def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)], cwd=ROOT, env=ENV, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("data", "prepare", "fit", "execution", "audit", "analysis", "all"), default="all")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    require_sealed_research_policy(yaml.safe_load((ROOT / "config/end_to_end_v60.yaml").read_text()))
    if (ROOT / "data/processed/a_share_full_rebuild_v60/delivery_release.json").exists():
        run("verify_full_release_v60.py", "--scope", args.phase)
        return
    phases = ("data", "prepare", "fit", "execution", "audit", "analysis") if args.phase == "all" else (args.phase,)
    for phase in phases:
        if phase == "data":
            if not (DATA / "release.json").exists(): run("build_full_research_v60.py", "all")
            verify(DATA / "release.json", ROOT)
            run("audit_daily_window_geometry_v60.py")
            run("audit_minute_overrides_v60.py")
            run("seal_minute_quality_v60.py")
        elif phase == "prepare":
            if not (FITS / "data_release.json").exists(): run("prepare_full_study_v60.py")
            if not (FITS / "training_table_release.json").exists(): run("materialize_training_table_v51.py")
            if not (FITS / "statistics_release.json").exists(): run("seal_statistics_v60.py")
            for name in ("data_release.json", "training_table_release.json", "statistics_release.json"): verify(FITS / name, FITS)
        elif phase == "fit":
            verify(FITS / "data_release.json", FITS); verify(FITS / "statistics_release.json", FITS)
            run("run_all_fits_v55.py"); run("audit_fits_v60.py")
        elif phase == "execution":
            run("replay_full_market_v61.py")
            run("run_full_physical_matrix_v61.py", "--matrix", "all", "--workers", args.workers)
        elif phase == "audit":
            verify(DATA / "release.json", ROOT)
            snapshot = json.loads((REPLAY / "active_snapshot.json").read_text())["path"]
            run("audit_full_matrix_v61.py", snapshot, "--matrix", "all", "--workers", min(8, args.workers))
            run("audit_stale_inventories_v61.py", snapshot)
        elif phase == "analysis":
            snapshot = json.loads((REPLAY / "active_snapshot.json").read_text())["path"]
            run("analyze_full_matrix_v61.py", snapshot)
            run("audit_share_exchange_effect_v61.py")
            run("publish_full_rebuild_v60.py")
            subprocess.run(["node", str(ROOT / "scripts/render_report_html.js"), os.environ.get("QUANT_REPORT_NODE_MODULES", "/tmp/quant-report-math/node_modules")], cwd=ROOT, check=True)
            run("seal_full_rebuild_v60.py")


if __name__ == "__main__": main()
