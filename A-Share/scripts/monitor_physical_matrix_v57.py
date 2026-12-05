"""Refresh the single local report after the full comparison journal completes.

Never opens a sealed period, chooses a winner or publishes external messages.
Refuse to overwrite a report when the user has moved to a different study.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

from quant_research.ingest import ROOT


def read_progress(path):
    # The older launcher writes its growing journal in place. An in-flight
    # partial write is not an experiment failure; retry on the next poll.
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot", type=Path)
    args = ap.parse_args()
    base = args.snapshot.resolve().parent
    assert base.parent == (ROOT / "data/processed").resolve()
    assert base.name in {
        "a_share_physical_replays_v57_working",
        "a_share_physical_replays_v58_working",
    }
    prior = None
    while True:
        current = yaml.safe_load((ROOT / "config/current_research.yaml").read_text())
        active = read_progress(base / "active_snapshot.json")
        if active is None:
            time.sleep(60)
            continue
        if (
            current.get("report_publisher")
            not in {
                "scripts/publish_physical_progress_v56.py",
                "scripts/publish_physical_progress_v58.py",
            }
            or Path(active["path"]).resolve() != args.snapshot.resolve()
        ):
            print("Study changed; preserving the newer report", flush=True)
            return
        path = args.snapshot / "all_matrix_status.json"
        if path.exists():
            status = read_progress(path)
            if status is None:
                time.sleep(60)
                continue
            assert (
                not status["holdout_accessed"]
                and not status["primary_performance_accepted"]
            )
            finished, planned = status["finished"], status["planned"]
            assert 0 <= finished <= planned
            if finished != prior:
                print(
                    "Comparison monitor",
                    finished,
                    "/",
                    planned,
                    status["status_counts"],
                    flush=True,
                )
                prior = finished
            if finished == planned:
                if base.name == "a_share_physical_replays_v58_working":
                    # Counters alone do not certify the exact planned matrix.
                    # Retain unresolved cases in the report; never omit them
                    # to manufacture a successful comparison.
                    passed = status["status_counts"].get(
                        "ACCOUNT_ARITHMETIC_PASSED_NOT_FINAL_PERFORMANCE", 0
                    )
                    if passed == planned:
                        for script in (
                            "scripts/audit_physical_matrix_v58.py",
                            "scripts/audit_stale_inventories_v58.py",
                            "scripts/analyze_physical_matrix_v58.py",
                        ):
                            subprocess.run(
                                [sys.executable, script, str(args.snapshot)],
                                cwd=ROOT,
                                check=True,
                            )
                subprocess.run(
                    [sys.executable, current["report_publisher"]],
                    cwd=ROOT,
                    check=True,
                )
                subprocess.run(
                    [
                        "node",
                        "scripts/render_report_html.js",
                        os.environ.get(
                            "QUANT_REPORT_NODE_MODULES",
                            "/tmp/quant-report-math/node_modules",
                        ),
                    ],
                    cwd=ROOT,
                    check=True,
                )
                print(
                    "Single local report refreshed; final performance remains unaccepted",
                    flush=True,
                )
                return
        time.sleep(60)


if __name__ == "__main__":
    main()
