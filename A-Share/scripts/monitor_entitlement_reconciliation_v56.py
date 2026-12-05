"""Keep the working reconciliation current during public metadata downloads.

This does not freeze data, choose a strategy or publish portfolio performance.
Outstanding conflicts remain an explicit research queue after collectors finish.
"""

import json
import subprocess
import sys
import time

import pandas as pd

from collect_entitlement_calendar_v56 import P, save
from quant_research.ingest import ROOT


def main():
    while True:
        subprocess.run(
            [sys.executable, "scripts/build_entitlement_registry_v56.py"],
            cwd=ROOT,
            check=True,
        )
        status = json.loads((P / "registry_status.json").read_text())
        pending = pd.read_csv(P / "calendar_review_queue.csv")
        recent = pending.loc[pending.ex_date.ge("2020-01-01")].sort_values(
            ["reason", "ex_date", "code"]
        )
        recent.to_csv(P / "backtest_calendar_review_queue.csv", index=False)
        feeds = {}
        for name in ("cninfo", "sina_calendar"):
            path = P / f"{name}_collection_status.json"
            feeds[name] = json.loads(path.read_text()) if path.exists() else {}
        complete = all(
            v.get("finished", -1) == v.get("requested", -2) for v in feeds.values()
        )
        targeted = P / "targeted_collection_status.json"
        if targeted.exists():
            feeds["baostock_targeted"] = json.loads(targeted.read_text())
            complete = complete and feeds["baostock_targeted"].get("pending", 1) == 0
        save(
            P / "reconciliation_monitor.json",
            dict(
                status=(
                    "COLLECTION_COMPLETE_REVIEW_STILL_REQUIRED"
                    if complete
                    else "COLLECTING_AND_RECONCILING"
                ),
                accepted_distributions=status["accepted_distributions"],
                pending_2020_2024=len(recent),
                reasons_2020_2024=recent.reason.value_counts().to_dict(),
                feeds=feeds,
                holdout_outcomes_accessed=False,
                frozen=False,
            ),
        )
        print(
            "Physical calendar reconciled",
            status["accepted_distributions"],
            "pending research events",
            len(recent),
            flush=True,
        )
        if complete:
            break
        time.sleep(60)


if __name__ == "__main__":
    main()
