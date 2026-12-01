"""Bounded, cached free-provider schema probe, isolated from model inputs."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
import subprocess
import sys
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.financial_timing import next_open_after
from quant_research.experiment_registry import sha256_file

P = ROOT / "data/processed/a_share_factor_library_v29"
TARGET = P / "source_probe.json"


def worker():
    socket.setdefaulttimeout(8)
    import baostock as bs

    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"Provider login failed: {login.error_code}")
    result = bs.query_profit_data(code="sh.600519", year=2019, quarter=3)
    rows = []
    while result.error_code == "0" and result.next():
        rows.append(result.get_row_data())
    if result.error_code != "0" or not rows:
        raise RuntimeError(f"No financial probe rows: {result.error_code}")
    frame = pd.DataFrame(rows, columns=result.fields)
    if (
        frame.pubDate.eq("").any()
        or pd.to_datetime(frame.pubDate).ge("2025-01-01").any()
    ):
        raise ValueError("Unverified or out-of-bound financial announcement")
    path = (
        ROOT
        / "data/a_share_full/financial_source_probe_v29/profit_sh600519_2019q3.parquet"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    calendar = pd.read_parquet(
        ROOT / "data/a_share_full/calendar.parquet", columns=["cal_date", "is_open"]
    )
    days = pd.DatetimeIndex(
        pd.to_datetime(calendar.loc[calendar.is_open.astype(str).eq("1"), "cal_date"])
    ).sort_values()
    available = next_open_after(pd.to_datetime(frame.pubDate), days)
    receipt = {
        "endpoint": "public-api.baostock.com:10030",
        "status": "login_and_2019_profit_query_succeeded",
        "sample_rows": len(frame),
        "sample_path": str(path.relative_to(ROOT)),
        "sample_sha256": sha256_file(path),
        "sample_announcement": frame.pubDate.iloc[0],
        "sample_earliest_use": str(available.iloc[0].date()),
        "included_in_training_pool": False,
        "reason": "Single-company schema probe only; historical report vintages and full-market coverage not established.",
        "holdout_accessed": False,
        "latest_requested_report_period": "2019-09-30",
        "unit_policy": "Preserve provider units until independently validated.",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    TARGET.write_text(json.dumps(receipt, indent=2) + "\n")
    bs.logout()


def run():
    P.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        old = json.loads(TARGET.read_text())
        if old.get("sample_path"):
            assert sha256_file(ROOT / old["sample_path"]) == old["sample_sha256"]
        print("Cached financial source probe verified")
        return
    try:
        result = subprocess.run(
            [sys.executable, str(Path(__file__)), "--worker"],
            capture_output=True,
            text=True,
            timeout=45,
            cwd=ROOT,
        )
        if result.returncode or not TARGET.exists():
            raise RuntimeError((result.stderr or result.stdout)[-1000:])
    except (subprocess.TimeoutExpired, RuntimeError) as error:
        TARGET.write_text(
            json.dumps(
                {
                    "endpoint": "public-api.baostock.com:10030",
                    "status": "probe_failed",
                    "error": str(error),
                    "sample_rows": 0,
                    "included_in_training_pool": False,
                    "holdout_accessed": False,
                },
                indent=2,
            )
            + "\n"
        )
        print(
            "Financial source probe recorded as unavailable; raw price-factor library can proceed."
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    args = p.parse_args()
    worker() if args.worker else run()
