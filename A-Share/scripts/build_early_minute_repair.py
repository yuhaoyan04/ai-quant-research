"""Recover early bars by removing source placeholders and aggregating actual one-minute records."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from build_intraday_5m_qfq import DAY_KEYS, DEFAULT as FIVE, META, MINUTE_ROOT
from build_minute_fallback_5m import indexed, reconcile_bars
from build_minute_qfq import BASE, PRICE, read_bars, save_json, save_parquet, save_partition_error
from quant_research.daily_pit import checked_hash
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT


ARCHIVE_FIVE = BASE / "minute_early_5m_v1"
ARCHIVE_ONE = BASE / "minute_early_1m_repair_v1"
WORK = MINUTE_ROOT / "acceptance_candidates/early_repair"
SETTINGS = ((5, "early_5m"), (1, "early_supplement"))


def repair(archive: Path, targets: pd.DataFrame, minutes: int, *, work: Path = WORK,
           allow_daily_difference: bool = False) -> pd.DataFrame:
    output = work / f"{minutes}m"
    output.mkdir(parents=True, exist_ok=True)
    inventory = json.loads((archive / "inventory.json").read_text())
    inputs = {item["path"]: item for item in inventory["files"]}
    fields = [*DAY_KEYS, *META, "close", "volume", "amount"]
    progress = {"requested": len(targets), "accepted": 0, "failed_files": 0, "available_files": 0}
    for year, annual in targets.groupby(targets["trade_date"].dt.year):
        reference = pd.read_parquet(MINUTE_ROOT / f"daily/year={year}/data.parquet", columns=fields)
        annual = reference.loc[indexed(reference).isin(indexed(annual))]
        for ticker, quotes in annual.groupby("instrument_id", sort=True):
            path = f"A股分钟/2000-2024/{year}/{minutes}分钟/{ticker.replace('.', '')}.csv"
            raw = archive / path
            if path not in inputs or not raw.is_file():
                continue
            dest = output / str(year) / ticker
            receipt = dest / "manifest.json"
            progress["available_files"] += 1
            if receipt.is_file():
                progress["accepted"] += json.loads(receipt.read_text())["matched_stock_days"]
                continue
            sha = inputs[path]["sha256"]
            try:
                checked_hash(raw, sha)
                bars = read_bars(raw, "early_5m")
                bars["trade_date"] = bars["timestamp"].dt.normalize().astype(quotes["trade_date"].dtype)
                bars = bars.loc[bars["trade_date"].isin(quotes["trade_date"])]
                empty = bars["shares"].eq(0) & bars["amount"].eq(0) & bars[PRICE].eq(0).all(axis=1)
                bars, audit, _ = reconcile_bars(bars.loc[~empty], quotes, minutes, sparse=False,
                                                allow_daily_difference=allow_daily_difference,
                                                require_daily_close=not allow_daily_difference)
            except (ValueError, OSError, KeyError, TypeError) as error:
                save_partition_error(dest / "error.json", sha, str(error))
                progress["failed_files"] += 1
                continue
            if not audit.empty:
                save_parquet(dest / "bars.parquet", bars)
                save_parquet(dest / "endpoints.parquet", audit)
                save_json(receipt, {"input_digest": sha, "raw_sha256": sha, "source": inventory["source"],
                                    "archive_path": path, "matched_stock_days": len(audit)})
                progress["accepted"] += len(audit)
            if progress["available_files"] % 100 == 0:
                save_json(output / "progress.json", {**progress, "state": "processing"})
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "progress.json", {**progress, "state": "pass_finished"})
    print(f"{minutes}m", progress, flush=True)
    accepted = [pd.read_parquet(path.parent / "endpoints.parquet", columns=DAY_KEYS)
                for path in output.glob("**/manifest.json")]
    return pd.concat(accepted, ignore_index=True) if accepted else targets.iloc[:0]


def align_candidates(minutes: int, source: str, work: Path = WORK) -> None:
    subprocess.run([sys.executable, "-u", "scripts/build_intraday_5m_qfq.py", "--candidate", str(work / f"{minutes}m"),
                    "--candidate-source", source, "--output", str(FIVE / "candidates" / f"{work.name}_{minutes}m")],
                   cwd=ROOT, check=True)


def download_one_minute(targets: pd.DataFrame) -> None:
    ARCHIVE_ONE.mkdir(parents=True, exist_ok=True)
    native = json.loads((ARCHIVE_FIVE / "inventory.json").read_text())
    # The pinned one- and five-minute catalogs have the same security-year filenames.
    available = {item["path"].replace("/5分钟/", "/1分钟/") for item in native["files"]}
    planned = {f"A股分钟/2000-2024/{date.year}/1分钟/{ticker.replace('.', '')}.csv"
               for ticker, date in targets[DAY_KEYS].itertuples(index=False, name=None)}
    paths = ARCHIVE_ONE / "selected_paths.txt"
    if not paths.exists():
        paths.write_text("\n".join(sorted(planned & available)) + "\n", encoding="utf-8")
    if not paths.read_text(encoding="utf-8").strip():
        return
    prefixes = [prefix.replace("/5分钟", "/1分钟") for prefix in native["source"]["prefixes"]]
    cmd = [sys.executable, "-u", "scripts/download_minute_archive.py", "--output", str(ARCHIVE_ONE),
           "--repo", native["source"]["repo"], "--revision", native["source"]["revision"], "--workers", "4",
           "--request-interval", "0.65", "--suffix", ".csv", "--include-paths", str(paths)]
    for prefix in prefixes:
        cmd.extend(["--prefix", prefix])
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backlog", type=Path, default=FIVE / "acceptance_backlog.parquet")
    parser.add_argument("--local-relaxed", action="store_true", help="recheck local files with daily differences retained")
    args = parser.parse_args()
    work = WORK.with_name("early_repair_valid_fields") if args.local_relaxed else WORK
    with exclusive_lock(work / ".build.lock"):
        plan = work / "requested.parquet"
        if not plan.is_file():
            backlog = pd.read_parquet(args.backlog)
            early = backlog["trade_date"].dt.year.lt(2010)
            if not args.local_relaxed:
                early &= backlog["reason"].ne("missing_bars")
            days = backlog.loc[early, DAY_KEYS]
            save_parquet(plan, days)
        targets = pd.read_parquet(plan)
        five = repair(ARCHIVE_FIVE, targets, 5, work=work, allow_daily_difference=args.local_relaxed)
        align_candidates(*SETTINGS[0], work)
        remaining = targets.loc[~indexed(targets).isin(indexed(five))]
        if not args.local_relaxed:
            download_one_minute(remaining)
        if (ARCHIVE_ONE / "inventory.json").is_file():
            repair(ARCHIVE_ONE, remaining, 1, work=work, allow_daily_difference=args.local_relaxed)
            align_candidates(*SETTINGS[1], work)
        download = ARCHIVE_ONE / "progress.json"
        state = json.loads(download.read_text())["state"] if download.is_file() else "complete"
        save_json(work / "progress.json", {"state": "pass_finished" if state == "complete" else "incomplete",
                  "requested_stock_days": len(targets), "accepted_from_five_minute": len(five)})


if __name__ == "__main__":
    main()
