"""Build early tail VWAP inputs while retaining lot and daily reconciliation details."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from quant_research.daily_execution_labels import QFQ
from quant_research.experiment_registry import sha256_file


COLUMNS = {"日期": "trade_date", "时间": "clock", "成交量": "lots", "成交额": "amount", "收盘": "close"}
TAIL = {"14:55": "145500000", "15:00": "150000000"}
DAY_GRID = set(pd.date_range("09:35", "11:30", freq="5min").strftime("%H:%M")) | set(
    pd.date_range("13:05", "15:00", freq="5min").strftime("%H:%M")
)


def reconcile(bars: pd.DataFrame, daily: pd.DataFrame, tolerance: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    bars = bars.rename(columns=COLUMNS).copy()
    bars["shares"] = pd.to_numeric(bars["lots"], errors="coerce") * 100
    for name in ("amount", "close"):
        bars[name] = pd.to_numeric(bars[name], errors="coerce")
    numeric = bars[["shares", "amount", "close"]]
    bars["valid"] = (np.isfinite(numeric).all(axis=1) & numeric.ge(0).all(axis=1)
                     & bars["shares"].eq(np.rint(bars["shares"]))
                     & ~bars.duplicated(["trade_date", "clock"], keep=False))
    values = bars.sort_values("clock").groupby("trade_date", sort=False).agg(
        minute_shares=("shares", "sum"), minute_amount=("amount", "sum"), minute_close=("close", "last"),
        minute_marks=("clock", "size"), full_grid=("clock", lambda t: set(t) == DAY_GRID),
        valid_minutes=("valid", "all"),
    )
    audit = daily.join(values, how="left")
    audit["share_relative_error"] = (audit["minute_shares"] / audit["volume"] - 1).where(audit["volume"] > 0)
    audit["amount_relative_error"] = (audit["minute_amount"] / audit["amount"] - 1).where(audit["amount"] > 0)
    audit["close_difference"] = audit["minute_close"] - audit["close"]
    compatible = (audit["valid_minutes"].eq(True) & audit["share_relative_error"].abs().le(tolerance)
                  & audit["amount_relative_error"].abs().le(tolerance))
    tail = bars[bars["clock"].isin(TAIL)].copy()
    totals = tail.groupby("trade_date").agg(tail_marks=("clock", "size"), tail_shares=("shares", "sum"),
                                            tail_amount=("amount", "sum"))
    good = totals["tail_marks"].eq(2) & totals["tail_shares"].gt(0) & totals["tail_amount"].gt(0)
    inconsistent = tail.loc[tail["shares"].eq(0).ne(tail["amount"].eq(0)), "trade_date"]
    usable = good & ~good.index.isin(inconsistent)
    audit["within_tolerance"] = compatible
    audit["tail_available"] = audit.index.isin(usable[usable].index)
    audit["tail_usable"] = audit["within_tolerance"] & audit["tail_available"]
    tail = tail[tail["trade_date"].isin(audit.index[audit["tail_usable"]])].copy()
    tail["bar_end"] = tail["clock"].map(TAIL)
    tail["shares"] = tail["shares"].astype("int64")
    return tail[["trade_date", "bar_end", "shares", "amount"]], audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relative-tolerance", type=float, default=0.005)
    args = parser.parse_args()
    if args.output.exists() or not 0 <= args.relative_tolerance < 1:
        parser.error("Expected a new output path and tolerance in [0,1)")
    index = args.archive / "inventory.json"
    inventory = json.loads(index.read_text(encoding="utf-8"))
    files = {}
    for item in inventory["files"]:
        path = args.archive / item["path"]
        code = re.fullmatch(r"(sh|sz)(\d{6})", path.stem)
        if code and path.is_file() and path.stat().st_size == item["bytes"]:
            files.setdefault(path.parents[1].name, {})[f"{code[1]}.{code[2]}"] = path
    if not files:
        raise ValueError("No verified early CSV files in the archive")
    tails, audits = [], []
    total_universe = 0
    for year, items in sorted(files.items()):
        daily = pq.read_table(QFQ / f"daily/year={year}/data.parquet",
                              columns=["instrument_id", "trade_date", "volume", "amount", "close"],
                              filters=[("observed_trade", "=", True), ("canonical_security_day", "=", True)]).to_pandas()
        total_universe += len(daily)
        daily["trade_date"] = daily["trade_date"].astype(str)
        for code, group in daily.groupby("instrument_id", sort=False):
            if code in items:
                raw = pd.read_csv(items[code], usecols=list(COLUMNS), encoding="utf-8-sig")
                tail, audit = reconcile(raw, group.drop(columns="instrument_id").set_index("trade_date"),
                                        args.relative_tolerance)
                tails.append(tail.assign(instrument_id=code))
                audits.append(audit.assign(instrument_id=code).reset_index())
    if not audits:
        raise ValueError("Archive files did not match the daily universe")
    audit = pd.concat(audits, ignore_index=True)
    tail = pd.concat(tails, ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        stage = Path(temporary)
        tail.to_parquet(stage / "tail_bars.parquet", index=False)
        audit.to_parquet(stage / "daily_reconciliation.parquet", index=False)
        manifest = {"source": inventory["source"], "inventory_sha256": sha256_file(index),
                    "archive_files_at_start": sum(map(len, files.values())), "daily_universe_rows": total_universe,
                    "matched_file_stock_days": len(audit), "has_minutes": int(audit["minute_marks"].notna().sum()),
                    "full_5m_grid": int(audit["full_grid"].eq(True).sum()), "tail_usable": int(audit["tail_usable"].sum()),
                    "invalid_minute_days": int(audit["valid_minutes"].eq(False).sum()),
                    "relative_tolerance": args.relative_tolerance, "shares_per_lot": 100,
                    "files": {path.name: sha256_file(path) for path in stage.glob("*.parquet")}}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        args.output.mkdir()
        for name in (*manifest["files"], "manifest.json"):
            (stage / name).replace(args.output / name)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
