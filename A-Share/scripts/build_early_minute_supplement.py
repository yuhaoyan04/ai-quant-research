"""Verify and align supplemental early minute files for uncovered security-years."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from quant_research.forward_data import exclusive_lock

from build_minute_qfq import BASE, DEFAULT, PRICE, align, save_json, save_parquet


def restored(path: Path, code: str, years: list[int]) -> pd.DataFrame:
    pieces = []
    keep = {str(year) for year in years}
    last_year = str(max(years))
    for chunk in pd.read_csv(path, chunksize=150_000,
                             usecols=["Unnamed: 0", *PRICE, "volume", "money", "paused", "factor"]):
        dates = chunk["Unnamed: 0"].str[:4]
        mask = dates.isin(keep) & chunk["paused"].eq(0) & chunk["factor"].gt(0)
        part = chunk.loc[mask].copy()
        if len(part):
            for field in PRICE:
                part[field] /= part["factor"]
            part["shares"] = (part["volume"] * part["factor"]).round()
            part["timestamp"] = pd.to_datetime(part["Unnamed: 0"], errors="raise")
            part["instrument_id"] = code
            pieces.append(part.rename(columns={"money": "amount"})[["instrument_id", "timestamp", *PRICE, "shares", "amount"]])
        if dates.gt(last_year).all():
            break
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(
        {c: pd.Series(dtype="datetime64[ns]" if c == "timestamp" else "object" if c == "instrument_id" else "float64")
         for c in ["instrument_id", "timestamp", *PRICE, "shares", "amount"]})


def main() -> None:
    source = BASE / "minute_early_supplement_v1"
    plan = json.loads((source / "selection.json").read_text())
    root = DEFAULT / "minute/source=early_supplement"
    with exclusive_lock(root / ".build.lock"):
        inventory_path = source / "inventory.json"
        while not inventory_path.exists() and (source / ".download.lock").exists():
            time.sleep(20)
        inventory = {x["path"]: x for x in json.loads(inventory_path.read_text())["files"]}
        while True:
            for code, plan_part in plan["files"].items():
                item = inventory[plan_part["path"]]
                path = source / item["path"]
                dest = root / code
                if (dest / "manifest.json").exists() or (dest / "error.json").exists():
                    continue
                if not path.is_file() or path.stat().st_size != item["bytes"]:
                    continue
                dest.mkdir(parents=True, exist_ok=True)
                try:
                    bars = restored(path, code, plan_part["years"])
                    daily = pd.concat([pq.read_table(DEFAULT / f"daily/year={year}/data.parquet",
                                                    columns=["instrument_id", "security_id", "trade_date", "qfq_segment_start_session",
                                                             "anchor_date", "qfq_multiplier", "close", "volume", "amount"],
                                                    filters=[("instrument_id", "=", code)]).to_pandas(date_as_object=False)
                                       for year in plan_part["years"]], ignore_index=True)
                    prices, endpoints = align(bars, daily, 1)
                    valid = (endpoints["share_relative_error"].abs().le(0.005)
                             & endpoints["amount_relative_error"].abs().le(0.005)
                             & np.isfinite(endpoints["share_relative_error"]) & np.isfinite(endpoints["amount_relative_error"]))
                    endpoints.loc[~valid, ["preclose1455", "tail_vwap"]] = np.nan
                    save_parquet(dest / "bars.parquet", prices)
                    save_parquet(dest / "endpoints.parquet", endpoints)
                    save_json(dest / "manifest.json", {"input_digest": item["sha256"], "raw_rows": len(bars),
                              "aligned_rows": len(prices), "early_years": plan_part["years"],
                              "restoration": "raw price = delivered OHLC / factor; shares = round(delivered volume * factor)",
                              "tail_vwap_rows": int(endpoints["tail_vwap"].notna().sum()),
                              "preclose_rows": int(endpoints["preclose1455"].notna().sum())})
                except ValueError as error:
                    save_json(dest / "error.json", {"input_digest": item["sha256"], "error": str(error)})
                    continue
                print(code, len(prices), int(valid.sum()), datetime.now().isoformat(), flush=True)
            if not (source / ".download.lock").exists():
                break
            time.sleep(30)


if __name__ == "__main__":
    main()
