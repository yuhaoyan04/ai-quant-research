"""Certifiable BSE odd-lot corrections, applied to bars, labels and execution.

Repair only when turnover and the OHLC range imply one integer quantity within
99 shares of the rounded source. Otherwise a price-range conflict is explicitly
non-executable. Daily totals are not used as an exact matching requirement.
"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from build_minute_fallback_5m import restore_odd_lots
from fit_rich_factor_study import write_json

P = ROOT / "data/processed/a_share_audited_research_v49"
BASE = ROOT / "data/processed/a_share_research_20060104_20261125_v1/five_minute"
CONTEXT = {}


def one(task):
    part, chosen = task
    meta = CONTEXT["meta"]["bar_partitions"][str(part)]
    source = BASE / meta["path"]
    path = P / f"minute_chunks/{part}.parquet"
    receipt = path.with_suffix(".json")
    if receipt.exists():
        obj = json.loads(receipt.read_text())
        assert obj["parent_sha256"] == meta["sha256"] and digest(path) == obj["sha256"]
        return obj
    assert digest(source) == meta["sha256"]
    f = pd.read_parquet(
        source,
        filters=[
            ("instrument_id", "in", chosen.instrument_id.unique().tolist()),
            ("trade_date", "<", pd.Timestamp("2025-01-01")),
        ],
    )
    f.trade_date = pd.to_datetime(f.trade_date).astype("datetime64[ns]")
    f = f.merge(
        chosen[["instrument_id", "trade_date"]],
        on=["instrument_id", "trade_date"],
        how="inner",
        validate="many_to_one",
    )
    f["source_shares"] = f.shares
    f["shares"] = restore_odd_lots(f, rounded=True)
    f["shares_repaired"] = f.shares.ne(f.source_shares)
    vwap = f.amount / f.shares.where(f.shares.gt(0))
    active = f.amount.gt(0) & f.shares.gt(0)
    conflict = active & (
        ~np.isfinite(vwap) | vwap.lt(f.low - 0.010001) | vwap.gt(f.high + 0.010001)
    )
    f["trades_valid"] &= ~conflict
    f["range_conflict"] = conflict
    # This assertion checks only unambiguous positive windows; zero-volume marks
    # retain their quote but never receive a positive transaction VWAP.
    f.to_parquet(path, index=False)
    obj = dict(
        path=str(path.relative_to(P)),
        sha256=digest(path),
        parent_sha256=meta["sha256"],
        rows=len(f),
        repaired=int(f.shares_repaired.sum()),
        range_conflicts=int(conflict.sum()),
    )
    write_json(receipt, obj)
    return obj


def run():
    (P / "minute_chunks").mkdir(parents=True, exist_ok=True)
    meta = json.loads((BASE / "manifest.json").read_text())
    index = pd.read_parquet(
        BASE / "security_days.parquet",
        columns=["instrument_id", "trade_date", "bar_partition"],
        filters=[("trade_date", "<", pd.Timestamp("2025-01-01"))],
    )
    index = index.loc[index.instrument_id.str.startswith("bj.")].copy()
    index.trade_date = pd.to_datetime(index.trade_date).astype("datetime64[ns]")
    CONTEXT["meta"] = meta
    tasks = list(index.groupby("bar_partition", sort=True))
    objects = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for j, obj in enumerate(pool.map(one, tasks)):
            objects.append(obj)
            if j % 200 == 0:
                print("BSE minute partitions", j, len(tasks), flush=True)
    frame = pd.concat(
        [pd.read_parquet(P / x["path"]) for x in objects], ignore_index=True
    )
    assert not frame.duplicated(["security_id", "timestamp"]).any()
    frame.to_parquet(P / "bse_raw_bars.parquet", index=False)
    frame = frame.sort_values(["security_id", "timestamp"])
    minute = frame.timestamp.dt.strftime("%H:%M")
    window = frame.loc[minute.eq("14:55")].copy()
    decision = frame.loc[
        minute.eq("14:45"), ["security_id", "trade_date", "close"]
    ].rename(columns={"close": "decision_quote"})
    prefix = (
        frame.loc[minute.le("14:45")]
        .groupby(["security_id", "trade_date"])
        .shares.sum()
        .eq(0)
        .rename("prefix_zero")
        .reset_index()
    )
    window = window.merge(
        decision, on=["security_id", "trade_date"], how="left", validate="one_to_one"
    ).merge(prefix, on=["security_id", "trade_date"], how="left", validate="one_to_one")
    window.to_parquet(P / "bse_window.parquet", index=False)
    write_json(
        P / "minute_override_manifest.json",
        dict(
            parent_manifest_sha256=digest(BASE / "manifest.json"),
            files=objects,
            rows=int(sum(x["rows"] for x in objects)),
            repaired=int(sum(x["repaired"] for x in objects)),
            unexecutable_range_conflicts=int(
                sum(x["range_conflicts"] for x in objects)
            ),
            holdout_outcomes_accessed=False,
            bars_sha256=digest(P / "bse_raw_bars.parquet"),
            window_sha256=digest(P / "bse_window.parquet"),
            source_sha256=digest(Path(__file__)),
        ),
    )
    print("BSE corrected", sum(x["repaired"] for x in objects), flush=True)


if __name__ == "__main__":
    run()
