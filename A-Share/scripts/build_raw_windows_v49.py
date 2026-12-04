"""Re-extract research execution windows directly from pinned raw bars.

No cached adjusted endpoint is trusted as the new price source. The same raw
window table supplies training labels and all backtest executions.
"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

P = ROOT / "data/processed/a_share_audited_research_v49"
BASE = ROOT / "data/processed/a_share_research_20060104_20261125_v1/five_minute"
CONTEXT = {}


def derive(frame):
    f = frame.sort_values(["security_id", "timestamp"]).copy()
    active = f.shares.gt(0) & f.amount.gt(0)
    vwap = f.amount / f.shares.where(f.shares.gt(0))
    f["trades_valid"] &= ~active | (
        np.isfinite(vwap) & vwap.ge(f.low - 0.010001) & vwap.le(f.high + 0.010001)
    )
    clock = f.timestamp.dt.strftime("%H:%M")
    tail = f.loc[clock.eq("14:55")].copy()
    decision = f.loc[clock.eq("14:45"), ["security_id", "trade_date", "close"]].rename(
        columns={"close": "decision_quote"}
    )
    prefix = (
        f.loc[clock.le("14:45")]
        .groupby(["security_id", "trade_date"])
        .shares.sum()
        .eq(0)
        .rename("prefix_zero")
        .reset_index()
    )
    return tail.merge(
        decision, on=["security_id", "trade_date"], how="left", validate="one_to_one"
    ).merge(prefix, on=["security_id", "trade_date"], how="left", validate="one_to_one")


def one(task):
    part, chosen = task
    item = CONTEXT["meta"]["bar_partitions"][str(part)]
    path = P / f"raw_window_chunks/{part}.parquet"
    receipt = path.with_suffix(".json")
    if receipt.exists():
        obj = json.loads(receipt.read_text())
        assert obj["parent_sha256"] == item["sha256"] and digest(path) == obj["sha256"]
        return obj
    source = BASE / item["path"]
    assert digest(source) == item["sha256"]
    fields = [
        "security_id",
        "instrument_id",
        "trade_date",
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "shares",
        "amount",
        "quote_valid",
        "trades_valid",
    ]
    f = pd.read_parquet(
        source,
        columns=fields,
        filters=[
            ("trade_date", ">=", pd.Timestamp("2010-01-01")),
            ("trade_date", "<", pd.Timestamp("2025-01-01")),
            ("instrument_id", "in", chosen.instrument_id.unique().tolist()),
        ],
    )
    f.trade_date = pd.to_datetime(f.trade_date).astype("datetime64[ns]")
    f = f.merge(
        chosen[["instrument_id", "trade_date"]],
        on=["instrument_id", "trade_date"],
        how="inner",
        validate="many_to_one",
    )
    result = derive(f)
    result.to_parquet(path, index=False)
    obj = dict(
        path=str(path.relative_to(P)),
        rows=len(result),
        source_rows=len(f),
        parent_sha256=item["sha256"],
        sha256=digest(path),
    )
    write_json(receipt, obj)
    return obj


def run():
    (P / "raw_window_chunks").mkdir(parents=True, exist_ok=True)
    CONTEXT["meta"] = json.loads((BASE / "manifest.json").read_text())
    index = pd.read_parquet(
        BASE / "security_days.parquet",
        columns=["instrument_id", "trade_date", "bar_partition"],
        filters=[
            ("trade_date", ">=", pd.Timestamp("2010-01-01")),
            ("trade_date", "<", pd.Timestamp("2025-01-01")),
        ],
    )
    index = index.loc[~index.instrument_id.str.startswith("bj.")].copy()
    index.trade_date = pd.to_datetime(index.trade_date).astype("datetime64[ns]")
    tasks = list(index.groupby("bar_partition", sort=True))
    objects = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for j, obj in enumerate(pool.map(one, tasks)):
            objects.append(obj)
            if j % 500 == 0:
                print("Direct raw-window partitions", j, len(tasks), flush=True)
    frame = pd.concat(
        [pd.read_parquet(P / x["path"]) for x in objects], ignore_index=True
    )
    bse = pd.read_parquet(P / "bse_window.parquet")
    fields = list(frame.columns)
    frame = pd.concat([frame, bse[fields]], ignore_index=True)
    restored = derive(pd.read_parquet(P / "restored_raw_bars.parquet"))
    keys = pd.MultiIndex.from_frame(restored[["security_id", "trade_date"]])
    frame = frame.loc[
        ~pd.MultiIndex.from_frame(frame[["security_id", "trade_date"]]).isin(keys)
    ]
    frame = pd.concat([frame, restored[fields]], ignore_index=True)
    assert not frame.duplicated(["security_id", "trade_date"]).any()
    frame.to_parquet(P / "raw_windows.parquet", index=False)
    write_json(
        P / "raw_windows_manifest.json",
        dict(
            rows=len(frame),
            source_rows=sum(x["source_rows"] for x in objects),
            chunks=objects,
            parent_manifest_sha256=digest(BASE / "manifest.json"),
            bse_window_sha256=digest(P / "bse_window.parquet"),
            restored_sha256=digest(P / "restored_raw_bars.parquet"),
            sha256=digest(P / "raw_windows.parquet"),
            holdout_outcomes_accessed=False,
            source_sha256=digest(Path(__file__)),
        ),
    )
    print("Direct raw-window source complete", len(frame), flush=True)


if __name__ == "__main__":
    run()
