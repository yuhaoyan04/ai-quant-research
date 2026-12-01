"""Independently check corrected stock-entry screens against executed buy orders."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from stage_close1d_research_replay import load_json


def run():
    directory = ROOT / "data/processed/a_share_stock_gates_v17_raw/gates_bounded"
    receipt = load_json(directory / "manifest.json")
    source = ROOT / "data/processed/a_share_daily_20100104_20261125_v1"
    m = load_json(source / "manifest.json")
    blocks = []
    for year in range(2020, 2025):
        name = f"daily/year={year}/data.parquet"
        path = source / name
        assert sha256_file(path) == m["partitions"][name]["sha256"]
        blocks.append(
            pd.read_parquet(
                path,
                columns=[
                    "trade_date",
                    "security_id",
                    "close",
                    "ma_gap_20d",
                    "ma_gap_60d",
                    "max_drawdown_60d",
                ],
            )
        )
    frame = pd.concat(blocks, ignore_index=True)
    frame.trade_date = pd.to_datetime(frame.trade_date)
    frame = frame.set_index(["trade_date", "security_id"])
    records = []
    for name, policy in receipt["portfolios"].items():
        gate = policy.get("entry_gate")
        if not gate:
            continue
        orders = pd.read_parquet(directory / name / "orders.parquet")
        buys = orders.loc[orders.side.eq("buy")]
        keys = pd.MultiIndex.from_arrays(
            [pd.to_datetime(buys.signal_date), buys.security_id],
            names=frame.index.names,
        )
        values = frame.reindex(keys)
        if gate == "above20":
            valid = values.ma_gap_20d > 0
        elif gate == "above60":
            valid = values.ma_gap_60d > 0
        elif gate == "dd10":
            valid = values.max_drawdown_60d.between(0, 0.10)
        elif gate == "price5":
            valid = values.close >= 5
        else:
            raise ValueError(gate)
        assert valid.all()
        records.append(
            {
                "strategy": name,
                "buy_orders": len(buys),
                "entry_gate": gate,
                "all_passed": True,
            }
        )
    out = {
        "holdout_used_for_model_or_selection": False,
        "records": records,
        "replay_manifest_sha256": sha256_file(directory / "manifest.json"),
        "runner_sha256": sha256_file(Path(__file__)),
    }
    (directory.parent / "gate_order_audit.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    print(sum(r["buy_orders"] for r in records), "buy orders verified", flush=True)


if __name__ == "__main__":
    run()
