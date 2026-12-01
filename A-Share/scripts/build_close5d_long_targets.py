"""Materialize research-only five-minute VWAP labels at longer horizons."""

import argparse
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from quant_research.close1d_preprocessing import write_partition
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from stage_close1d_research_replay import DAILY, DATA, MINUTES, load_json

OUTPUT = DATA / "a_share_sharpe_long_targets_v4"
CUTOFF = date(2025, 1, 1)


def endpoints(panel: pd.DataFrame, offsets: tuple[int, ...]) -> dict[int, np.ndarray]:
    codes, _ = pd.factorize(panel.security_id)
    sessions = panel.session_id.to_numpy(dtype=np.int64)
    span = int(sessions.max()) + max(offsets) + 1
    keys = codes.astype(np.int64) * span + sessions
    known = pd.Index(keys)
    if not known.is_unique:
        raise ValueError("Duplicate stock and session keys")
    return {n: known.get_indexer(keys + n) for n in offsets}


def labels(panel: pd.DataFrame, horizons: tuple[int, ...]) -> pd.DataFrame:
    offsets = endpoints(panel, (1, *(n + 1 for n in horizons)))
    entry = offsets[1]
    prices, segments = (panel[name].to_numpy() for name in ("tail_vwap", "qfq_segment_start_session"))
    dates = panel.drop_duplicates("session_id").set_index("session_id").trade_date
    pairs = panel[["trade_date", "security_id", "available_date"]].rename(columns={"available_date": "entry_date"}).copy()
    traded = panel.observed_trade.to_numpy(dtype=bool)
    for horizon in horizons:
        exit_ = offsets[horizon + 1]
        exit_day = panel.session_id.add(horizon + 1).map(dates)
        known_day = panel.session_id.add(horizon + 2).map(dates)
        valid = ((entry >= 0) & (exit_ >= 0) & traded & traded[entry] & traded[exit_]
                 & np.isfinite(prices[entry]) & np.isfinite(prices[exit_]) & (prices[entry] > 0) & (prices[exit_] > 0)
                 & (segments[entry] == segments[exit_])
                 & known_day.notna().to_numpy())
        out = np.full(len(panel), np.nan)
        e, x = entry[valid], exit_[valid]
        # Frozen minute VWAPs are already adjusted to a common scale in each segment.
        out[valid] = prices[x] / prices[e] - 1
        pairs[f"exit{horizon}d_date"] = exit_day
        pairs[f"label{horizon}d_known_date"] = known_day
        pairs[f"vwap{horizon}d"] = out
    return pairs


def run(output: Path) -> None:
    with exclusive_lock(output / ".build.lock"):
        if (output / "manifest.json").exists():
            raise FileExistsError(output / "manifest.json")
        daily = load_json(DAILY / "manifest.json")
        minute = load_json(MINUTES / "manifest.json")
        minute_path = MINUTES / minute["security_days"]
        if sha256_file(minute_path) != minute["sha256"]:
            raise ValueError("Changed sealed minute endpoint input")
        names = ["security_id", "instrument_id", "trade_date", "session_id", "available_date", "observed_trade",
                 "qfq_segment_start_session", "vwap5d"]
        frames, inputs = [], {}
        for year in range(2010, CUTOFF.year):
            key = f"daily/year={year}/data.parquet"
            path = DAILY / key
            h = sha256_file(path)
            if h != daily["partitions"][key]["sha256"]:
                raise ValueError(f"Changed daily input {path}")
            inputs[key] = h
            frames.append(pq.ParquetFile(path).read(columns=names).to_pandas(date_as_object=False))
        panel = pd.concat(frames, ignore_index=True)
        del frames
        quotes = pd.read_parquet(minute_path, columns=["instrument_id", "trade_date", "tail_vwap"],
                                 filters=[("trade_date", ">=", pd.Timestamp("2010-01-04")),
                                          ("trade_date", "<", pd.Timestamp(CUTOFF))])
        panel = panel.merge(quotes, on=["instrument_id", "trade_date"], how="left", validate="one_to_one", sort=False)
        del quotes
        if panel.trade_date.max() >= pd.Timestamp(CUTOFF):
            raise ValueError("Input crosses the sealed study boundary")
        calculated = labels(panel, (5, 10, 20))
        prior = panel.vwap5d.to_numpy()
        common = np.isfinite(prior) & np.isfinite(calculated.vwap5d)
        error = np.max(np.abs(prior[common] - calculated.vwap5d.to_numpy()[common]))
        if common.sum() < 11_000_000 or error > 1e-8:
            raise ValueError(f"VWAP construction does not reproduce the existing targets: {common.sum()}, {error}")
        calculated = calculated.drop(columns=["vwap5d", "exit5d_date", "label5d_known_date"])
        parts = {}
        for year, rows in calculated.groupby(calculated.trade_date.dt.year, sort=True):
            parts[str(year)] = {**write_partition(output, f"year={year}/data.parquet",
                                                   pa.Table.from_pandas(rows, preserve_index=False)),
                                "valid": rows[["vwap10d", "vwap20d"]].notna().sum().to_dict()}
        m = {"holdout_accessed": False, "research_end_exclusive": str(CUTOFF), "partitions": parts,
             "daily_inputs": inputs, "minute_sha256": minute["sha256"], "vwap5d_reproduced": int(common.sum()),
             "max_vwap5d_difference": float(error)}
        scratch = output / "manifest.partial"
        scratch.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
        scratch.replace(output / "manifest.json")
        print("Validated common vwap5d rows", int(common.sum()), error, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
