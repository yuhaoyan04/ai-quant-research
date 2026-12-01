"""Blend sealed stock scores with liquidity known by the signal close."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from quant_research.close1d_baselines import daily_slices, load_study, score_output
from quant_research.close5d_optimizer import window_liquidity
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock

from build_close5d_sharpe_scores import ranks, smoothing
from fit_close1d_screened_rf import research_target
from stage_close1d_research_replay import DATA, SPLIT, load_json

INPUTS = DATA / "a_share_vwap_frontier_inputs_v3"
ARCHIVE = DATA / "a_share_sharpe_scores_v4"
MARKET = DATA / "a_share_sharpe_v4" / "controls_market"
OUTPUT = DATA / "a_share_liquidity_scores_v5"


def run(output: Path) -> None:
    with exclusive_lock(output / ".fit.lock"):
        path = output / "manifest.json"
        if path.exists():
            raise FileExistsError(path)
        m = load_json(INPUTS / "manifest.json")
        if m["holdout_materialized"] or any(int(p) >= 2025 for p in m["partitions"]):
            raise ValueError("Expected research-only features")
        study, m = research_target(load_study(INPUTS, m, "rankx"), m, "vwap5d")
        first = int(np.searchsorted(study.dates, np.datetime64("2020-01-01")))
        dates, keys = study.dates[first:], study.keys.slice(first)
        codes = keys["security_id"].to_numpy()
        adv = study.x[first:, m["factor_columns"].index("amount_mean_20d")]
        market = MARKET / "market.parquet"
        market_receipt = load_json(MARKET / "manifest.json")
        if market_receipt["holdout_accessed"] or sha256_file(market) != market_receipt["files"]["market.parquet"]:
            raise ValueError("Invalid sealed minute volume")
        raw = pd.read_parquet(market, columns=["trade_date", "security_id", "trades_valid", "amount"])
        history = window_liquidity(raw)
        del raw
        tail = np.empty(len(adv))
        for d in daily_slices(dates):
            signal = dates[d.start].astype(object)
            amounts = history.amounts(signal, codes[d].tolist())
            tail[d] = ranks(amounts, dates[d]) if (amounts > 0).any() else adv[d]
        liquidity = .5 * adv + .5 * tail
        outputs, hashes = {}, {}
        for label, dirname, column in (
            ("boost", "boost_extension", "boost_lowvol_score"),
            ("quality", "defensive_extension", "defensive_quality_score"),
        ):
            parent = ARCHIVE / dirname
            receipt = load_json(parent / "manifest.json")
            score = parent / receipt["scores"]["path"]
            if receipt["holdout_accessed"] or receipt["fold"] != SPLIT or sha256_file(score) != receipt["scores"]["sha256"]:
                raise ValueError("Invalid sealed stock scores")
            hashes[dirname] = sha256_file(score)
            fields = ["security_id", "trade_date", "available_date"]
            table = pq.ParquetFile(score).read(columns=[*fields, column])
            if not table.select(fields).equals(keys.select(fields)):
                raise ValueError("Mismatch in security or availability keys")
            alpha = ranks(table[column].to_numpy(), dates)
            outputs[f"{label}_adv"] = alpha + .20 * adv
            outputs[f"{label}_mixed"] = alpha + .20 * liquidity
            outputs[f"{label}_mix40"] = alpha + .40 * liquidity
            outputs[f"{label}_smooth"] = smoothing(alpha, dates, codes) + .20 * liquidity
        result = score_output(output, Path("fitted"), outputs, study, first, m["folds"][SPLIT]["test"], 30)
        receipt = {"holdout_accessed": False, "target": "vwap5d", "fold": SPLIT, "transform": "rankx",
                   "minimum_listing_age_days": m["minimum_listing_age_days"],
                   "listing_age_source_sha256": m["listing_age_source_sha256"],
                   "listing_notices_sha256": m["listing_notices_sha256"], "factor_columns": m["factor_columns"],
                   "strategies": {f"rankx_{key}_vwap5d": f"{key}_score" for key in outputs},
                   "training_rows": int(study.masks[SPLIT].sum()),
                   "input_scores": hashes, "historical_market_sha256": market_receipt["files"]["market.parquet"], **result}
        scratch = path.with_suffix(".partial")
        scratch.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        scratch.replace(path)
        print(f"{len(outputs)} liquidity-aware scores", flush=True)


if __name__ == "__main__":
    run(OUTPUT)
