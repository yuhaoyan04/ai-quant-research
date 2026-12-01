"""Make causal ensembles and stock-risk tilts from sealed research score books."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata

from quant_research.close1d_baselines import Study, daily_slices, load_study, score_output
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT

from fit_close1d_screened_rf import research_target
from stage_close1d_research_replay import DATA, SPLIT, load_json

FRONTIER = DATA / "a_share_vwap_frontier_scores_v3"
ANCHORS = DATA / "a_share_framework_matrix_scores_v2" / "vwap5d"
FEATURES = DATA / "a_share_vwap_frontier_inputs_v3"
OUTPUT = DATA / "a_share_sharpe_scores_v4" / "ensembles"


def ranks(values: np.ndarray, dates: np.ndarray) -> np.ndarray:
    out = np.zeros_like(values)
    for day in daily_slices(dates):
        n = day.stop - day.start
        if n > 1:
            out[day] = 2 * (rankdata(values[day], axis=0, method="average") - 1) / (n - 1) - 1
    return out


def smoothing(score: np.ndarray, dates: np.ndarray, codes: np.ndarray) -> np.ndarray:
    frame = pd.DataFrame({"stock": codes, "score": score, "day": np.unique(dates, return_inverse=True)[1]})
    groups = frame.groupby("stock", sort=False)
    total, weight = .6 * score, np.full(len(score), .6)
    for k in (1, 2):
        previous = groups[["day", "score"]].shift(k)
        gap = frame.day - previous.day
        use = np.select([gap.eq(1), gap.eq(2)], [.3, .1], default=0.)
        total += previous.score.fillna(0).to_numpy() * use
        weight += use
    return total / weight


def run(output: Path, defensive_extension: bool = False, boost_extension: bool = False) -> None:
    with exclusive_lock(output / ".score.lock"):
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            raise FileExistsError(manifest_path)
        m = load_json(FEATURES / "manifest.json")
        if m["holdout_materialized"] or any(int(k) >= 2025 for k in m["partitions"]):
            raise ValueError("Expected sealed research inputs")
        study, m = research_target(load_study(FEATURES, m, "rankx"), m, "vwap5d")
        first = int(np.searchsorted(study.dates, np.datetime64("2020-01-01")))
        dates, keys, values = study.dates[first:], study.keys.slice(first), study.x[first:]
        selected, input_digests = [], {}
        archives = [(FRONTIER / "sector_rankx", ["extratrees_score"]), (ANCHORS, ["ridge_score", "rf_score"])]
        if boost_extension:
            archives.append((OUTPUT.parent / "boost_relative", ["xgboost_score"]))
        for directory, columns in archives:
            rec = load_json(directory / "manifest.json")
            p = directory / rec["scores"]["path"]
            h = sha256_file(p)
            if rec["holdout_accessed"] or rec["target"] != "vwap5d" or rec["fold"] != SPLIT or h != rec["scores"]["sha256"]:
                raise ValueError("Invalid archive model scores")
            fields = ["security_id", "trade_date", "available_date"]
            frame = pq.ParquetFile(p).read(columns=[*fields, *columns])
            if not frame.select(fields).equals(keys.select(fields)):
                raise ValueError("Scores must align on stock, signal and availability")
            selected.extend(frame[c].to_numpy() for c in columns)
            input_digests[str(directory.relative_to(ROOT))] = h

        components = ranks(np.column_stack(selected), dates)
        blend = components.mean(axis=1)
        cap = {name: i for i, name in enumerate(m["factor_columns"])}

        def mean(names):
            return values[:, [cap[name] for name in names]].mean(axis=1)

        risk = mean(["volatility_60d", "downside_volatility_60d", "market_residual_vol_60d"])
        riskless = -risk
        liquidity = mean(["amount_mean_20d", "turnover_mean_20d"]) / 2 - .5 * values[:, cap["amihud_20d"]]
        quality = mean(["roe_proxy", "net_margin_proxy", "net_cashflow_margin_proxy"])
        codes = keys["security_id"].to_numpy()
        scores = {"blend": blend, "pair": components[:, :2].mean(axis=1),
                  "smoothed": smoothing(blend, dates, codes), "sector_smoothed": smoothing(components[:, 0], dates, codes),
                  "defensive": blend + .35 * riskless, "lower_vol": blend + .65 * riskless,
                  "liquid": blend + .30 * liquidity, "quality": blend + .25 * quality,
                  "lower_beta": blend - .25 * values[:, cap["market_beta_60d"]]}
        if defensive_extension:
            scores = {"lower_vol90": blend + .90 * riskless,
                      "lower_vol110": blend + 1.10 * riskless,
                      "defensive_smooth": smoothing(blend + .65 * riskless, dates, codes),
                      "sector_safe": components[:, 0] + .55 * riskless,
                      "defensive_quality": blend + .70 * riskless - .15 * values[:, cap["market_beta_60d"]] + .10 * quality}
        if boost_extension:
            scores = {"boost_lowvol": components[:, -1] + .65 * riskless,
                      "four_models_defensive": blend + .65 * riskless,
                      "four_models_lowvol": blend + .90 * riskless}
        result = score_output(output, Path("fitted"), scores, study, first, m["folds"][SPLIT]["test"], 30)
        receipt = {"holdout_accessed": False, "target": "vwap5d", "fold": SPLIT, "transform": "rankx",
                   "minimum_listing_age_days": m["minimum_listing_age_days"],
                   "listing_age_source_sha256": m["listing_age_source_sha256"],
                   "listing_notices_sha256": m["listing_notices_sha256"], "factor_columns": m["factor_columns"],
                   "strategies": {f"rankx_{name}_vwap5d": f"{name}_score" for name in scores},
                   "training_rows": int(study.masks[SPLIT].sum()), "inputs": input_digests, **result}
        scratch = manifest_path.with_suffix(".partial")
        scratch.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        scratch.replace(manifest_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--defensive-extension", action="store_true")
    parser.add_argument("--boost-extension", action="store_true")
    args = parser.parse_args()
    if args.defensive_extension and args.boost_extension:
        parser.error("Select one score family")
    run(args.output, args.defensive_extension, args.boost_extension)
