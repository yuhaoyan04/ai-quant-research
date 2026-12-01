"""Refit the existing Ridge and ExtraTrees once per research year with matured labels."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import yaml

from quant_research.close1d_baselines import load_study, score_output
from quant_research.close1d_preprocessing import TAIL_CONTEXT
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT

from fit_close1d_screened_rf import research_target
from stage_close1d_research_replay import DATA, SPLIT, load_json

CONFIG = ROOT / "config/close5d_frontier_features.yaml"
OUTPUT = DATA / "a_share_sharpe_scores_v4" / "walkforward"


def run(output: Path, threads: int) -> None:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    source = ROOT / cfg["prepared_research"]
    m = load_json(source / "manifest.json")
    if m["config_sha256"] != sha256_file(CONFIG) or m["holdout_materialized"] or any(int(y) >= 2025 for y in m["partitions"]):
        raise ValueError("Walk-forward input must be research-only")
    with exclusive_lock(output / ".fit.lock"), threadpool_limits(limits=3, user_api="blas"):
        path = output / "manifest.json"
        if path.exists():
            raise FileExistsError(path)
        study, m = research_target(load_study(source, m, "rankx"), m, "vwap5d")
        keep = [i for i, name in enumerate(m["factor_columns"]) if name not in TAIL_CONTEXT]
        x = study.x[:, keep]
        predictions = {}
        first = np.searchsorted(study.dates, np.datetime64("2020-01-01"))
        years = sorted(m["folds"].keys())
        end = m["holdout_start_inclusive"]

        def fit_year(year):
            cutoff = np.datetime64(year + "-01-01")
            through = np.datetime64(f"{int(year)+1}-01-01")
            train = study.masks[year]
            test = slice(np.searchsorted(study.dates, cutoff), np.searchsorted(study.dates, through))
            valid_dates = study.dates[train]
            if not train.any() or study.known[train].max() >= cutoff or test.start < first:
                raise ValueError("Invalid annual label maturity")
            _, counts = np.unique(valid_dates, return_counts=True)
            weights = np.repeat(len(valid_dates) / (len(counts) * counts), counts)
            ridge = cfg["models"]["ridge"].copy()
            ridge["alpha"] = ridge.pop("penalty_per_unit_fit_weight") * weights.sum()
            models = {"ridge_wf": Ridge(**ridge), "extratrees_wf": ExtraTreesRegressor(**cfg["models"]["rf"], n_jobs=threads)}
            train_x, y = x[train], study.y[train]
            fit = {name: model.fit(train_x, y, sample_weight=weights).predict(x[test]).astype(np.float64)
                   for name, model in models.items()}
            row = {"training_year_end_exclusive": str(cutoff), "last_known_date": str(study.known[train].max()),
                   "training_rows": int(train.sum()), "scored_rows": int(test.stop - test.start)}
            print(year, row, flush=True)
            return fit, row

        with ThreadPoolExecutor(max_workers=len(years)) as executor:
            fits = list(executor.map(fit_year, years))
        for key in fits[0][0]:
            predictions[key] = np.concatenate([scores[key] for scores, _ in fits])
        if len(predictions["ridge_wf"]) != len(study.dates) - first or study.dates[-1] >= np.datetime64(end):
            raise ValueError("Incomplete chronological scoring")
        r = score_output(output, Path("fitted"), predictions, study, first, m["folds"][SPLIT]["test"], 30)
        receipt = {"holdout_accessed": False, "fold": SPLIT, "target": "vwap5d", "transform": "rankx",
                   "minimum_listing_age_days": m["minimum_listing_age_days"],
                   "listing_age_source_sha256": m["listing_age_source_sha256"],
                   "listing_notices_sha256": m["listing_notices_sha256"],
                   "factor_columns": [m["factor_columns"][i] for i in keep], "training_rows": fits[0][1]["training_rows"],
                   "annual_training": [row for _, row in fits],
                   "strategies": {f"rankx_{name}_vwap5d": f"{name}_score" for name in predictions}, **r}
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=11)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Use a positive thread count")
    run(args.output, args.threads)
