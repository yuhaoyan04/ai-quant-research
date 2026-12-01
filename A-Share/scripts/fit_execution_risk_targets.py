"""Predict executable future return per unit of volatility known at signal close."""

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
import yaml
from xgboost import XGBRegressor
from quant_research.close1d_baselines import load_study, score_output, training_targets
from quant_research.experiment_registry import sha256_file
from quant_research.ingest import ROOT
from fit_close1d_screened_rf import research_target
from build_close5d_sharpe_scores import ranks
from stage_close1d_research_replay import load_json
from fit_close5d_context import PARAMS

OUTPUT = ROOT / "data/processed/a_share_execution_risk_scores_v8"
LABELS = ROOT / "data/processed/a_share_execution_window_labels_v8"


def run(horizon=5, morning=False):
    if (OUTPUT / "manifest.json").exists():
        return
    config = ROOT / "config/close1d_seasoned.yaml"
    cfg = yaml.safe_load(config.read_text())
    source = ROOT / cfg["prepared_research"]
    manifest = load_json(source / "manifest.json")
    assert not manifest["holdout_materialized"] and manifest[
        "config_sha256"
    ] == sha256_file(config)
    assert all(int(y) < 2025 for y in manifest["partitions"])
    study = load_study(source, manifest, "rankx")
    baseline = (
        ROOT / "data/processed/a_share_execution_window_labels_v8"
        if horizon == 20 or morning
        else None
    )
    old, _ = research_target(study, manifest, "vwap5d", baseline)
    target_name = f"vwap{horizon}d"
    new, m = research_target(study, manifest, target_name, LABELS)
    mask = old.masks["2020"] & new.masks["2020"]
    assert new.known[mask].max() < np.datetime64("2020-01-01")
    first = np.searchsorted(study.dates, np.datetime64("2020-01-01"))
    blocks = []
    for year, part in manifest["partitions"].items():
        path = Path(manifest["source_panel"]) / f"daily/year={year}/data.parquet"
        assert sha256_file(path) == part["source_sha256"]
        blocks.append(
            pq.read_table(
                path, columns=["security_id", "trade_date", "volatility_20d"]
            ).to_pandas()
        )
    keys = study.keys.select(["security_id", "trade_date"]).to_pandas()
    joined = keys.merge(
        pd.concat(blocks, ignore_index=True),
        on=["security_id", "trade_date"],
        how="left",
        validate="one_to_one",
    )
    sigma = joined.volatility_20d.to_numpy()
    sigma = np.maximum(np.where(np.isnan(sigma), 0.005, sigma), 0.005) * np.sqrt(
        horizon
    )
    dates = study.dates[mask]
    _, counts = np.unique(dates, return_counts=True)
    weights = np.repeat(len(dates) / (len(counts) * counts), counts)
    predictions = {}
    for mode in ["raw", "demeaned"]:
        y = training_targets(new.y[mask], dates, mode)
        target = np.clip(y / sigma[mask], -5, 5)
        model = XGBRegressor(**PARAMS, objective="reg:squarederror", n_jobs=16)
        model.fit(study.x[mask], target, sample_weight=weights)
        predictions[mode] = model.predict(study.x[first:])
        print(mode, "risk-scaled executable model fitted", flush=True)
    root = ROOT / "data/processed/a_share_pipeline_scores_v6"
    rec = load_json(root / "manifest.json")
    path = root / rec["scores"]["path"]
    assert not rec["holdout_accessed"] and sha256_file(path) == rec["scores"]["sha256"]
    fields = ["security_id", "trade_date", "available_date"]
    book = pq.read_table(path, columns=[*fields, "liquid_reference_score"])
    assert book.select(fields).equals(study.keys.slice(first).select(fields))
    reference = ranks(book["liquid_reference_score"].to_numpy(), study.dates[first:])
    for name, pred in list(predictions.items()):
        predictions[f"mix_{name}"] = 0.75 * reference + 0.25 * ranks(
            pred, study.dates[first:]
        )
    result = score_output(
        OUTPUT, Path("fitted"), predictions, new, first, m["folds"]["2020"]["test"], 30
    )
    receipt = {
        **{
            key: rec[key]
            for key in [
                "holdout_accessed",
                "target",
                "fold",
                "transform",
                "minimum_listing_age_days",
                "listing_age_source_sha256",
                "listing_notices_sha256",
                "prepared_manifest_sha256",
            ]
            if key in rec
        },
        **result,
        "strategies": {
            f"rankx_{'morning_vol' if morning else 'voltarget20' if horizon==20 else 'voltarget'}_{name}_{target_name}": f"{name}_score"
            for name in predictions
        },
        "target": target_name,
        "training_rows": int(mask.sum()),
        "training_last_known": str(new.known[mask].max()),
        "parameters": PARAMS,
        "sigma_daily_floor": 0.005,
        "target_clip": [-5, 5],
        "label_window": ["09:40", "09:45"] if morning else ["14:50", "14:55"],
        "label_manifest_sha256": sha256_file(LABELS / "manifest.json"),
        "fit_target": f"return / signal_daily_vol20 / sqrt({horizon})",
    }
    scratch = OUTPUT / "manifest.partial"
    scratch.write_text(json.dumps(receipt, indent=2) + "\n")
    scratch.replace(OUTPUT / "manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, choices=[5, 20], default=5)
    parser.add_argument("--morning", action="store_true")
    args = parser.parse_args()
    if args.horizon == 20:
        LABELS = ROOT / "data/processed/a_share_long_execution_labels_v8"
        OUTPUT = ROOT / "data/processed/a_share_long_execution_risk_scores_v8"
    if args.morning:
        if args.horizon != 5:
            parser.error("The morning label source supports horizon 5.")
        LABELS = ROOT / "data/processed/a_share_morning_execution_labels_v9"
        OUTPUT = ROOT / "data/processed/a_share_morning_execution_risk_scores_v9"
    with threadpool_limits(limits=16):
        run(args.horizon, args.morning)
