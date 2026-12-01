"""Compare ten-minute and execution-window labels on identical matured training rows."""

from pathlib import Path
import argparse
import json
import numpy as np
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

LABELS = ROOT / "data/processed/a_share_execution_window_labels_v8"
OUTPUT = ROOT / "data/processed/a_share_execution_window_scores_v8"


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
    new, new_manifest = research_target(study, manifest, target_name, LABELS)
    common = old.masks["2020"] & new.masks["2020"]
    assert old.known[common].max() < np.datetime64("2020-01-01") and new.known[
        common
    ].max() < np.datetime64("2020-01-01")
    first = np.searchsorted(study.dates, np.datetime64("2020-01-01"))
    train = study.x[common]
    dates = study.dates[common]
    _, counts = np.unique(dates, return_counts=True)
    weights = np.repeat(len(dates) / (len(counts) * counts), counts)
    predictions = {}
    for name, data in [("old", old), ("new", new)]:
        model = XGBRegressor(**PARAMS, objective="reg:squarederror", n_jobs=16)
        target = training_targets(data.y[common], dates, "demeaned")
        model.fit(train, target, sample_weight=weights)
        predictions[name] = model.predict(study.x[first:])
        print(name, "execution-window comparison fitted", flush=True)
    root = ROOT / "data/processed/a_share_pipeline_scores_v6"
    rec = load_json(root / "manifest.json")
    path = root / rec["scores"]["path"]
    assert not rec["holdout_accessed"] and sha256_file(path) == rec["scores"]["sha256"]
    fields = ["security_id", "trade_date", "available_date"]
    book = pq.read_table(path, columns=[*fields, "liquid_reference_score"])
    assert book.select(fields).equals(study.keys.slice(first).select(fields))
    reference = ranks(book["liquid_reference_score"].to_numpy(), study.dates[first:])
    factors = manifest["factor_columns"]
    selected = [
        factors.index(c)
        for c in [
            "volatility_60d",
            "downside_volatility_60d",
            "market_residual_vol_60d",
        ]
    ]
    risk = -study.x[first:][:, selected].mean(axis=1)
    for name, pred in list(predictions.items()):
        normalized = ranks(pred, study.dates[first:])
        predictions[f"{name}_defensive"] = normalized + 0.65 * risk
        predictions[f"mix_{name}"] = 0.75 * reference + 0.25 * normalized
    result = score_output(
        OUTPUT,
        Path("fitted"),
        predictions,
        new,
        first,
        new_manifest["folds"]["2020"]["test"],
        30,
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
            f"rankx_{'morning' if morning else 'aligned20' if horizon==20 else 'aligned'}_{name}_{target_name}": f"{name}_score"
            for name in predictions
        },
        "target": target_name,
        "training_rows": int(common.sum()),
        "training_last_known": str(new.known[common].max()),
        "parameters": PARAMS,
        "label_window": ["09:40", "09:45"] if morning else ["14:50", "14:55"],
        "label_manifest_sha256": sha256_file(LABELS / "manifest.json"),
        "old_training_rows": int(old.masks["2020"].sum()),
        "new_training_rows": int(new.masks["2020"].sum()),
        "fit_target": "demeaned",
        "diagnostic_y": f"execution_window_{target_name}",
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
        OUTPUT = ROOT / "data/processed/a_share_long_execution_scores_v8"
    if args.morning:
        if args.horizon != 5:
            parser.error("The morning label source supports horizon 5.")
        LABELS = ROOT / "data/processed/a_share_morning_execution_labels_v9"
        OUTPUT = ROOT / "data/processed/a_share_morning_execution_scores_v9"
    with threadpool_limits(limits=16):
        run(args.horizon, args.morning)
