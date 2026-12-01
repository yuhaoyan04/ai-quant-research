"""Learn conditional tail outcomes on execution-window returns, without short positions."""

from pathlib import Path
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

OUTPUT = ROOT / "data/processed/a_share_execution_quantile_scores_v8"
LABELS = ROOT / "data/processed/a_share_execution_window_labels_v8"


def run():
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
    old, _ = research_target(study, manifest, "vwap5d")
    new, m = research_target(study, manifest, "vwap5d", LABELS)
    mask = old.masks["2020"] & new.masks["2020"]
    assert new.known[mask].max() < np.datetime64("2020-01-01")
    first = np.searchsorted(study.dates, np.datetime64("2020-01-01"))
    dates = study.dates[mask]
    _, counts = np.unique(dates, return_counts=True)
    weights = np.repeat(len(dates) / (len(counts) * counts), counts)
    y = training_targets(new.y[mask], dates, "demeaned")
    model = XGBRegressor(
        **PARAMS,
        objective="reg:quantileerror",
        quantile_alpha=np.array([0.1, 0.5, 0.9]),
        n_jobs=16,
    )
    model.fit(study.x[mask], y, sample_weight=weights)
    predicted = np.sort(model.predict(study.x[first:]), axis=1)
    lower, median, upper = predicted.T
    width = np.maximum(upper - lower, 0.001)
    predictions = {
        "median": median,
        "lower": lower,
        "ratio": median / width,
        "center": (lower + 2 * median + upper) / 4,
        "downside": median + 0.5 * lower,
    }
    root = ROOT / "data/processed/a_share_pipeline_scores_v6"
    rec = load_json(root / "manifest.json")
    path = root / rec["scores"]["path"]
    assert not rec["holdout_accessed"] and sha256_file(path) == rec["scores"]["sha256"]
    fields = ["security_id", "trade_date", "available_date"]
    book = pq.read_table(path, columns=[*fields, "liquid_reference_score"])
    assert book.select(fields).equals(study.keys.slice(first).select(fields))
    reference = ranks(book["liquid_reference_score"].to_numpy(), study.dates[first:])
    for name in ["median", "ratio", "lower"]:
        predictions[f"mix_{name}"] = 0.75 * reference + 0.25 * ranks(
            predictions[name], study.dates[first:]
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
            f"rankx_quantile_{name}_vwap5d": f"{name}_score" for name in predictions
        },
        "training_rows": int(mask.sum()),
        "training_last_known": str(new.known[mask].max()),
        "parameters": PARAMS,
        "quantiles": [0.1, 0.5, 0.9],
        "width_floor": 0.001,
        "label_window": ["14:50", "14:55"],
        "label_manifest_sha256": sha256_file(LABELS / "manifest.json"),
        "fit_target": "demeaned",
    }
    scratch = OUTPUT / "manifest.partial"
    scratch.write_text(json.dumps(receipt, indent=2) + "\n")
    scratch.replace(OUTPUT / "manifest.json")
    print("Conditional quantile scores completed", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=16):
        run()
