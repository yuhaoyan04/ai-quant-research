"""Annual expanding/recent-five-year fits, always purged by label knowledge date."""

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor
from quant_research.close1d_baselines import load_study, score_output, training_targets
from quant_research.experiment_registry import sha256_file
from quant_research.ingest import ROOT
from fit_close1d_screened_rf import research_target
from fit_close5d_context import PARAMS
from stage_close1d_research_replay import load_json
from build_close5d_sharpe_scores import ranks

LABELS = ROOT / "data/processed/a_share_execution_window_labels_v8"


def annual_mask(dates, known, y, year, recent):
    cutoff = np.datetime64(f"{year}-01-01")
    start = np.datetime64(f"{year-5 if recent else 2010}-01-01")
    return np.isfinite(y) & (dates >= start) & (dates < cutoff) & (known < cutoff)


def run(window):
    output = ROOT / f"data/processed/a_share_annual_{window}_scores_v12"
    if (output / "manifest.json").exists():
        return
    config = ROOT / "config/close1d_seasoned.yaml"
    cfg = yaml.safe_load(config.read_text())
    source = ROOT / cfg["prepared_research"]
    manifest = load_json(source / "manifest.json")
    assert not manifest["holdout_materialized"] and all(
        int(y) < 2025 for y in manifest["partitions"]
    )
    assert manifest["config_sha256"] == sha256_file(config)
    study = load_study(source, manifest, "rankx")
    old, _ = research_target(study, manifest, "vwap5d")
    new, m = research_target(study, manifest, "vwap5d", LABELS)
    first = np.searchsorted(study.dates, np.datetime64("2020-01-01"))
    available = pd.to_datetime(study.keys.slice(first)["available_date"].to_numpy())
    prediction_year = np.minimum(available.year, 2024)
    factors = manifest["factor_columns"]
    risk_idx = [
        factors.index(c)
        for c in [
            "volatility_60d",
            "downside_volatility_60d",
            "market_residual_vol_60d",
        ]
    ]
    # These are already same-signal-date observable values, not future volatility.
    # Risk-normalize using the raw signal-date sigma, not ranked volatility.
    blocks = []
    for year, part in manifest["partitions"].items():
        path = Path(manifest["source_panel"]) / f"daily/year={year}/data.parquet"
        assert sha256_file(path) == part["source_sha256"]
        blocks.append(
            pq.read_table(
                path, columns=["security_id", "trade_date", "volatility_20d"]
            ).to_pandas()
        )
    raw = pd.concat(blocks, ignore_index=True)
    raw.trade_date = pd.to_datetime(raw.trade_date)
    keys = study.keys.select(["security_id", "trade_date"]).to_pandas()
    keys.trade_date = pd.to_datetime(keys.trade_date)
    sigma = keys.merge(
        raw, on=["security_id", "trade_date"], how="left", validate="one_to_one"
    ).volatility_20d.to_numpy()
    sigma = np.maximum(np.where(np.isfinite(sigma), sigma, 0.005), 0.005)
    output.mkdir(parents=True, exist_ok=True)
    predictions = {
        name: np.full(len(study.dates) - first, np.nan) for name in ["mean", "risk"]
    }
    audits = []
    for year in range(2020, 2025):
        mask = annual_mask(
            study.dates, new.known, new.y, year, window == "recent5"
        ) & annual_mask(study.dates, old.known, old.y, year, window == "recent5")
        dates = study.dates[mask]
        _, counts = np.unique(dates, return_counts=True)
        weights = np.repeat(len(dates) / (len(counts) * counts), counts)
        relative = training_targets(new.y[mask], dates, "demeaned")
        test = prediction_year == year
        assert new.known[mask].max() < np.datetime64(f"{year}-01-01")
        audit = {
            "year": year,
            "start": str(dates.min()),
            "rows": int(mask.sum()),
            "dates": len(counts),
            "last_known": str(new.known[mask].max()),
            "prediction_available_min": str(available[test].min()),
            "prediction_available_max": str(available[test].max()),
        }
        for mode in predictions:
            cache = output / f"{mode}_{year}.npz"
            if cache.exists():
                loaded = np.load(cache)
                assert (
                    int(loaded["train_rows"]) == mask.sum()
                    and str(loaded["last_known"]) == audit["last_known"]
                )
                pred = loaded["prediction"]
            else:
                target = (
                    relative
                    if mode == "mean"
                    else np.clip(relative / sigma[mask] / np.sqrt(5), -5, 5)
                )
                model = XGBRegressor(**PARAMS, objective="reg:squarederror", n_jobs=16)
                model.fit(study.x[mask], target, sample_weight=weights)
                pred = model.predict(study.x[first:][test])
                np.savez(
                    cache,
                    prediction=pred,
                    train_rows=mask.sum(),
                    last_known=audit["last_known"],
                )
            assert len(pred) == test.sum()
            predictions[mode][test] = pred
            print(window, year, mode, audit, flush=True)
        audits.append(audit)
    assert all(np.isfinite(p).all() for p in predictions.values())
    root = ROOT / "data/processed/a_share_pipeline_scores_v6"
    rec = load_json(root / "manifest.json")
    path = root / rec["scores"]["path"]
    assert not rec["holdout_accessed"] and sha256_file(path) == rec["scores"]["sha256"]
    fields = ["security_id", "trade_date", "available_date"]
    book = pq.read_table(path, columns=[*fields, "liquid_reference_score"])
    assert book.select(fields).equals(study.keys.slice(first).select(fields))
    reference = ranks(book["liquid_reference_score"].to_numpy(), study.dates[first:])
    risk = -study.x[first:][:, risk_idx].mean(axis=1)
    for name, pred in list(predictions.items()):
        normalized = ranks(pred, study.dates[first:])
        predictions[f"{name}_defensive"] = normalized + 0.65 * risk
        predictions[f"mix_{name}"] = 0.75 * reference + 0.25 * normalized
    result = score_output(
        output, Path("fitted"), predictions, new, first, m["folds"]["2020"]["test"], 30
    )
    inherited = {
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
    }
    receipt = {
        **inherited,
        **result,
        "strategies": {
            f"rankx_annual_{window}_{name}_vwap5d": f"{name}_score"
            for name in predictions
        },
        "factor_columns": factors,
        "training_audit": audits,
        "parameters": PARAMS,
        "window": window,
        "refresh": "annual by prediction availability year",
        "label_window": ["14:50", "14:55"],
        "label_manifest_sha256": sha256_file(LABELS / "manifest.json"),
        "runner_sha256": sha256_file(Path(__file__)),
    }
    scratch = output / "manifest.partial"
    scratch.write_text(json.dumps(receipt, indent=2) + "\n")
    scratch.replace(output / "manifest.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--window", choices=["expanding", "recent5"], required=True)
    a = p.parse_args()
    with threadpool_limits(limits=16):
        run(a.window)
