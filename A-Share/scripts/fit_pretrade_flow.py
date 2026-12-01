"""Add information observable at 09:35 before a 09:40-09:45 execution window."""

from pathlib import Path
import json
import argparse
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from scipy.stats import rankdata
from pretrade_features import first_bar_features, FLOW_NAMES, rank_with_daily_median
from threadpoolctl import threadpool_limits
import yaml
from xgboost import XGBRegressor

from quant_research.close1d_baselines import (
    load_study,
    score_output,
    training_targets,
    daily_slices,
    spearman_columns,
)
from quant_research.experiment_registry import sha256_file
from quant_research.ingest import ROOT
from fit_close1d_screened_rf import research_target
from build_close5d_sharpe_scores import ranks
from fit_close5d_context import PARAMS
from stage_close1d_research_replay import load_json

LABELS = ROOT / "data/processed/a_share_morning_execution_labels_v9"
BASE_LABELS = ROOT / "data/processed/a_share_execution_window_labels_v8"
OUTPUT = ROOT / "data/processed/a_share_pretrade_flow_scores_v11"
PRETRADE_ROOT = ROOT / "data/processed/a_share_pretrade_0935_v11"
AFTERNOON = False
RICH = False
RANK_ONLY = False


def gap_features(gap, sigma, dates):
    missing = ~np.isfinite(gap)
    output = np.zeros((len(gap), 7))
    for day in daily_slices(dates):
        values = gap[day].copy()
        valid = np.isfinite(values)
        median = np.median(values[valid]) if valid.any() else 0.0
        values = np.clip(np.where(valid, values, median), -0.5, 0.5)
        mean, spread = values.mean(), values.std()
        count = len(values)
        ranked = (
            2 * (rankdata(values, method="average") - 1) / (count - 1) - 1
            if count > 1
            else np.zeros(count)
        )
        output[day] = np.column_stack(
            [
                values,
                ranked,
                np.clip((values - mean) / max(spread, 1e-12), -5, 5),
                np.clip(values / sigma[day], -10, 10),
                missing[day].astype(float),
                np.full(count, mean),
                np.full(count, spread),
            ]
        )
    return output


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
    old, _ = research_target(study, manifest, "vwap5d", BASE_LABELS)
    new, m = research_target(study, manifest, "vwap5d", LABELS)
    mask = old.masks["2020"] & new.masks["2020"]
    assert new.known[mask].max() < np.datetime64("2020-01-01")
    flow_root = PRETRADE_ROOT
    clock = "14:45" if AFTERNOON else "09:35"
    flow_receipt = load_json(flow_root / "manifest.json")
    assert (
        flow_receipt["observation_time"] == clock
        and not flow_receipt["holdout_accessed"]
        and (not RICH or flow_receipt["rich_path_features"])
    )
    if not AFTERNOON:
        receipt = load_json(LABELS / "manifest.json")
        audit = load_json(LABELS / "reference_audit.json")
        assert (
            audit["valid_pretrade_quotes_on_those_days"] == 0
            and audit["read_filter_end_exclusive"] == "2025-01-01"
        )
        pa.set_cpu_count(8)
        paths = [str(LABELS / p["path"]) for p in receipt["chunks"]]
        quotes = (
            ds.dataset(paths, format="parquet")
            .to_table(
                columns=["security_id", "trade_date", "decision_quote"],
                filter=ds.field("trade_date") < pd.Timestamp("2025-01-01"),
            )
            .to_pandas()
        )
        assert not quotes.duplicated(["security_id", "trade_date"]).any()
    flow_paths = [str(flow_root / r["path"]) for r in flow_receipt["chunks"]]
    flow = (
        ds.dataset(flow_paths, format="parquet")
        .to_table(filter=ds.field("trade_date") < pd.Timestamp("2025-01-01"))
        .to_pandas()
    )
    flow.trade_date = pd.to_datetime(flow.trade_date)
    assert not flow.duplicated(["security_id", "trade_date"]).any()
    if AFTERNOON:
        quotes = flow[["security_id", "trade_date", "close"]].copy()
        quotes["decision_quote"] = quotes.pop("close").where(flow.quote_valid.eq(True))
    flow = flow.set_index(["security_id", "trade_date"])
    blocks = []
    for year, part in manifest["partitions"].items():
        path = Path(manifest["source_panel"]) / f"daily/year={year}/data.parquet"
        assert sha256_file(path) == part["source_sha256"]
        blocks.append(
            pq.read_table(
                path,
                columns=[
                    "security_id",
                    "trade_date",
                    "pre_close",
                    "volatility_20d",
                    "amount_mean_20d",
                ],
            ).to_pandas()
        )
    raw = pd.concat(blocks, ignore_index=True)
    raw.trade_date = pd.to_datetime(raw.trade_date)
    raw = raw.set_index(["security_id", "trade_date"])
    quotes.trade_date = pd.to_datetime(quotes.trade_date)
    quotes = quotes.set_index(["security_id", "trade_date"])
    keys = study.keys.to_pandas()
    available = pd.to_datetime(keys.available_date)
    assert available[mask].lt("2020-01-01").all()
    entry = pd.MultiIndex.from_arrays(
        [keys.security_id, available], names=raw.index.names
    )
    signal = pd.MultiIndex.from_arrays(
        [keys.security_id, pd.to_datetime(keys.trade_date)], names=raw.index.names
    )
    quote = quotes.reindex(entry).decision_quote.to_numpy()
    posted = raw.reindex(entry).pre_close.to_numpy()
    sigma = raw.reindex(signal).volatility_20d.to_numpy()
    sigma = np.maximum(np.where(np.isnan(sigma), 0.005, sigma), 0.005)
    valid = np.isfinite(quote) & np.isfinite(posted) & (quote > 0) & (posted > 0)
    gap = np.divide(quote, posted, out=np.full(len(quote), np.nan), where=valid) - 1
    features = gap_features(gap, sigma, study.dates)
    assert np.isfinite(features).all()
    first = np.searchsorted(study.dates, np.datetime64("2020-01-01"))
    flow_features = first_bar_features(
        flow.reindex(entry),
        posted,
        raw.reindex(signal).amount_mean_20d.to_numpy(),
        study.dates,
    )
    assert np.isfinite(flow_features).all()
    extra = []
    if RICH:
        from intraday_path_features import PATH_NAMES

        extra.append(
            rank_with_daily_median(
                flow.reindex(entry)[PATH_NAMES].to_numpy(dtype=float), study.dates
            )
        )
    x = np.column_stack([study.x, features, flow_features, *extra])
    train = x[mask]
    dates = study.dates[mask]
    _, counts = np.unique(dates, return_counts=True)
    weights = np.repeat(len(dates) / (len(counts) * counts), counts)
    relative = training_targets(new.y[mask], dates, "demeaned")
    predictions = {}
    modes = (
        ["rank", "rank_deeper"]
        if RANK_ONLY
        else ["mean", "risk", "mean_deeper"] if RICH else ["mean", "risk"]
    )
    for mode in modes:
        target = (
            relative
            if mode != "risk"
            else np.clip(relative / sigma[mask] / np.sqrt(5), -5, 5)
        )
        if mode.startswith("rank"):
            target = training_targets(new.y[mask], dates, "rank")
        params = {
            **PARAMS,
            **(
                {"n_estimators": 500, "max_depth": 6} if mode.endswith("deeper") else {}
            ),
        }
        model = XGBRegressor(**params, objective="reg:squarederror", n_jobs=16)
        model.fit(train, target, sample_weight=weights)
        predictions[mode] = model.predict(x[first:])
        print(mode, "pretrade flow model fitted", flush=True)
    root = ROOT / "data/processed/a_share_pipeline_scores_v6"
    rec = load_json(root / "manifest.json")
    path = root / rec["scores"]["path"]
    assert not rec["holdout_accessed"] and sha256_file(path) == rec["scores"]["sha256"]
    fields = ["security_id", "trade_date", "available_date"]
    book = pq.read_table(path, columns=[*fields, "liquid_reference_score"])
    assert book.select(fields).equals(study.keys.slice(first).select(fields))
    reference = ranks(book["liquid_reference_score"].to_numpy(), study.dates[first:])
    factors = manifest["factor_columns"]
    risk = -study.x[first:][
        :,
        [
            factors.index(c)
            for c in [
                "volatility_60d",
                "downside_volatility_60d",
                "market_residual_vol_60d",
            ]
        ],
    ].mean(axis=1)
    for name, pred in list(predictions.items()):
        normalized = ranks(pred, study.dates[first:])
        predictions[f"{name}_defensive"] = normalized + 0.65 * risk
        predictions[f"mix_{name}"] = 0.75 * reference + 0.25 * normalized
    result = score_output(
        OUTPUT, Path("fitted"), predictions, new, first, m["folds"]["2020"]["test"], 30
    )
    names = [
        "opening_gap",
        "opening_gap_rank",
        "opening_gap_z",
        "opening_gap_risk",
        "opening_gap_missing",
        "opening_market_gap",
        "opening_dispersion",
        *[
            name.replace("first_", "prefix_") if AFTERNOON else name
            for name in FLOW_NAMES
        ],
    ]
    if RICH:
        names.extend(PATH_NAMES)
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
    artifact = {
        **inherited,
        **result,
        "factor_columns": [*factors, *names],
        "strategies": {
            f"rankx_{'pathrank' if RANK_ONLY else 'path' if RICH else 'afternoon' if AFTERNOON else 'flow'}_{name}_vwap5d": f"{name}_score"
            for name in predictions
        },
        "training_rows": int(mask.sum()),
        "training_audit": {
            "rows": int(mask.sum()),
            "dates": len(counts),
            "last_known": str(new.known[mask].max()),
            "feature_observation_time": clock,
        },
        "training_last_known": str(new.known[mask].max()),
        "parameters": PARAMS,
        "prediction_supported_available_end_exclusive": "2025-01-01",
        "target_transform": (
            "same-day return rank"
            if RANK_ONLY
            else "demeaned and risk-normalized heads"
        ),
        "larger_parameters": (
            {**PARAMS, "n_estimators": 500, "max_depth": 6} if RICH else None
        ),
        "pretrade_feature_time": clock,
        "prediction_available_time": clock,
        "order_submission": "14:49" if AFTERNOON else "09:39",
        "label_window": ["14:50", "14:55"] if AFTERNOON else ["09:40", "09:45"],
        "label_manifest_sha256": sha256_file(LABELS / "manifest.json"),
        "reference_audit_sha256": (
            None if AFTERNOON else sha256_file(LABELS / "reference_audit.json")
        ),
        "first_bar_manifest_sha256": sha256_file(flow_root / "manifest.json"),
        "flow_normalization": "first amount / signal-day trailing amount_mean_20d, never current-day full amount",
        "reference_score_sha256": rec["scores"]["sha256"],
        "runner_sha256": sha256_file(Path(__file__)),
    }
    scratch = OUTPUT / "manifest.partial"
    scratch.write_text(json.dumps(artifact, indent=2) + "\n")
    scratch.replace(OUTPUT / "manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--afternoon", action="store_true")
    parser.add_argument("--rich", action="store_true")
    parser.add_argument("--rank-target", action="store_true")
    args = parser.parse_args()
    if args.afternoon or args.rich or args.rank_target:
        AFTERNOON = True
        BASE_LABELS = None
        LABELS = ROOT / "data/processed/a_share_execution_window_labels_v8"
        PRETRADE_ROOT = ROOT / "data/processed/a_share_pretrade_1445_v16"
        OUTPUT = ROOT / "data/processed/a_share_pretrade_afternoon_scores_v16"
    if args.rich or args.rank_target:
        RICH = True
        PRETRADE_ROOT = ROOT / "data/processed/a_share_pretrade_path_1445_v18"
        OUTPUT = ROOT / "data/processed/a_share_pretrade_path_scores_v18"
    if args.rank_target:
        RANK_ONLY = True
        OUTPUT = ROOT / "data/processed/a_share_pretrade_path_rank_scores_v19"
    with threadpool_limits(limits=16):
        run()
