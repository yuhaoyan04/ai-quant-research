"""Condition stock ranks on point-in-time market context without ranking constants away."""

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

OUTPUT = ROOT / "data/processed/a_share_context_scores_v7"
PARAMS = {
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.035,
    "min_child_weight": 256,
    "subsample": 0.75,
    "colsample_bytree": 0.8,
    "reg_lambda": 20,
    "tree_method": "hist",
    "max_bin": 128,
    "random_state": 42,
}
COLUMNS = [
    "qfq_return_1d",
    "ma_gap_20d",
    "ma_gap_60d",
    "volatility_20d",
    "max_drawdown_60d",
    "turnover_mean_20d",
    "amount_mean_20d",
]


def run(with_context=True):
    if (OUTPUT / "manifest.json").exists():
        return
    config = ROOT / "config/close1d_seasoned.yaml"
    cfg = yaml.safe_load(config.read_text())
    parent = ROOT / cfg["prepared_research"]
    m = load_json(parent / "manifest.json")
    assert not m["holdout_materialized"] and all(int(y) < 2025 for y in m["partitions"])
    assert m["config_sha256"] == sha256_file(config)
    study, m = research_target(load_study(parent, m, "rankx"), m, "vwap5d")
    mask = study.masks["2020"]
    first = np.searchsorted(study.dates, np.datetime64("2020-01-01"))
    assert study.known[mask].max() < np.datetime64("2020-01-01")
    frames = []
    for year, info in m["partitions"].items():
        source = Path(m["source_panel"]) / f"daily/year={year}/data.parquet"
        assert sha256_file(source) == info["source_sha256"]
        frames.append(
            pq.read_table(
                source, columns=["trade_date", "security_id", *COLUMNS]
            ).to_pandas()
        )
    keys = study.keys.select(["trade_date", "security_id"]).to_pandas()
    raw = keys.merge(
        pd.concat(frames, ignore_index=True),
        on=["trade_date", "security_id"],
        how="left",
        validate="one_to_one",
    )
    raw["above20"] = raw.ma_gap_20d.gt(0).astype(float)
    raw["above60"] = raw.ma_gap_60d.gt(0).astype(float)
    grouped = raw.groupby("trade_date", sort=True)
    context = pd.DataFrame(
        {
            "breadth20": grouped.above20.mean(),
            "breadth60": grouped.above60.mean(),
            "median_vol20": grouped.volatility_20d.median(),
            "return_mean": grouped.qfq_return_1d.mean(),
            "return_dispersion": grouped.qfq_return_1d.std(),
            "drawdown_median": grouped.max_drawdown_60d.median(),
            "turnover_median": grouped.turnover_mean_20d.median(),
            "log_amount_median": np.log1p(grouped.amount_mean_20d.median()),
        }
    )
    training_dates = pd.to_datetime(np.unique(study.dates[mask])).date
    training = context.loc[training_dates].replace([np.inf, -np.inf], np.nan)
    medians = training.median().fillna(0)
    training = training.fillna(medians)
    mean, scale = training.mean(), training.std(ddof=0).replace(0, 1)
    standardized = (
        (context.replace([np.inf, -np.inf], np.nan).fillna(medians) - mean) / scale
    ).clip(-8, 8)
    macro = standardized.reindex(keys.trade_date).to_numpy()
    assert np.isfinite(macro).all()
    x = np.column_stack([study.x, macro]) if with_context else study.x
    train = x[mask]
    y = study.y[mask]
    dates = study.dates[mask]
    _, counts = np.unique(dates, return_counts=True)
    weights = np.repeat(len(y) / (len(counts) * counts), counts)
    predictions = {}
    for mode in ["raw", "demeaned"]:
        model = XGBRegressor(**PARAMS, objective="reg:squarederror", n_jobs=16)
        model.fit(train, training_targets(y, dates, mode), sample_weight=weights)
        predictions[mode] = model.predict(x[first:])
        print(mode, "context model fitted", flush=True)
    root = ROOT / "data/processed/a_share_pipeline_scores_v6"
    old = load_json(root / "manifest.json")
    path = root / old["scores"]["path"]
    assert not old["holdout_accessed"] and sha256_file(path) == old["scores"]["sha256"]
    fields = ["security_id", "trade_date", "available_date"]
    book = pq.read_table(path, columns=[*fields, "liquid_reference_score"])
    assert book.select(fields).equals(study.keys.slice(first).select(fields))
    reference = ranks(book["liquid_reference_score"].to_numpy(), study.dates[first:])
    columns = m["factor_columns"]
    risk = -study.x[first:][
        :,
        [
            columns.index(c)
            for c in [
                "volatility_60d",
                "downside_volatility_60d",
                "market_residual_vol_60d",
            ]
        ],
    ].mean(axis=1)
    for mode, pred in list(predictions.items()):
        normalized = ranks(pred, study.dates[first:])
        predictions[f"{mode}_defensive"] = normalized + 0.65 * risk
        predictions[f"mix_{mode}"] = 0.75 * reference + 0.25 * normalized
    result = score_output(
        OUTPUT,
        Path("fitted"),
        predictions,
        study,
        first,
        m["folds"]["2020"]["test"],
        30,
    )
    context.to_parquet(OUTPUT / "daily_context.parquet")
    scaling = {
        "median": medians.to_dict(),
        "mean": mean.to_dict(),
        "std": scale.to_dict(),
        "fit_last_date": str(training.index.max()),
    }
    namespace = "context" if with_context else "context_control"
    receipt = {
        **old,
        **result,
        "factor_columns": [*columns, *context.columns] if with_context else columns,
        "strategies": {
            f"rankx_{namespace}_{name}_vwap5d": f"{name}_score" for name in predictions
        },
        "context_enabled": with_context,
        "training_rows": int(mask.sum()),
        "last_training_known": str(study.known[mask].max()),
        "context_scaling": scaling,
        "parameters": PARAMS,
        "context_sha256": sha256_file(OUTPUT / "daily_context.parquet"),
        "runner_sha256": sha256_file(Path(__file__)),
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--without-context", action="store_true")
    args = parser.parse_args()
    if args.without_context:
        OUTPUT = ROOT / "data/processed/a_share_context_control_scores_v7"
    with threadpool_limits(limits=16):
        run(not args.without_context)
