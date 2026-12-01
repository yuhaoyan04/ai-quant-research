"""Pre-2020-trained market-exposure models using only signal-date context."""

import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.close5d_risk_controls import market_exposure
from stage_close1d_research_replay import load_json

OUTPUT = ROOT / "data/processed/a_share_market_exposure_scores_v21"
FIELDS = [
    "qfq_return_1d",
    "ma_gap_20d",
    "ma_gap_60d",
    "momentum_20d",
    "momentum_60d",
    "volatility_20d",
    "max_drawdown_60d",
    "turnover_mean_20d",
    "amount_mean_20d",
]
PARAMS = {
    "n_estimators": 100,
    "max_depth": 2,
    "learning_rate": 0.03,
    "min_child_weight": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 10,
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": 8,
}


def calibrated_exposure(prediction, training_prediction):
    lower, upper = np.quantile(training_prediction, [0.25, 0.75])
    scale = max(upper - lower, 1e-8)
    return 0.2 + 0.8 * np.clip((prediction - lower) / scale, 0, 1), {
        "q25": float(lower),
        "q75": float(upper),
    }


def run(audit_only=False, prepared=None, labels=None):
    if (OUTPUT / "manifest.json").exists() and not audit_only:
        return
    prepared = prepared or ROOT / "data/processed/a_share_close1d_seasoned_inputs_v1"
    m = load_json(prepared / "manifest.json")
    assert not m["holdout_materialized"] and all(int(y) < 2025 for y in m["partitions"])
    labels = labels or ROOT / "data/processed/a_share_execution_window_labels_v8"
    lm = load_json(labels / "manifest.json")
    raw_root = Path(m["source_panel"])
    frames = []
    targets = []
    for year, p in m["partitions"].items():
        keys_path = prepared / p["files"]["rankx"]["path"]
        raw_path = raw_root / f"daily/year={year}/data.parquet"
        assert (
            sha256_file(keys_path) == p["files"]["rankx"]["sha256"]
            and sha256_file(raw_path) == p["source_sha256"]
        )
        keys = pq.read_table(
            keys_path, columns=["trade_date", "security_id"]
        ).to_pandas(date_as_object=False)
        raw = pq.read_table(
            raw_path, columns=["trade_date", "security_id", *FIELDS]
        ).to_pandas(date_as_object=False)
        frame = keys.merge(
            raw, on=["trade_date", "security_id"], how="left", validate="one_to_one"
        )
        frames.append(frame)
        if int(year) < 2020:
            label_path = labels / lm["partitions"][year]["path"]
            assert sha256_file(label_path) == lm["partitions"][year]["sha256"]
            y = pq.read_table(
                label_path,
                columns=["trade_date", "security_id", "vwap5d", "label5d_known_date"],
                filters=[("label5d_known_date", "<", pd.Timestamp("2020-01-01"))],
            ).to_pandas(date_as_object=False)
            targets.append(
                keys.merge(
                    y,
                    on=["trade_date", "security_id"],
                    how="inner",
                    validate="one_to_one",
                )
            )
    frame = pd.concat(frames, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    frame["above20"] = (
        frame.ma_gap_20d.gt(0).astype(float).where(frame.ma_gap_20d.notna())
    )
    frame["above60"] = (
        frame.ma_gap_60d.gt(0).astype(float).where(frame.ma_gap_60d.notna())
    )
    grouped = frame.groupby("trade_date", sort=True)
    context = grouped.agg(
        breadth20=("above20", "mean"),
        breadth60=("above60", "mean"),
        return_mean=("qfq_return_1d", "mean"),
        return_dispersion=("qfq_return_1d", "std"),
        momentum20=("momentum_20d", "median"),
        momentum60=("momentum_60d", "median"),
        vol20=("volatility_20d", "median"),
        drawdown=("max_drawdown_60d", "median"),
        turnover=("turnover_mean_20d", "median"),
        amount=("amount_mean_20d", "median"),
    )
    context["amount"] = np.log1p(context.amount)
    yframe = pd.concat(targets, ignore_index=True)
    yframe = yframe[np.isfinite(yframe.vwap5d)]
    grouped_y = yframe.groupby("trade_date", sort=True)
    target = grouped_y.vwap5d.mean().reindex(context.index)
    mask = target.notna() & (context.index < pd.Timestamp("2020-01-01"))
    assert yframe.label5d_known_date.max() < pd.Timestamp("2020-01-01")
    medians = context.loc[mask].median().fillna(0)
    filled = context.fillna(medians)
    means, scales = filled.loc[mask].mean(), filled.loc[mask].std(ddof=0).replace(0, 1)
    x = ((filled - means) / scales).clip(-8, 8).to_numpy(copy=True)
    test = context.index >= pd.Timestamp("2020-01-01")
    models = {
        "external_ridge": Ridge(alpha=0.01 * mask.sum()),
        "external_boost": XGBRegressor(**PARAMS, objective="reg:squarederror"),
    }
    exposures = {}
    calibration = {}
    for name, model in models.items():
        model.fit(x[mask], target[mask])
        exposure, stats = calibrated_exposure(
            model.predict(x[test]), model.predict(x[mask])
        )
        exposures[name] = exposure
        calibration[name] = stats
    exposures["external_consensus"] = (
        exposures["external_ridge"] + exposures["external_boost"]
    ) / 2
    index_source = ROOT / "data/a_share_full/benchmark_indices.parquet"
    previous = market_exposure(index_source, pd.Timestamp("2024-12-31").date())[
        "dual_hysteresis"
    ]
    prior = np.array([previous[day.date()] for day in context.index[test]])
    exposures["external_guarded"] = np.minimum(prior, exposures["external_consensus"])
    table = pd.DataFrame({"trade_date": context.index[test], **exposures})
    assert (
        table.trade_date.max() < pd.Timestamp("2025-01-01")
        and np.isfinite(table.drop(columns="trade_date")).all().all()
    )
    if audit_only:
        original = pd.read_parquet(OUTPUT / "exposures.parquet")
        np.testing.assert_array_equal(table.trade_date, original.trade_date)
        np.testing.assert_allclose(
            table.drop(columns="trade_date"),
            original.drop(columns="trade_date"),
            rtol=0,
            atol=1e-12,
        )
        context.assign(training_target=target, used_for_fit=mask).to_parquet(
            OUTPUT / "audit_context.parquet"
        )
        ridge = models["external_ridge"]
        details = {
            "original_manifest_sha256": sha256_file(OUTPUT / "manifest.json"),
            "reconstruction_max_abs_error": float(
                np.max(
                    abs(
                        table.drop(columns="trade_date").to_numpy()
                        - original.drop(columns="trade_date").to_numpy()
                    )
                )
            ),
            "training_dates": int(mask.sum()),
            "last_label_known": str(yframe.label5d_known_date.max()),
            "ridge_coefficients": dict(
                zip(context.columns, ridge.coef_.tolist(), strict=True)
            ),
            "ridge_intercept": float(ridge.intercept_),
            "training_target_mean": float(target[mask].mean()),
            "training_target_std": float(target[mask].std()),
            "context_sha256": sha256_file(OUTPUT / "audit_context.parquet"),
            "holdout_used_for_model_or_selection": False,
            "runner_sha256": sha256_file(Path(__file__)),
        }
        (OUTPUT / "reconstruction_audit.json").write_text(
            json.dumps(details, indent=2) + "\n"
        )
        print(details, flush=True)
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUTPUT / "exposures.parquet", index=False)
    receipt = {
        "holdout_accessed": False,
        "research_end_exclusive": "2025-01-01",
        "training_cutoff_exclusive": "2020-01-01",
        "last_label_known": str(yframe.label5d_known_date.max()),
        "training_dates": int(mask.sum()),
        "context_columns": list(context),
        "medians": medians.to_dict(),
        "means": means.to_dict(),
        "scales": scales.to_dict(),
        "ridge_alpha": float(0.01 * mask.sum()),
        "xgboost_parameters": PARAMS,
        "calibration": calibration,
        "target": "mean of valid execution-aligned gross vwap5d labels across the signal-date eligible stock cohort; a market-return proxy",
        "exposure": {
            "path": "exposures.parquet",
            "sha256": sha256_file(OUTPUT / "exposures.parquet"),
        },
        "prepared_manifest_sha256": sha256_file(prepared / "manifest.json"),
        "label_manifest_sha256": sha256_file(labels / "manifest.json"),
        "index_sha256": sha256_file(index_source),
        "runner_sha256": sha256_file(Path(__file__)),
    }
    (OUTPUT / "manifest.partial").write_text(json.dumps(receipt, indent=2) + "\n")
    (OUTPUT / "manifest.partial").replace(OUTPUT / "manifest.json")
    print(
        receipt["training_dates"], receipt["last_label_known"], calibration, flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--prepared", type=Path)
    p.add_argument("--labels", type=Path)
    p.add_argument("--output", type=Path, default=OUTPUT)
    a = p.parse_args()
    OUTPUT = a.output.resolve()
    run(a.audit_only, a.prepared, a.labels)
