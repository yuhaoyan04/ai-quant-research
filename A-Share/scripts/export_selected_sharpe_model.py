"""Reconstruct and export the selected stock booster without changing any predictions."""

from pathlib import Path
import json
import numpy as np
import pyarrow.parquet as pq
import yaml
from xgboost import XGBRegressor
from threadpoolctl import threadpool_limits
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.close1d_baselines import load_study, training_targets
from fit_close1d_screened_rf import research_target
from stage_close1d_research_replay import load_json
from summarize_sharpe_research import OUTPUT


def run():
    output = OUTPUT / "models"
    if (output / "manifest.json").exists():
        return
    source = ROOT / "data/processed/a_share_execution_window_scores_v8"
    rec = load_json(source / "manifest.json")
    cfg = yaml.safe_load((ROOT / "config/close1d_seasoned.yaml").read_text())
    prepared = ROOT / cfg["prepared_research"]
    m = load_json(prepared / "manifest.json")
    assert not m["holdout_materialized"] and all(int(y) < 2025 for y in m["partitions"])
    study = load_study(prepared, m, "rankx")
    old, _ = research_target(study, m, "vwap5d")
    new, _ = research_target(
        study, m, "vwap5d", ROOT / "data/processed/a_share_execution_window_labels_v8"
    )
    mask = old.masks["2020"] & new.masks["2020"]
    assert (
        mask.sum() == rec["training_rows"]
        and old.known[mask].max() < np.datetime64("2020-01-01")
        and new.known[mask].max() < np.datetime64("2020-01-01")
    )
    dates = study.dates[mask]
    _, counts = np.unique(dates, return_counts=True)
    weights = np.repeat(len(dates) / (len(counts) * counts), counts)
    y = training_targets(old.y[mask], dates, "demeaned")
    model = XGBRegressor(**rec["parameters"], objective="reg:squarederror", n_jobs=16)
    model.fit(study.x[mask], y, sample_weight=weights)
    first = np.searchsorted(study.dates, np.datetime64("2020-01-01"))
    path = source / rec["scores"]["path"]
    assert sha256_file(path) == rec["scores"]["sha256"]
    actual = pq.read_table(
        path, columns=["security_id", "trade_date", "available_date", "old_score"]
    )
    assert actual.select(["security_id", "trade_date", "available_date"]).equals(
        study.keys.slice(first).select(["security_id", "trade_date", "available_date"])
    )
    prediction = model.predict(study.x[first:])
    expected = actual["old_score"].to_numpy()
    np.testing.assert_allclose(prediction, expected, rtol=0, atol=1e-7)
    output.mkdir(parents=True, exist_ok=True)
    model.save_model(output / "stock_model.ubj")
    controller_root = ROOT / "data/processed/a_share_market_exposure_scores_v21"
    controller = load_json(controller_root / "manifest.json")
    audit = load_json(controller_root / "reconstruction_audit.json")
    controller_export = {
        "feature_names": controller["context_columns"],
        "medians": controller["medians"],
        "means": controller["means"],
        "scales": controller["scales"],
        "clip_z": 8,
        "coefficients": audit["ridge_coefficients"],
        "intercept": audit["ridge_intercept"],
        "calibration": controller["calibration"]["external_ridge"],
        "exposure_floor": 0.2,
        "exposure_ceiling": 1,
        "feature_time": "signal close; execution next session",
    }
    (output / "market_controller.json").write_text(
        json.dumps(controller_export, indent=2) + "\n"
    )
    schema = {
        "stock_feature_order": m["factor_columns"],
        "stock_transform": "eligible same-day RankX [-1,1], average ties; same-day median and all-empty zero before ranks",
        "stock_postprocess": "Rank(stock prediction) - .65*mean(Rank(vol60),Rank(downside_vol60),Rank(residual_vol60))",
        "label_training_window": ["14:50", "15:00"],
        "label_execution_window": ["14:50", "14:55"],
        "entry_lag_sessions": 1,
        "horizon_sessions": 5,
        "holdout_used_for_model_or_selection": False,
    }
    (output / "feature_schema.json").write_text(json.dumps(schema, indent=2) + "\n")
    receipt = {
        "training_rows": int(mask.sum()),
        "training_dates": len(counts),
        "training_last_known": str(old.known[mask].max()),
        "stock_prediction_max_abs_error": float(np.max(abs(prediction - expected))),
        "reproduced_research_predictions": len(prediction),
        "source_manifest_sha256": sha256_file(source / "manifest.json"),
        "prepared_manifest_sha256": sha256_file(prepared / "manifest.json"),
        "holdout_used_for_model_or_selection": False,
        "files": {
            name: sha256_file(output / name)
            for name in [
                "stock_model.ubj",
                "market_controller.json",
                "feature_schema.json",
            ]
        },
        "runner_sha256": sha256_file(Path(__file__)),
    }
    (output / "manifest.partial").write_text(json.dumps(receipt, indent=2) + "\n")
    (output / "manifest.partial").replace(output / "manifest.json")
    print(receipt, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=16):
        run()
