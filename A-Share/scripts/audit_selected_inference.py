"""Compare the exported models and reproduced account against frozen research artifacts."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata
from xgboost import XGBRegressor
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from stage_close1d_research_replay import load_json
from summarize_sharpe_research import OUTPUT
from finalize_sharpe15_research import CASE, REPLAY


def run():
    original = REPLAY / CASE
    reproduced = OUTPUT / "selected_reproduction" / CASE
    ledgers = {}
    for name in [
        "nav.parquet",
        "positions.parquet",
        "sleeves.parquet",
        "orders.parquet",
        "fills.parquet",
    ]:
        a, b = pd.read_parquet(original / name), pd.read_parquet(reproduced / name)
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        ledgers[name] = {
            "original_sha256": sha256_file(original / name),
            "reproduced_sha256": sha256_file(reproduced / name),
            "rows": len(a),
        }
    schema = load_json(OUTPUT / "models/feature_schema.json")
    factors = schema["stock_feature_order"]
    source = ROOT / "data/processed/a_share_execution_window_scores_v8"
    rec = load_json(source / "manifest.json")
    score_path = source / rec["scores"]["path"]
    day = pd.Timestamp("2020-01-02")
    prepared = ROOT / "data/processed/a_share_close1d_seasoned_inputs_v1"
    m = load_json(prepared / "manifest.json")
    path = prepared / m["partitions"]["2020"]["files"]["rankx"]["path"]
    features = pq.read_table(
        path,
        columns=["trade_date", "security_id", *factors],
        filters=[("trade_date", "=", day)],
    ).to_pandas(date_as_object=False)
    scores = pq.read_table(
        score_path,
        columns=["security_id", "old_score", "old_defensive_score"],
        filters=[("trade_date", "=", day)],
    ).to_pandas()
    assert features.security_id.tolist() == scores.security_id.tolist()
    model = XGBRegressor()
    model.load_model(OUTPUT / "models/stock_model.ubj")
    x = features[factors].to_numpy(copy=True)
    prediction = model.predict(x)
    np.testing.assert_allclose(prediction, scores.old_score, rtol=0, atol=1e-7)
    rank = (
        2
        * (rankdata(prediction, method="average").astype(np.float64) - 1)
        / (len(prediction) - 1)
        - 1
    )
    rank = rank.astype(prediction.dtype)
    risk = x[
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
    final = rank - 0.65 * risk
    np.testing.assert_allclose(final, scores.old_defensive_score, rtol=0, atol=1e-12)
    controller = load_json(OUTPUT / "models/market_controller.json")
    root = ROOT / "data/processed/a_share_market_exposure_scores_v21"
    context = pd.read_parquet(root / "audit_context.parquet")
    assert (
        context.loc[context.index >= pd.Timestamp("2020-01-01"), "training_target"]
        .isna()
        .all()
    )
    source_exposure = pd.read_parquet(root / "exposures.parquet").set_index(
        "trade_date"
    )
    sample_date = source_exposure.index[
        source_exposure.external_ridge.between(0.25, 0.95)
    ][0]
    columns = controller["feature_names"]
    row = context.loc[sample_date, columns].fillna(pd.Series(controller["medians"]))
    standardized = (
        (row - pd.Series(controller["means"])) / pd.Series(controller["scales"])
    ).clip(-8, 8)
    forecast = float(
        controller["intercept"]
        + standardized.dot(pd.Series(controller["coefficients"]))
    )
    q = controller["calibration"]
    fraction = float(
        0.2 + 0.8 * np.clip((forecast - q["q25"]) / (q["q75"] - q["q25"]), 0, 1)
    )
    np.testing.assert_allclose(
        fraction, source_exposure.loc[sample_date, "external_ridge"], rtol=0, atol=1e-12
    )
    result = {
        "holdout_used_for_fitting_selection_or_performance": False,
        "exact_account_ledger_reproduction": ledgers,
        "exported_stock_model_test_date": str(day.date()),
        "stock_sample_rows": len(prediction),
        "stock_prediction_max_abs_error": float(
            np.max(abs(prediction - scores.old_score.to_numpy()))
        ),
        "stock_postprocess_max_abs_error": float(
            np.max(abs(final - scores.old_defensive_score.to_numpy()))
        ),
        "controller_sample": {
            "signal_date": str(sample_date.date()),
            "forecast_five_day_market_proxy_return": forecast,
            "q25_train": q["q25"],
            "q75_train": q["q75"],
            "target_stock_fraction": fraction,
        },
        "no_post2020_training_targets_materialized_in_controller": True,
        "model_manifest_sha256": sha256_file(OUTPUT / "models/manifest.json"),
        "runner_sha256": sha256_file(Path(__file__)),
    }
    (OUTPUT / "selected_inference_audit.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result, flush=True)


if __name__ == "__main__":
    run()
