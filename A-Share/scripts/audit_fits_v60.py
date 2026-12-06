"""Certify reusable fits independently of the withdrawn reference-price replay."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

os.environ["PAIRED_RESEARCH_CONFIG"] = "config/end_to_end_v60.yaml"
from research_end_to_end_v51 import P as FORECASTS, context, tasks
from collect_entitlement_calendar_v56 import save
from quant_research.ingest import ROOT
P = ROOT / "data/processed/a_share_entitlements_v60"
from quant_research.research_review import digest


def check(path):
    c = context()
    path = Path(path)
    r = json.loads(path.read_text())
    label, name, x, y, start, cut, end, group = r["task"]
    assert not r["holdout_accessed"]
    assert pd.Timestamp(end) <= pd.Timestamp("2025-01-01")
    assert pd.Timestamp(r["last_known"]) < pd.Timestamp(cut)
    idx = ((c["dates"] >= np.datetime64(start)) & (c["dates"] < np.datetime64(cut))
           & (c["known"] < np.datetime64(cut)) & np.isfinite(c["y"][label][:, 0]))
    assert int(idx.sum()) == r["result"]["train_rows"]
    assert str(c["known"][idx].max()) == r["last_known"]
    prediction_path = path.parent / "prediction.npy"
    assert digest(prediction_path) == r["prediction_sha256"]
    prediction = np.load(prediction_path, mmap_mode="r")
    assert np.isfinite(prediction).all() and len(prediction) == r["last"] - r["first"]
    assert r["first"] == np.searchsorted(c["dates"], np.datetime64(cut))
    assert r["last"] == np.searchsorted(c["dates"], np.datetime64(end))
    points = np.unique(np.linspace(r["first"], r["last"] - 1, min(97, len(prediction))).astype(int))
    model_path = path.parent / "model.joblib"
    daymask = ((c["day_dates"] >= np.datetime64(start))
               & (c["day_dates"] < np.datetime64(cut))
               & (c["day_known"] < np.datetime64(cut)))
    kkt_error = None
    if model_path.exists():
        with threadpool_limits(limits=1):
            model = joblib.load(model_path)
            if isinstance(model, dict):
                coef = model["coefficients"]
                reproduced = c["x"][x][points] @ coef[1:] + coef[0]
                if name in {"lasso", "elasticnet"}:
                    stats = np.load(FORECASTS / "statistics" / f"{x}_{label}.npz")
                    mask = daymask & (stats["counts"] > 0)
                    g = stats["gram"][mask].mean(axis=0)
                    cross = stats["cross"][mask, :, 1].mean(axis=0)
                    gradient = (g @ coef - cross)[1:]
                    alpha, l1 = (0.00002, 1.0) if name == "lasso" else (0.00004, 0.5)
                    gradient += alpha * (1 - l1) * coef[1:]
                    error = np.where(coef[1:] != 0,
                                     np.abs(gradient + alpha * l1 * np.sign(coef[1:])),
                                     np.maximum(np.abs(gradient) - alpha * l1, 0))
                    kkt_error = float(error.max())
                    assert kkt_error < 1e-8
            else:
                if name == "gbdt":
                    assert model.early_stopping is False
                if hasattr(model, "n_jobs"):
                    model.set_params(n_jobs=1)
                if name == "catboost":
                    reproduced = model.predict(c["x"][x][points], thread_count=1)
                else:
                    reproduced = model.predict(c["x"][x][points])
        model_hash = digest(model_path)
    else:
        weight_path = path.parent / "factor_weights.csv"
        weights = pd.read_csv(weight_path)
        stats = np.load(FORECASTS / "statistics" / f"rank_{label}.npz")
        ic = np.nan_to_num(np.nanmean(stats["ic"][daymask], axis=0))
        expected = np.sign(ic) if "equal" in name else ic.copy()
        expected /= max(np.abs(expected).sum(), 1e-30)
        assert weights.factor.tolist() == list(c["names"])
        np.testing.assert_allclose(weights.train_ic, ic, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(weights.weight, expected, rtol=1e-12, atol=1e-14)
        source = "z" if name.startswith("z_") else "rank"
        reproduced = c["x"][source][points] @ weights.weight.to_numpy()
        model_hash = digest(weight_path)
    np.testing.assert_allclose(reproduced.astype("float32"),
                               prediction[points - r["first"]], rtol=1e-6, atol=1e-7)
    result = dict(id=path.parent.name, passed=True, model=name, label=label,
                  train_rows=int(idx.sum()), cut=cut, last_known=r["last_known"],
                  prediction_samples=len(points), kkt_error=kkt_error,
                  receipt_sha256=digest(path), model_or_weights_sha256=model_hash,
                  prediction_sha256=r["prediction_sha256"])
    print("Fit audited", path.parent.name, flush=True)
    return result


def main():
    statistics_release=json.loads((FORECASTS/"statistics_release.json").read_text())
    assert statistics_release["dataset_release_sha256"]==digest(FORECASTS/"data_release.json")
    for name,sha in statistics_release["files"].items():
        assert digest(FORECASTS/name)==sha,name
    for release_name in ("data_release.json", "training_table_release.json"):
        release = json.loads((FORECASTS / release_name).read_text())
        assert not release.get("holdout_accessed", False)
        for name, sha in release["files"].items():
            assert digest(FORECASTS / name) == sha, name
    complete = json.loads((FORECASTS / "model_matrix_complete.json").read_text())
    paths = sorted((FORECASTS / "fits").glob("*/receipt.json"))
    assert len(paths) == complete["fits"] == len(tasks()) + 8
    context()
    with ProcessPoolExecutor(max_workers=12, mp_context=multiprocessing.get_context("fork")) as pool:
        result = list(pool.map(check, paths))
    P.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result).to_csv(P / "fit_acceptance.csv", index=False)
    save(P / "fit_acceptance.json", dict(
        status="PASSED_FITS_ONLY_NOT_PHYSICAL_REPLAY", fits_checked=len(result),
        holdout_outcomes_accessed=False, source_sha256=digest(__file__),
        forecast_root=str(FORECASTS), acceptance_sha256=digest(P / "fit_acceptance.csv"),
        note="Maturity/prediction/penalized-linear KKT and train-only factor weights checked; this does not certify a portfolio return."
    ))


if __name__ == "__main__":
    main()
