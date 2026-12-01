"""Fit linear long-only softmax portfolios with pre-2020 return-risk objectives."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
import yaml
from quant_research.close1d_baselines import load_study, score_output
from quant_research.experiment_registry import sha256_file
from quant_research.ingest import ROOT
from fit_close1d_screened_rf import research_target
from build_close5d_sharpe_scores import ranks
from stage_close1d_research_replay import load_json

OUTPUT = ROOT / "data/processed/a_share_portfolio_loss_scores_v7"
SPEC = {
    "sharpe10": ("sharpe", 0.01),
    "sharpe30": ("sharpe", 0.03),
    "downside10": ("downside", 0.01),
}


def portfolio_objective(theta, x, y, starts, counts, mode, penalty):
    logits = x @ theta
    logits -= np.repeat(np.maximum.reduceat(logits, starts), counts)
    w = np.exp(logits)
    w /= np.repeat(np.add.reduceat(w, starts), counts)
    returns = np.add.reduceat(w * y, starts)
    mean = returns.mean()
    negative = np.minimum(returns, 0)
    variance = np.mean(negative**2) if mode == "downside" else np.var(returns)
    scale = np.sqrt(variance + 1e-8)
    loss = -mean / scale + penalty * (theta @ theta)
    risk = negative if mode == "downside" else returns - mean
    derivative = (-1 / scale + mean * risk / scale**3) / len(returns)
    influence = w * (y - np.repeat(returns, counts)) * np.repeat(derivative, counts)
    gradient = x.T @ influence + 2 * penalty * theta
    return loss, gradient


def run():
    if (OUTPUT / "manifest.json").exists():
        return
    config = ROOT / "config/close1d_seasoned.yaml"
    cfg = yaml.safe_load(config.read_text())
    parent = ROOT / cfg["prepared_research"]
    m = load_json(parent / "manifest.json")
    assert not m["holdout_materialized"] and all(
        int(year) < 2025 for year in m["partitions"]
    )
    assert m["config_sha256"] == sha256_file(config)
    study, m = research_target(load_study(parent, m, "rankx"), m, "vwap5d")
    mask = study.masks["2020"]
    first = np.searchsorted(study.dates, np.datetime64("2020-01-01"))
    assert study.known[mask].max() < np.datetime64("2020-01-01")
    x, y = study.x[mask], study.y[mask]
    _, counts = np.unique(study.dates[mask], return_counts=True)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    predictions, parameters, audits = {}, {}, {}
    for name, (mode, penalty) in SPEC.items():
        result = minimize(
            portfolio_objective,
            np.zeros(x.shape[1]),
            args=(x, y, starts, counts, mode, penalty),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-3, 3)] * x.shape[1],
            options={"maxiter": 80, "ftol": 1e-8},
        )
        if not np.isfinite(result.x).all():
            raise ValueError("Nonfinite portfolio loss fit")
        predictions[name] = study.x[first:] @ result.x
        parameters[name] = result.x
        audits[name] = {
            "mode": mode,
            "penalty": penalty,
            "converged": bool(result.success),
            "iterations": result.nit,
            "objective": float(result.fun),
            "message": str(result.message),
        }
        print(name, audits[name], flush=True)
    oldroot = ROOT / "data/processed/a_share_pipeline_scores_v6"
    old = load_json(oldroot / "manifest.json")
    source = oldroot / old["scores"]["path"]
    assert (
        not old["holdout_accessed"] and sha256_file(source) == old["scores"]["sha256"]
    )
    fields = ["security_id", "trade_date", "available_date"]
    book = pq.read_table(source, columns=[*fields, "liquid_reference_score"])
    assert book.select(fields).equals(study.keys.slice(first).select(fields))
    reference = ranks(book["liquid_reference_score"].to_numpy(), study.dates[first:])
    for name, pred in list(predictions.items()):
        predictions[f"mix_{name}"] = 0.75 * reference + 0.25 * ranks(
            pred, study.dates[first:]
        )
    result = score_output(
        OUTPUT,
        Path("fitted"),
        predictions,
        study,
        first,
        m["folds"]["2020"]["test"],
        30,
    )
    pd.DataFrame(parameters, index=m["factor_columns"]).rename_axis("factor").to_csv(
        OUTPUT / "coefficients.csv"
    )
    receipt = {
        **old,
        **result,
        "factor_columns": m["factor_columns"],
        "strategies": {
            f"rankx_utility_{name}_vwap5d": f"{name}_score" for name in predictions
        },
        "training_rows": int(mask.sum()),
        "last_training_known": str(study.known[mask].max()),
        "objectives": audits,
        "coefficients_sha256": sha256_file(OUTPUT / "coefficients.csv"),
        "runner_sha256": sha256_file(Path(__file__)),
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=16):
        run()
