"""Conditional paired uncertainty and market-head forecast diagnostics."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from research_market_allocation import CFG, P, PARENT
from quant_research.ingest import ROOT
from fit_rich_factor_study import write_json


def paired_sharpe_interval(candidate, reference, seed=42, repetitions=800, block=20):
    a = np.asarray(candidate, dtype=float)
    b = np.asarray(reference, dtype=float)
    if (
        a.ndim != 1
        or a.shape != b.shape
        or len(a) < block
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Aligned finite daily returns required")
    rng = np.random.default_rng(seed)
    n = len(a)
    starts = rng.integers(n, size=(repetitions, (n + block - 1) // block))
    ix = ((starts[..., None] + np.arange(block)) % n).reshape(repetitions, -1)[:, :n]

    def sharpe(x):
        std = x.std(axis=1, ddof=1)
        return np.divide(
            np.sqrt(252) * x.mean(axis=1), std, out=np.zeros(len(x)), where=std > 0
        )

    d = sharpe(a[ix]) - sharpe(b[ix])
    return np.quantile(d, [0.025, 0.975]).tolist()


def run():
    assert (P / "audit.json").exists()
    rows = []
    for model in CFG["models"]:
        root = P / "fold_2020/backtest/runs"
        ref = pd.read_parquet(root / f"v33_2020_{model}__reference/nav.parquet")
        dates = pd.to_datetime(ref.trade_date)
        for variant in CFG["variants"][1:] + (
            ["ridge_recent"] if (P / "recent_control_results.csv").exists() else []
        ):
            source = (
                P / "recent_control/fold_2020/runs"
                if variant == "ridge_recent"
                else root
            )
            nav = pd.read_parquet(source / f"v33_2020_{model}__{variant}/nav.parquet")
            assert dates.equals(pd.to_datetime(nav.trade_date))
            low, high = paired_sharpe_interval(nav["return"], ref["return"])
            rows.append(
                dict(
                    model=model,
                    variant=variant,
                    lower=low,
                    upper=high,
                    conditional=True,
                    period="2020-2024",
                )
            )
    pd.DataFrame(rows).to_csv(P / "paired_uncertainty.csv", index=False)
    context_root = ROOT / "data/processed/a_share_market_exposure_scores_repaired_v24"
    m = json.loads((context_root / "manifest.json").read_text())
    context = pd.read_parquet(context_root / "audit_context.parquet")[
        m["context_columns"]
    ]
    ctx = np.load(PARENT / "inputs/context.npz")
    valid = np.isfinite(ctx["y5"])
    target = (
        pd.Series(ctx["y5"][valid], index=pd.to_datetime(ctx["dates"][valid]))
        .groupby(level=0)
        .mean()
    )
    diagnostics = []
    for year in CFG["folds"]:
        for kind in ["ridge", "huber"]:
            model = joblib.load(P / f"fold_{year}/{kind}_market.joblib")
            x = (
                (context.fillna(model["medians"]) - model["means"]) / model["scales"]
            ).clip(-8, 8)
            forecast = pd.Series(
                model["model"].predict(x.to_numpy()), index=context.index
            )
            use = (context.index >= pd.Timestamp(f"{year}-01-01")) & target.reindex(
                context.index
            ).notna()
            actual = target.reindex(context.index).loc[use]
            p = forecast.loc[use]
            diagnostics.append(
                dict(
                    fold=year,
                    kind=kind,
                    days=int(use.sum()),
                    correlation=float(spearmanr(p, actual).statistic),
                    mean_error=float((p - actual).mean()),
                    rmse=float(np.sqrt(((p - actual) ** 2).mean())),
                )
            )
    pd.DataFrame(diagnostics).to_csv(
        P / "market_prediction_diagnostics.csv", index=False
    )
    write_json(
        P / "uncertainty_notes.json",
        dict(
            holdout_accessed=False,
            method="Paired circular moving-block bootstrap on 2020-2024 daily net returns; same 20-session blocks, 800 repetitions, seed42",
            interpretation="Conditional on already researched historical variants. No correction for repeated historical selection or multiple comparisons; not an independent validation.",
        ),
    )


if __name__ == "__main__":
    run()
