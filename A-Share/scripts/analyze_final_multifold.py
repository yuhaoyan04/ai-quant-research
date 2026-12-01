"""Audit actual ledgers; summarize paired overlapping folds and calendar years."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import numpy as np
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file as sha
from fit_final_multifold import CFG, P
from fit_rich_factor_study import write_json
import analyze_execution_operations as operations


def audit_fold(year):
    root = P / f"fold_{year}" / "backtest"
    m = json.loads((root / "runs/manifest.json").read_text())
    assert not m["holdout_accessed"]
    for name, digest in m["files"].items():
        assert sha(root / "runs" / name) == digest
    operations.P = root
    operations.POLICIES = m["portfolios"]
    operations.SPREAD_STUDY = False
    rows = pd.read_csv(root / "design.csv").to_dict("records")
    for r in rows:
        r["expected_sessions"] = m["sessions"]
    with ProcessPoolExecutor(
        max_workers=8, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        audits = list(pool.map(operations.audit_case, rows))
    print("Operational audit passed fold", year, flush=True)
    return audits


def yearly(path, fold):
    nav = pd.read_parquet(path)
    nav.trade_date = pd.to_datetime(nav.trade_date)
    rows = []
    for name, g in nav.groupby("strategy", sort=False):
        g = g.sort_values("trade_date")
        g["return"] = g.nav.pct_change().fillna(0)
        for y, part in g.groupby(g.trade_date.dt.year):
            r = part["return"].to_numpy()
            wealth = np.r_[1, np.cumprod(1 + r)]
            std = np.std(r, ddof=1)
            rows.append(
                dict(
                    fold=fold,
                    strategy=name,
                    year=y,
                    sharpe=float(np.sqrt(252) * r.mean() / std) if std > 0 else 0,
                    total_return=float(wealth[-1] - 1),
                    max_drawdown=float(
                        (1 - wealth / np.maximum.accumulate(wealth)).max()
                    ),
                    sessions=len(r),
                    mean_cash_weight=(
                        float(part.cash_weight.mean())
                        if "cash_weight" in part
                        else float((part.cash / part.nav).mean())
                    ),
                )
            )
    return rows


def run():
    tables = []
    audits = []
    years = []
    ics = []
    for year in CFG["folds"]:
        root = P / f"fold_{year}" / "backtest"
        m = json.loads((root / "runs/manifest.json").read_text())
        t = pd.read_csv(root / "runs/summary.csv").merge(
            pd.read_csv(root / "design.csv"), on="strategy", validate="one_to_one"
        )
        t["fold"] = year
        tables.append(t)
        audits += audit_fold(year)
        years += yearly(root / "runs/nav_curves.parquet", year)
        ic = pd.read_parquet(P / f"fold_{year}/scores/fitted/daily_ic.parquet")
        for model in CFG["methods"]:
            ics.append(
                dict(
                    fold=year,
                    model=model,
                    mean_ic=float(ic[model].mean()),
                    icir=float(ic[model].mean() / ic[model].std(ddof=1)),
                    ic_days=int(ic[model].notna().sum()),
                )
            )
    results = pd.concat(tables, ignore_index=True)
    results.to_csv(P / "all_results.csv", index=False)
    results.groupby(["model", "variant"])[
        [
            "sharpe",
            "cagr",
            "calmar",
            "max_drawdown",
            "annual_gross_turnover",
            "mean_cash_weight",
            "mean_holdings",
            "share_fill_fraction",
        ]
    ].agg(["median", "min", "max"]).to_csv(P / "five_fold_summary.csv")
    ic = pd.DataFrame(ics)
    ic.to_csv(P / "factor_return_ic_folds.csv", index=False)
    ic.groupby("model")[["mean_ic", "icir"]].agg(["median", "min", "max"]).to_csv(
        P / "factor_return_ic_summary.csv"
    )
    pd.DataFrame(years).to_csv(P / "calendar_year_results.csv", index=False)
    pd.DataFrame(audits).to_csv(P / "execution_audit.csv", index=False)
    contrasts = []
    base = results.loc[
        results.variant.eq("framework") & results.model.eq("xgb_final")
    ].set_index("fold")
    for (model, variant), group in results.groupby(["model", "variant"]):
        d = group.set_index("fold").sharpe - base.sharpe
        contrasts.append(
            dict(
                model=model,
                variant=variant,
                median_delta_sharpe=float(d.median()),
                min_delta=float(d.min()),
                max_delta=float(d.max()),
                better_folds=int((d > 0).sum()),
            )
        )
    pd.DataFrame(contrasts).to_csv(P / "paired_contrasts.csv", index=False)
    if (P / "walkforward/runs/manifest.json").exists():
        pd.DataFrame(
            yearly(P / "walkforward/runs/nav_curves.parquet", "walkforward")
        ).to_csv(P / "walkforward/calendar_year_results.csv", index=False)
    write_json(
        P / "analysis.json",
        dict(
            holdout_accessed=False,
            folds=5,
            cases=len(results),
            audited_orders=sum(x["orders"] for x in audits),
            audited_fills=sum(x["fills"] for x in audits),
            folds_are_not_independent=True,
            each_fold_uses_fixed_model_and_no_hyperparameter_search=True,
            purge=pd.read_csv(P / "purge_audit.csv").to_dict("records"),
        ),
    )


if __name__ == "__main__":
    run()
