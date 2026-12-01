"""Conditional paired intervals and an ex-post beginning-of-day exposure benchmark."""

import json
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from research_portfolio_execution_v34 import P, CFG
from analyze_portfolio_execution_v34 import canonical_root
from analyze_market_allocation import paired_sharpe_interval
from fit_rich_factor_study import write_json


def run():
    b = pd.read_parquet(
        ROOT / "data/processed/a_share_framework_benchmarks_v1/daily.parquet"
    )
    b = b.loc[b.return_type.eq("total_return")].copy()
    b["date"] = pd.to_datetime(b.tradeDate, format="%Y%m%d")
    assert b.date.max() < pd.Timestamp("2025-01-01")
    benchmarks = (
        b.pivot(index="date", columns="benchmark", values="close")
        .sort_index()
        .pct_change(fill_method=None)
    )
    rows = []
    intervals = []
    for year in CFG["folds"]:
        root = canonical_root(year) / "runs"
        for model in CFG["models"]:
            reference = pd.read_parquet(
                root / f"v34_{year}_{model}__reference_volume_impact/nav.parquet"
            )
            for alloc in CFG["allocations"]:
                nav = pd.read_parquet(
                    root / f"v34_{year}_{model}__{alloc}_volume_impact/nav.parquet"
                )
                dates = pd.DatetimeIndex(nav.trade_date)
                r = nav["return"].to_numpy()
                exposure = (
                    (1 - nav.cash.shift(1) / nav.nav.shift(1)).fillna(0).to_numpy()
                )
                assert (
                    np.isfinite(exposure).all()
                    and ((exposure >= 0) & (exposure <= 1 + 1e-9)).all()
                )
                annual = 365.25 / (dates[-1] - dates[0]).days
                for name in benchmarks:
                    full = benchmarks[name].reindex(dates).to_numpy()
                    assert np.isfinite(full).all()
                    matched = exposure * full
                    active = r - matched
                    rows.append(
                        dict(
                            fold=year,
                            model=model,
                            allocation=alloc,
                            benchmark=name,
                            net_cagr=float(np.prod(1 + r) ** annual - 1),
                            full_index_cagr=float(np.prod(1 + full) ** annual - 1),
                            matched_index_cagr=float(
                                np.prod(1 + matched) ** annual - 1
                            ),
                            relative_wealth_cagr=float(
                                (np.prod(1 + r) / np.prod(1 + matched)) ** annual - 1
                            ),
                            matched_information_ratio=float(
                                np.sqrt(252) * active.mean() / active.std(ddof=1)
                            ),
                        )
                    )
                if year == 2020 and alloc in ["joint_cash", "joint_sticky"]:
                    lo, hi = paired_sharpe_interval(r, reference["return"].to_numpy())
                    intervals.append(
                        dict(
                            model=model,
                            allocation=alloc,
                            lower=lo,
                            upper=hi,
                            period="2020-2024",
                            conditional=True,
                        )
                    )
    pd.DataFrame(rows).to_csv(P / "exposure_matched_benchmarks.csv", index=False)
    pd.DataFrame(intervals).to_csv(P / "paired_uncertainty.csv", index=False)
    write_json(
        P / "attribution_notes.json",
        dict(
            holdout_accessed=False,
            benchmark="Previous close invested-stock weight multiplied by same-day official total-return index, cash return zero. Evaluation-only counterfactual; no lookahead input to strategy.",
            qualification="Does not remove industry/size/style effects or intraday exposure changes; not proof of pure stock-selection alpha.",
            bootstrap="Paired circular 20-day blocks, 800 draws, seed42; historical conditional intervals, no multiple-selection adjustment.",
        ),
    )


if __name__ == "__main__":
    run()
