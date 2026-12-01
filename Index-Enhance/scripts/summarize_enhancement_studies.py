"""Report paired net returns, risk and block-bootstrap intervals for the frozen comparisons."""

from pathlib import Path
import argparse
import json
from math import ceil

import matplotlib
import numpy as np
import pandas as pd

from build_factor_risk import PROJECT, TRADING_YEAR

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EARLY = "2022-01-01", "2023-12-31"
RECENT = "2025-01-01", "2026-11-25"
STUDIES = {
    "csi1000-strategy-sweep-v2": ("csi1000-strategy-sweep-v2", "H00852", [RECENT]),
    "csi500-strategy-transfer-v2": ("csi1000-strategy-sweep-v2", "H00905", [RECENT]),
    "csi1000-short-horizon-v1": ("csi1000-short-horizon-v1", "H00852", [RECENT]),
    "csi300-short-horizon-transfer-v1": ("csi1000-short-horizon-v1", "H00300", [RECENT]),
    "csi1000-tree-overlay-v1": ("csi1000-tree-overlay-v1", "H00852", [EARLY, RECENT]),
    "csi1000-tree-cost-v1": ("csi1000-tree-cost-v1", "H00852", [EARLY, RECENT]),
    "csi1000-tree-risk-match-v1": ("csi1000-tree-risk-match-v1", "H00852", [EARLY, RECENT]),
    "csi500-tree-transfer-v1": ("csi500-tree-transfer-v1", "H00905", [RECENT]),
    "csi300-tree-transfer-v1": ("csi300-tree-transfer-v1", "H00300", [RECENT]),
}


def block_indices(n):
    block_size = 20
    rng = np.random.default_rng(852)
    starts = rng.integers(n, size=(4000, ceil(n / block_size)))
    return ((starts[:, :, None] + np.arange(block_size)) % n).reshape(4000, -1)[:, :n]


def paired(daily, reference, strategy, start, end):
    days = daily.loc[daily["trade_date"].between(start, end)]
    returns = days.pivot(index="trade_date", columns="strategy", values="net_return")
    returns[reference] = days.groupby("trade_date")["official_return"].first()
    samples = [("full", returns)]
    samples.extend((str(year), df) for year, df in returns.groupby(returns.index.str[:4]))
    for period, frame in samples:
        if frame.isna().any().any():
            raise ValueError("The daily return comparison requires a shared complete calendar")
        loc = block_indices(len(frame))
        for name in ("F1", strategy):
            a = frame[name].to_numpy()
            gross = np.r_[1.0, np.cumprod(1 + a)]
            drawdown = -(gross / np.maximum.accumulate(gross) - 1).min()
            annual = np.expm1(np.log1p(a).mean() * TRADING_YEAR)
            trades = days.loc[days["strategy"].eq(name) & days["trade_date"].isin(frame.index)]
            goes_against = (reference, "B0") if name == "F1" else (reference, "B0", "F1")
            for baseline in goes_against:
                b = frame[baseline].to_numpy()
                active = a - b
                te = active.std(ddof=1) * np.sqrt(TRADING_YEAR)
                log_return_spread = np.log1p(a) - np.log1p(b)
                interval = np.expm1(np.quantile(log_return_spread[loc].mean(axis=1) * TRADING_YEAR, [.025, .975]))
                yield dict(
                    period=period, start=frame.index[0], end=frame.index[-1], days=len(frame),
                    strategy=name, reference=baseline,
                    annual_net_excess=np.expm1(log_return_spread.mean() * TRADING_YEAR),
                    excess_ci_lower=interval[0], excess_ci_upper=interval[1],
                    annual_tracking_error=te, active_sharpe=active.mean() * TRADING_YEAR / te if te else np.nan,
                    annual_volatility=a.std(ddof=1) * np.sqrt(TRADING_YEAR), annual_net_return=annual,
                    max_drawdown=drawdown, calmar=annual / drawdown if drawdown else np.nan,
                    annual_one_way_turnover=trades["turnover_one_way"].mean() * TRADING_YEAR,
                    annual_cost=trades["cost_fraction"].mean() * TRADING_YEAR,
                )


def plot_excess(curves, output):
    rows = ceil(len(curves) / 2)
    fig, axes = plt.subplots(rows, 2, figsize=(13, 3 * rows), layout="constrained", squeeze=False)
    for ax, (name, data) in zip(axes.flat, curves):
        ax.plot(data.index, data["F1"], label="F1 vs B0", color="#4263a3")
        ax.plot(data.index, data["selected"], label="Selected vs B0", color="#ab512d")
        ax.axhline(0, lw=.8, color="#adb4bd")
        ax.set_title(name, loc="left", fontsize=10)
        ax.set_ylabel("Net excess (%)")
        ax.grid(axis="y", alpha=.22)
    for ax in list(axes.flat)[len(curves):]:
        ax.set_visible(False)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Index-enhancement tests at 10 bp per side", fontsize=16)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results, curves = [], []
    for study, (origin, reference, samples) in STUDIES.items():
        root = PROJECT / "analysis"
        exploratory = study in {"csi1000-tree-cost-v1", "csi1000-tree-risk-match-v1"}
        meta = json.loads((root / origin / "selection.json").read_text())
        candidate = next(
            meta[k] for k in ("selected_on_2024", "selected_on_2021", "fixed_candidate", "transfer_candidate") if k in meta
        )
        for path in sorted((root / study).glob("cost-*/daily.csv")):
            fee = int(path.parent.name.removeprefix("cost-"))
            daily = pd.read_csv(path, dtype={"trade_date": str})
            for start, end in samples:
                for row in paired(daily, reference, candidate, start, end):
                    results.append(dict(study=study, cost_bp_each_side=fee, sample_start=start, **row))
                if fee == 10:
                    sub = daily.loc[daily["trade_date"].between(start, end)]
                    wide = sub.pivot(index="trade_date", columns="strategy", values="net_return")
                    logs = np.log1p(wide[["F1", candidate]]).sub(np.log1p(wide["B0"]), axis=0)
                    excess = 100 * np.expm1(logs.cumsum()).rename(columns={candidate: "selected"})
                    excess.index = pd.to_datetime(excess.index)
                    label = f"{candidate} (exploratory)" if exploratory else candidate
                    title = f"{reference} · {label} · {start[:4]}–{end[:4]}"
                    curves.append((title, excess))
    pd.DataFrame(results).to_csv(args.output / "paired_comparison.csv", index=False)
    plot_excess(curves, args.output / "net_excess.png")


if __name__ == "__main__":
    main()
