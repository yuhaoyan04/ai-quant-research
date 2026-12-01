"""Export complete-period net account curves and exposure tradeoffs."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from summarize_sharpe_research import OUTPUT, case_uid


def run():
    comparison = pd.read_csv(OUTPUT / "comparison.csv")
    returns = pd.read_parquet(OUTPUT / "daily_returns.parquet")
    best = comparison.iloc[0]
    baseline = case_uid(
        "a_share_broad_v7", "matrix", "rankx_broad_enhanced_vwap5d__dual_hysteresis"
    )
    intraday = comparison.loc[
        comparison.replay_group.isin(
            ["a_share_afternoon_v16", "a_share_intraday_path_v18"]
        )
    ].iloc[0]
    selected = [
        (baseline, "Previous baseline"),
        (best.strategy, "Best research candidate"),
        (intraday.strategy, "Intraday features"),
    ]
    # Keep the curve only once if the new intraday model is itself the best candidate.
    seen = set()
    selected = [
        (name, label)
        for name, label in selected
        if not (name in seen or seen.add(name))
    ]
    benchmarks = pd.read_parquet(
        ROOT / "data/processed/a_share_framework_benchmarks_v1/daily.parquet"
    )
    levels = (
        benchmarks.query("return_type == 'total_return'")
        .pivot(index="tradeDate", columns="benchmark", values="close")
        .sort_index()
    )
    levels.index = pd.to_datetime(levels.index, format="%Y%m%d")
    benchmark = levels.pct_change(fill_method=None).reindex(returns.index).CSI500
    directory = OUTPUT / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
        constrained_layout=True,
    )
    for name, label in selected:
        wealth = (1 + returns[name]).cumprod()
        axes[0].plot(wealth.index, wealth, label=label, lw=1.5)
        drawdown = wealth / wealth.cummax().clip(lower=1) - 1
        axes[1].plot(drawdown.index, drawdown, lw=1.2)
    index_wealth = (1 + benchmark).cumprod()
    axes[0].plot(
        index_wealth.index,
        index_wealth,
        color=".45",
        ls="--",
        label="CSI500 total return",
    )
    axes[0].set_ylabel("Net wealth / initial capital")
    axes[1].set_ylabel("Drawdown")
    axes[0].legend(frameon=False, loc="upper left")
    axes[1].set_xlim(pd.Timestamp("2020-01-01"), pd.Timestamp("2024-12-31"))
    axes[0].set_title(
        "CNY 100 million, long only, five sleeves | 2020-2024 research replay"
    )
    fig.savefig(directory / "nav_comparison.png", dpi=160)
    plt.close(fig)
    names = [name for name, label in selected]
    labels = [label for name, label in selected]
    data = comparison.set_index("strategy").loc[names]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, column, title, multiplier in zip(
        axes,
        ["sharpe", "annual_gross_turnover", "mean_cash_weight"],
        ["Net Sharpe", "Annual gross turnover", "Average cash (%)"],
        [1, 1, 100],
    ):
        vals = data[column].to_numpy() * multiplier
        ax.bar(
            np.arange(len(vals)),
            vals,
            color=["#526c8e", "#1a8b87", "#bd7f37"][: len(vals)],
        )
        ax.set_xticks(
            np.arange(len(vals)),
            ["Baseline", "Best", "Intraday"][: len(vals)],
            rotation=15,
        )
        ax.set_title(title)
        for i, value in enumerate(vals):
            ax.text(i, value, f"{value:.2f}", ha="center", va="bottom")
        ax.set_ylim(0, max(vals) * 1.2)
    fig.savefig(directory / "exposure_tradeoffs.png", dpi=160)
    plt.close(fig)
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "comparison_sha256": sha256_file(OUTPUT / "comparison.csv"),
                "selected": names,
                "post_selection_research_only": True,
                "files": {p.name: sha256_file(p) for p in directory.glob("*.png")},
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    run()
