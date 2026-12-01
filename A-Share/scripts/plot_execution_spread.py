"""Compare all spread scenarios and the predeclared conservative reference."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT

P = ROOT / "data/processed/a_share_execution_spread_v26"
OLD = ROOT / "data/processed/a_share_execution_operations_v25"


def run():
    out = P / "figures"
    out.mkdir(exist_ok=True)
    x = pd.read_csv(P / "comparison.csv")
    old = pd.read_csv(OLD / "comparison.csv")
    models = [
        "direction_equal",
        "ic_weight",
        "ols",
        "ridge",
        "lasso",
        "elasticnet",
        "rf",
        "extratrees",
        "xgboost",
    ]
    names = [
        "Sign equal",
        "IC weighted",
        "OLS",
        "Ridge",
        "Lasso",
        "ElasticNet",
        "RF",
        "ExtraTrees",
        "XGBoost",
    ]
    legacy = old.loc[old.variant.eq("legacy")].set_index("model").loc[models]
    pivot = x.pivot(index="model", columns="variant", values="sharpe").loc[models]
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for i, m in enumerate(models):
        a, b = legacy.loc[m, "sharpe"], pivot.loc[m, "half_tick"]
        axes[0].plot([a, b], [i, i], color="#bdc9d1", lw=2)
        axes[0].scatter(
            a,
            i,
            color="#b66b43",
            label="Legacy single-price scenario" if i == 0 else None,
            zorder=3,
        )
        axes[0].scatter(
            b,
            i,
            color="#167a78",
            label="Average price + half-tick spread floor" if i == 0 else None,
            zorder=3,
        )
    axes[0].set(
        yticks=range(9),
        yticklabels=names,
        title="All stock models | matched net Sharpe",
    )
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.15)
    ref = [
        legacy.loc["xgboost", "sharpe"],
        *pivot.loc["xgboost", ["operational", "half_tick", "full_tick"]].tolist(),
    ]
    bars = axes[1].bar(
        ["Legacy", "2bp only", "Half tick", "Full tick"],
        ref,
        color=["#b66b43", "#9bbdb9", "#167a78", "#426575"],
    )
    for bar, v in zip(bars, ref):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.015,
            f"{v:.3f}",
            ha="center",
            fontsize=10,
        )
    axes[1].set(
        ylim=(0, max(ref) * 1.16),
        ylabel="Net Sharpe",
        title="Fixed XGBoost reference | cost assumptions",
    )
    axes[1].grid(axis="y", alpha=0.15)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        "Execution robustness | fixed predictions | 2020-2024 | CNY 100m", fontsize=13
    )
    fig.savefig(out / "spread_robustness.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(11, 8),
        layout="constrained",
        sharex=True,
        height_ratios=[2, 1, 1],
    )
    cases = [
        (OLD, "legacy", "#b66b43", "Legacy"),
        (P, "operational", "#9bbdb9", "Average + 2bp only (diagnostic)"),
        (P, "half_tick", "#167a78", "Average + half-tick floor (reference)"),
        (P, "full_tick", "#426575", "Average + full-tick floor (stress)"),
    ]
    for root, v, color, label in cases:
        n = pd.read_parquet(
            root / "runs" / f"rankx_operational_xgboost__{v}" / "nav.parquet"
        )
        d = pd.to_datetime(n.trade_date)
        axes[0].plot(d, n.nav / 100000000, color=color, label=label, lw=1.3)
        axes[1].plot(d, (n.nav / n.nav.cummax() - 1) * 100, color=color, lw=1.1)
        axes[2].plot(d, n.cash / n.nav * 100, color=color, lw=0.75, alpha=0.8)
    axes[0].legend(loc="upper left", frameon=False, fontsize=9)
    axes[0].set(
        ylabel="Account NAV / CNY 100m",
        title="Same stock and market heads | cash, costs and partial fills included",
    )
    axes[1].set(ylabel="Drawdown (%)")
    axes[2].set(ylabel="Cash (%)", xlabel="Research period")
    for ax in axes:
        ax.grid(alpha=0.16)
    fig.savefig(out / "reference_account.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    run()
