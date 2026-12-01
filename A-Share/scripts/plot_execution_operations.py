"""Publication-ready comparisons of the execution contract, using research data only."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from run_execution_operations import CONFIG


def run():
    cfg = yaml.safe_load(CONFIG.read_text())
    p = ROOT / cfg["output"]
    out = p / "figures"
    out.mkdir(exist_ok=True)
    c = pd.read_csv(p / "comparison.csv")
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
    labels = [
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
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    values = c.pivot(index="model", columns="variant", values="sharpe").loc[models]
    for i, row in enumerate(values.itertuples()):
        a, b = row.legacy, row.operational
        axes[0].plot([a, b], [i, i], color="#b9c4cd", lw=2)
        axes[0].scatter(
            a, i, color="#b66b43", label="Legacy contract" if i == 0 else None, zorder=3
        )
        axes[0].scatter(
            b,
            i,
            color="#167a78",
            label="Operational contract" if i == 0 else None,
            zorder=3,
        )
    axes[0].set(
        yticks=range(9), yticklabels=labels, title="Matched net Sharpe | same forecasts"
    )
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.2)
    costs = pd.read_csv(p / "rounding_cost.csv")
    buckets = ["<3", "3-5", "5-10", "10-20", "20-50", "50+"]
    x = np.arange(len(buckets))
    for i, (name, color) in enumerate(
        [("legacy", "#b66b43"), ("operational", "#167a78")]
    ):
        series = (
            costs.loc[costs.variant.eq(name)]
            .set_index("price_bucket")
            .weighted_rounding_excess_bps.reindex(buckets)
        )
        axes[1].bar(x + (i - 0.5) * 0.34, series, width=0.34, color=color, label=name)
    axes[1].set(
        xticks=x,
        xticklabels=buckets,
        xlabel="Stock price (CNY)",
        ylabel="Extra cost from rounding (bp)",
        title="Price-rounding cost | fixed XGBoost head",
    )
    axes[1].grid(axis="y", alpha=0.15)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )
    fig.suptitle(
        "Execution assumptions, not a new prediction model | 2020-2024 | CNY 100m",
        fontsize=13,
    )
    fig.savefig(out / "execution_comparison.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(11, 8),
        sharex=True,
        layout="constrained",
        height_ratios=[2, 1, 1],
    )
    for v, color, label in [
        ("legacy", "#b66b43", "Legacy"),
        ("cash_start", "#6e7f91", "Opening-window cash"),
        ("operational", "#167a78", "Average price + opening cash + expiry"),
    ]:
        n = pd.read_parquet(
            p / "runs" / f"rankx_operational_xgboost__{v}" / "nav.parquet"
        )
        dates = pd.to_datetime(n.trade_date)
        axes[0].plot(dates, n.nav / 100000000, color=color, label=label, lw=1.5)
        axes[1].plot(dates, (n.nav / n.nav.cummax() - 1) * 100, color=color, lw=1.1)
        axes[2].plot(dates, n.cash / n.nav * 100, color=color, lw=0.8, alpha=0.8)
    axes[0].set(
        ylabel="Account NAV / CNY 100m",
        title="Fixed XGBoost reference: full account, costs and partial fills",
    )
    axes[0].legend(loc="upper left", frameon=False)
    axes[1].set(ylabel="Drawdown (%)")
    axes[2].set(ylabel="Cash (%)", xlabel="Research period")
    for ax in axes:
        ax.grid(alpha=0.17)
    fig.savefig(out / "reference_account.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 3), layout="constrained")
    ax.axis("off")
    steps = [
        ("Signal day close", "Factors + prediction\nNo same-day entry"),
        ("Next day 14:45", "Known quote + status\nCash budget frozen"),
        ("14:49", "Net sleeves\nSubmit protected orders"),
        ("14:50-14:55", "VWAP + capacity\nActual partial fills"),
        ("14:55 / close", "Cancel residual\nMark actual inventory"),
    ]
    for i, (title, body) in enumerate(steps):
        x = i * 2.35
        ax.text(
            x,
            0.65,
            title,
            fontsize=11,
            weight="bold",
            ha="center",
            va="center",
            color="#124c50",
        )
        ax.add_patch(
            FancyBboxPatch(
                (x - 0.98, -0.24),
                1.96,
                0.58,
                boxstyle="round,pad=.035,rounding_size=.05",
                facecolor="#edf5f4",
                edgecolor="#a9c7c2",
            )
        )
        ax.text(x, 0.05, body, ha="center", va="center", fontsize=9)
        if i < 4:
            ax.annotate(
                "",
                xy=(x + 1.29, 0.05),
                xytext=(x + 1.05, 0.05),
                arrowprops=dict(arrowstyle="->", color="#648b8e", lw=1.5),
            )
    ax.set(xlim=(-1.15, 10.65), ylim=(-0.65, 1.2))
    fig.suptitle(
        "Operational timeline | forecasts, orders, fills and positions remain separate",
        fontsize=13,
    )
    fig.savefig(out / "operational_timeline.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    run()
