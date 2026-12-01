"""Visualize all models and modules, without selecting the best replay."""

import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from run_framework_transfer import CONFIG


def run():
    cfg = yaml.safe_load(CONFIG.read_text())
    root = ROOT / cfg["output"]
    output = root / "figures"
    output.mkdir(exist_ok=True)
    pairs = (
        pd.read_csv(root / "model_pairs.csv")
        .set_index("model")
        .loc[cfg["stock_models"]]
    )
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
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    for ax, key, title, scale in zip(
        axes,
        ["sharpe", "annual_gross_turnover", "max_drawdown"],
        ["Net Sharpe", "Annual gross turnover (x)", "Maximum drawdown (%)"],
        [1, 1, 100],
    ):
        for i, (_, row) in enumerate(pairs.iterrows()):
            a, b = row[f"baseline_{key}"] * scale, row[f"full_{key}"] * scale
            ax.plot([a, b], [i, i], color="#b9c4cd", lw=2, zorder=1)
            ax.scatter(
                a,
                i,
                color="#b66b43",
                s=35,
                label="Baseline" if i == 0 else None,
                zorder=2,
            )
            ax.scatter(
                b,
                i,
                color="#167a78",
                s=35,
                label="Full framework" if i == 0 else None,
                zorder=2,
            )
        ax.set(yticks=range(9), yticklabels=labels, title=title)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.15)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        fontsize=9,
    )
    fig.suptitle(
        "Matched framework transfer | 9 stock models | 2020-2024 | CNY 100m",
        fontsize=13,
    )
    fig.savefig(output / "model_transfer.png", dpi=170)
    plt.close(fig)
    frame = (
        pd.read_csv(root / "component_effects.csv")
        .pivot(index="model", columns="component", values="mean_marginal_delta_sharpe")
        .loc[
            cfg["stock_models"], ["defensive", "buffer", "inverse_volatility", "market"]
        ]
    )
    fig, ax = plt.subplots(figsize=(9, 5.6), layout="constrained")
    bound = abs(frame.to_numpy()).max()
    im = ax.imshow(
        frame.to_numpy(), cmap="RdBu", vmin=-bound, vmax=bound, aspect="auto"
    )
    for i in range(9):
        for j in range(4):
            v = frame.iloc[i, j]
            ax.text(
                j,
                i,
                f"{v:+.3f}",
                ha="center",
                va="center",
                color="white" if abs(v) > bound * 0.65 else "#172c3a",
            )
    ax.set(
        yticks=range(9),
        yticklabels=labels,
        xticks=range(4),
        xticklabels=[
            "Defensive score",
            "Buffer package",
            "Inverse-vol weights",
            "Ridge exposure",
        ],
        title="Marginal change in net Sharpe | average over 8 matched contexts",
    )
    fig.colorbar(im, ax=ax, label="Delta Sharpe")
    fig.savefig(output / "component_transfer.png", dpi=170)
    plt.close(fig)
    b = (
        pd.read_csv(root / "controller_comparison.csv")
        .pivot(index="model", columns="controller", values="sharpe")
        .loc[
            cfg["stock_models"],
            [
                "full",
                "external_constant",
                "dual_hysteresis",
                "external_boost",
                "external_consensus",
                "external_ridge",
            ],
        ]
    )
    fig, ax = plt.subplots(figsize=(10, 5.6), layout="constrained")
    im = ax.imshow(b, cmap="YlGnBu", aspect="auto", vmin=0.7, vmax=1.6)
    for i in range(9):
        for j in range(6):
            ax.text(
                j,
                i,
                f"{b.iloc[i,j]:.3f}",
                ha="center",
                va="center",
                color="white" if b.iloc[i, j] > 1.27 else "#172c3a",
            )
    ax.set(
        yticks=range(9),
        yticklabels=labels,
        xticks=range(6),
        xticklabels=[
            "Full target",
            "Fixed 59.25%",
            "MA rule",
            "Tree",
            "Ridge/tree mean",
            "Ridge",
        ],
        title="Market controller swaps | same defensive score, buffer and inverse-vol weights",
    )
    fig.colorbar(im, ax=ax, label="Net Sharpe")
    fig.savefig(output / "controller_transfer.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    CONFIG = parser.parse_args().config.resolve()
    run()
