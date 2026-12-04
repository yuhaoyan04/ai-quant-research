"""Render report charts from the archived cost grid and synthetic comparison."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from audit_execution_costs import REFERENCES, SLIPPAGE_BP
from index_paths import ENHANCEMENT


COLORS = {"weekly": "#096956", "phase_a": "#416ca1", "phase_b": "#ac6b3b"}


def archived_pressure(output):
    path = ENHANCEMENT / "analysis/csi1000-archived-execution-costs-v1/metrics.csv"
    frame = pd.read_csv(path)
    frame = frame.loc[frame.window.eq("2022–2024") & frame.scenario.str.startswith("components_slip_")].copy()
    frame["slippage_bp"] = frame.scenario.str.extract(r"([0-9]+)bp$").astype(int)
    fig, ax = plt.subplots(figsize=(8.2, 4.1), layout="constrained")
    for name, label, key in (("xgb_top_bottom", "周频双尾", "weekly"),
                             ("tail_biweekly_a", "双周 A", "phase_a"),
                             ("tail_biweekly_b", "双周 B", "phase_b")):
        values = frame.loc[frame.strategy.eq(name) & frame.reference.eq(REFERENCES[name])].sort_values("slippage_bp")
        if list(values.slippage_bp) != list(SLIPPAGE_BP):
            raise ValueError(f"Incomplete slippage grid for {name}")
        ax.plot(values.slippage_bp, values.active_sharpe, marker="o", label=label,
                color=COLORS[key], linewidth=2.4 if key == "weekly" else 1.5)
        marked = values.loc[values.slippage_bp.eq(8), "active_sharpe"].item()
        ax.annotate(f"{marked:.2f}", (8, marked), xytext=(6, 5), textcoords="offset points", color=COLORS[key])
    ax.axhline(0, color="#607076", linewidth=.7)
    ax.set(title="交易摩擦上升时，周频超额如何变化", xlabel="单边滑点假设（bp）", ylabel="主动 Sharpe",
           xticks=SLIPPAGE_BP)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.23)
    fig.savefig(output / "weekly-cost-sensitivity.png", dpi=170)
    plt.close(fig)


def synthetic_tradeoff(source, output):
    rows = pd.read_csv(source).set_index(["regime", "arm"])
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), layout="constrained")
    for ax, field, title in zip(axes, ("fees_bp_of_daily_nav", "net_excess_bp"),
                                ("累计成交费用（bp）", "相对同日被动的累计净超额（bp）"), strict=True):
        for arm, label, color, offset in (("full_tilt", "原目标", "#96a8b0", -.18),
                                          ("cost_aware", "成本约束", COLORS["weekly"], .18)):
            bars = ax.bar(np.arange(2) + offset, [rows.loc[(r, arm), field] for r in ("persistent", "weekly_flip")],
                          width=.32, label=label, color=color)
            ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
        ax.set_xticks(np.arange(2), ["信号持续", "信号每周翻转"])
        ax.set_title(title)
        ax.margins(y=.20)
        ax.grid(axis="y", alpha=.20)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False)
    fig.savefig(output / "weekly-synthetic-tradeoff.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font", type=Path, help="Optional path to a Chinese font")
    args = parser.parse_args()
    if args.font:
        font_manager.fontManager.addfont(args.font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=args.font).get_name()
    else:
        plt.rcParams["font.family"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "Microsoft YaHei", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    args.output.mkdir(parents=True, exist_ok=True)
    archived_pressure(args.output)
    synthetic_tradeoff(args.synthetic, args.output)
