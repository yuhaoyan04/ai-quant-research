"""Regenerate current report figures from public CSVs; no private data access."""

from pathlib import Path
import os
import subprocess
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from index_research.research import fee_rates


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results/research_v2"
FIG = ROOT / "docs/figures"
try:
    font = os.environ.get("INDEX_CJK_FONT") or subprocess.check_output(
        ["fc-match", "-f", "%{file}", "Noto Sans CJK SC"], text=True
    )
    font_manager.fontManager.addfont(font)
except (OSError, subprocess.SubprocessError):
    pass
plt.rcParams.update(
    {
        "font.family": "Noto Sans CJK SC",
        "axes.unicode_minus": False,
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#334155",
        "text.color": "#334155",
        "axes.titlesize": 13,
        "font.size": 10,
        "savefig.facecolor": "white",
    }
)


def save(fig, name):
    fig.align_ylabels()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def main():
    q = pd.read_csv(DATA / "qfq_example.csv", parse_dates=["trade_date"])
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
    for ax in axes:
        ax.axvline(pd.Timestamp("2019-07-18"), color="#94a3b8", ls="--", lw=1)
        ax.grid(axis="y", alpha=0.15)
    axes[0].plot(q.trade_date, q.close, color="#263746", lw=2, label="原始收盘（元）")
    axes[0].plot(
        q.trade_date,
        q.qfq_close,
        color="#087f8c",
        lw=2,
        label="末端归一化前复权收盘（元）",
    )
    axes[0].set_title("四川路桥：原始报价与前复权研究价格")
    axes[0].legend(loc="upper left")
    axes[0].set_ylabel("元 / 股")
    for key, label, color in [
        ("close", "原始价格路径", "#263746"),
        ("qfq_close", "前复权收益路径", "#087f8c"),
    ]:
        axes[1].plot(
            q.trade_date, 100 * q[key] / q[key].iloc[0], label=label, color=color, lw=2
        )
    axes[1].set_ylabel("首日 = 100")
    axes[1].legend()
    save(fig, "research_qfq.png")
    dates = pd.date_range("2020-01-01", "2024-12-31", freq="D")
    rates = [fee_rates(d) for d in dates]
    schedule = pd.DataFrame(
        {
            "trade_date": dates,
            "buy_bp": [x[0] * 1e4 for x in rates],
            "sell_bp": [x[1] * 1e4 for x in rates],
        }
    )
    schedule.loc[
        schedule.buy_bp.ne(schedule.buy_bp.shift())
        | schedule.index.isin([len(schedule) - 1])
    ].to_csv(DATA / "fee_schedule.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
    ax.step(
        dates,
        schedule.sell_bp,
        where="post",
        color="#bd5b4b",
        label="卖出：手续费＋印花税",
        lw=2.2,
    )
    ax.step(
        dates,
        schedule.buy_bp,
        where="post",
        color="#3b70ce",
        label="买入：手续费",
        lw=2.2,
    )
    ax.set_title("研究账户：按生效日期扣除历史费税")
    ax.set_ylabel("bp / 单边成交额")
    ax.set_ylim(0, 16)
    ax.legend()
    ax.grid(axis="y", alpha=0.15)
    save(fig, "research_fees.png")
    daily = pd.read_csv(DATA / "daily.csv", parse_dates=["trade_date"])
    nav = daily.pivot(index="trade_date", columns="strategy", values="nav") / 1e9
    nav.loc[pd.Timestamp("2019-12-31")] = 1.0
    nav = nav.sort_index()
    arms = [
        ("passive_fee_only", "指数权重组合（扣费）", "#263746", "-"),
        ("hgb_mean_fee_only", "HGB评分重新优化（扣费）", "#087f8c", "-"),
        ("frozen_targets_fee_only", "沿用旧目标权重（扣费）", "#cf8946", "--"),
    ]
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
        layout="constrained",
    )
    for name, label, color, style in arms:
        axes[0].plot(
            nav.index,
            nav[name],
            label=label,
            color=color,
            ls=style,
            lw=2.5 if name == "passive_fee_only" else 1.8,
        )
        if name != "passive_fee_only":
            axes[1].plot(
                nav.index,
                100 * (nav[name] / nav.passive_fee_only - 1),
                color=color,
                ls=style,
                lw=1.8,
                label=label,
            )
    axes[0].set_title("费用简化研究账户｜2020—2024开发期")
    axes[0].set_ylabel("初始净值 = 1")
    axes[0].legend(loc="upper left")
    axes[1].set_ylabel("净相对收益 / %")
    axes[1].axhline(0, color="#94a3b8", lw=1)
    for ax in axes:
        ax.grid(axis="y", alpha=0.15)
    save(fig, "research_nav.png")
    stage = ROOT / "results/research_v3"
    if (stage / "model_metrics.csv").exists():
        metrics = pd.read_csv(stage / "model_metrics.csv")
        ic = pd.read_csv(stage / "model_rank_ic.csv")
        order = [
            "frozen_hgb_baseline",
            "hgb_recent_linear",
            "ridge_meanloss_l2_001",
            "hgb_ridge_equal",
        ]
        labels = ["原HGB主策略", "近期加权HGB", "Ridge线性", "HGB与Ridge等权"]
        m = (
            metrics.loc[metrics.window.eq("development")]
            .set_index("candidate")
            .reindex(order)
        )
        x = ic.loc[ic.window.eq("development")].set_index("candidate").reindex(order)
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), layout="constrained")
        colors = ["#087f8c", "#7d9eb3", "#cf8946", "#9c98b5"]
        for ax, values, title in [
            (axes[0], x.mean_rank_ic, "整体排序：平均RankIC"),
            (axes[1], m.active_ir, "相同账户与风险预算：主动IR"),
        ]:
            bars = ax.bar(labels, values, color=colors, width=0.55)
            ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=10)
            ax.set_title(title, loc="left")
            ax.set_ylim(0, values.max() * 1.25)
            ax.grid(axis="y", alpha=0.15)
            ax.set_axisbelow(True)
        save(fig, "model_comparison.png")


def render_evaluation():
    folder = ROOT / "results/research_evaluation"
    if not (folder / "daily.csv").exists():
        return
    data = pd.read_csv(folder / "daily.csv", parse_dates=["trade_date"])
    paths = {}
    for name, rows in data.groupby("strategy"):
        rows = rows.sort_values("trade_date")
        start = float(rows.iloc[0].prior_stock_cny + rows.iloc[0].prior_cash_cny)
        path = rows.set_index("trade_date").nav / start
        path.loc[pd.Timestamp("2024-12-31")] = 1.0
        paths[name] = path.sort_index()
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11, 7),
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": [2, 1]},
    )
    for name, label, color, width in [
        ("passive_fee_only", "按中证1000权重持有（同费用基准）", "#263746", 2.7),
        ("hgb_mean_fee_only", "HGB评分调整权重（增强组合）", "#087f8c", 1.9),
    ]:
        path = paths[name]
        axes[0].plot(path.index, path, label=label, color=color, lw=width)
    relative = paths["hgb_mean_fee_only"] / paths["passive_fee_only"] - 1
    axes[1].plot(relative.index, relative * 100, color="#087f8c", lw=2)
    axes[1].axhline(0, color="#94a3b8", lw=1)
    axes[1].fill_between(relative.index, relative * 100, 0, color="#087f8c", alpha=0.10)
    axes[0].set_title("固定HGB历史验证｜2025-01-02—2026-11-25", loc="left")
    axes[0].set_ylabel("测试开始前一日 = 1")
    axes[0].legend(loc="upper left")
    axes[1].set_ylabel("净相对收益 / %")
    axes[1].set_xlabel("日期（2026年为截至11月25日）")
    for ax in axes:
        ax.grid(axis="y", alpha=0.15)
    save(fig, "research_evaluation.png")


if __name__ == "__main__":
    main()
    render_evaluation()
