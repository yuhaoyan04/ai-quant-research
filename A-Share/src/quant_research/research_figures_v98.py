"""Publication-friendly research plots for the A-share research workflow.

Each public function accepts a caller-owned frame and writes a PNG (220 dpi)
and SVG beside the supplied path. This module never loads project data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib import font_manager


_COLORS = {
    "blue": "#2878B5",
    "orange": "#E07A24",
    "teal": "#2A9D8F",
    "purple": "#8064A2",
    "red": "#C44E52",
    "gray": "#667085",
    "light": "#F2F5F8",
    "ink": "#243447",
}
_SERIES_COLORS = [_COLORS[k] for k in ("blue", "orange", "teal", "purple")]


def _style() -> None:
    # Matplotlib's bundled font cache may not include user-installed CJK fonts.
    cjk_candidates = [
        Path.home() / ".local/share/fonts/index-review/NotoSansCJKsc-Regular.otf",
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
    ]
    cjk_font = next((p for p in cjk_candidates if p.is_file()), None)
    if cjk_font is not None:
        font_manager.fontManager.addfont(str(cjk_font))
        cjk_family = font_manager.FontProperties(fname=str(cjk_font)).get_name()
    else:
        cjk_family = "Noto Sans CJK SC"
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [cjk_family, "DejaVu Sans"],
            "font.size": 10,
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#B8C2CC",
            "axes.labelcolor": _COLORS["ink"],
            "text.color": _COLORS["ink"],
            "xtick.color": _COLORS["ink"],
            "ytick.color": _COLORS["ink"],
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
        }
    )


def _save(fig: plt.Figure, path: str | Path) -> tuple[Path, Path]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    stem = target.with_suffix("") if target.suffix.lower() in {".png", ".svg"} else target
    png, svg = stem.with_suffix(".png"), stem.with_suffix(".svg")
    fig.savefig(png, dpi=220, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    return png, svg


def _require(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = [col for col in columns if col not in frame.columns]
    if missing:
        raise ValueError(f"{name} 缺少列: {', '.join(missing)}")
    if frame.empty:
        raise ValueError(f"{name} 不能为空")


def workflow(
    path: str | Path,
    *,
    predictor: str = "CatBoost",
    allocator: str = "风险与换手优化",
    note: str = "t收盘信号，t+1执行",
) -> tuple[Path, Path]:
    """Render an ordered, three-row workflow map from data to NAV review."""
    _style()
    labels = [
        "数据", "公司行动 /\n因果价格", "279 因子库\n按方案取列",
        "X 预处理", f"冻结模型 / 预测\n{predictor}", f"组合权重\n{allocator}",
        "五袖", "分钟成交 /\n权益账本", "净值审核",
    ]
    # Snake layout keeps each arrow local while preserving an explicit order.
    positions = [(0, 2), (1, 2), (2, 2), (2, 1), (1, 1), (0, 1), (0, 0), (1, 0), (2, 0)]
    fig, ax = plt.subplots(figsize=(13.2, 5.7))
    ax.set_xlim(-0.58, 2.58)
    ax.set_ylim(-0.42, 2.45)
    ax.axis("off")
    box_w, box_h = 0.78, 0.48
    fills = ["#EAF2F8", "#EDF4F7", "#E7F4F1", "#F0EEF7", "#EAF2F8", "#F9F0E8", "#EDF4F7", "#E7F4F1", "#F0EEF7"]
    for i, ((x, y), label, fill) in enumerate(zip(positions, labels, fills), start=1):
        box = FancyBboxPatch(
            (x - box_w / 2, y - box_h / 2), box_w, box_h,
            boxstyle="round,pad=0.035,rounding_size=0.07",
            linewidth=1.25, edgecolor=_COLORS["blue"], facecolor=fill, zorder=2,
        )
        ax.add_patch(box)
        ax.text(x, y, label, ha="center", va="center", fontsize=10.5, zorder=3)
        ax.text(x - box_w / 2 + 0.055, y + box_h / 2 - 0.045, str(i), ha="left", va="top", fontsize=9,
                color=_COLORS["gray"], zorder=4)
    for i in range(len(positions) - 1):
        x1, y1 = positions[i]
        x2, y2 = positions[i + 1]
        # Detour connector endpoints around rounded boxes; stage numbers confirm order.
        dx, dy = x2 - x1, y2 - y1
        start = (x1 + np.sign(dx) * (box_w / 2 if dx else 0), y1 + np.sign(dy) * (box_h / 2 if dy else 0))
        end = (x2 - np.sign(dx) * (box_w / 2 if dx else 0), y2 - np.sign(dy) * (box_h / 2 if dy else 0))
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                                     linewidth=1.5, color=_COLORS["gray"], zorder=4,
                                     connectionstyle="arc3,rad=0.0"))
    ax.text(1, -0.35, f"{note}；分钟端点构造Y，仅成熟标签参与训练", ha="center", va="center",
            fontsize=10, color=_COLORS["gray"])
    ax.set_title("研究与执行流程", loc="left", pad=12)
    fig.subplots_adjust(left=0.05, right=0.98, top=0.85, bottom=0.12)
    return _save(fig, path)


def ablation(frame: pd.DataFrame, path: str | Path) -> tuple[Path, Path]:
    """Compare close/open 5-day Sharpe, retaining and flagging every row."""
    _require(frame, ("policy", "close5d_sharpe", "open5d_sharpe", "admissible"), "ablation")
    if len(frame) > 12:
        raise ValueError("ablation 最多支持 12 行")
    _style()
    data = frame.copy().reset_index(drop=True)
    flags = data["admissible"].tolist()
    if not all(isinstance(flag, (bool, np.bool_)) for flag in flags):
        raise ValueError("ablation.admissible 必须全部为布尔值")
    y = np.arange(len(data))
    ok = np.asarray(flags, dtype=bool)
    fig, ax = plt.subplots(figsize=(10.8, max(3.8, 0.48 * len(data) + 1.5)))
    h = 0.34
    for i, valid in enumerate(ok):
        color_a = _COLORS["blue"] if valid else "#BFC7CF"
        color_b = _COLORS["orange"] if valid else "#D8DDE2"
        ax.barh(y[i] - h / 2, data.loc[i, "close5d_sharpe"], height=h, color=color_a, zorder=3)
        ax.barh(y[i] + h / 2, data.loc[i, "open5d_sharpe"], height=h, color=color_b, zorder=3)
        if not valid:
            ax.text(0.99, y[i], "条件未满足", transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=9, color=_COLORS["gray"])
    ax.axvline(1.5, color=_COLORS["red"], linestyle="--", linewidth=1.4, label="Sharpe = 1.5")
    ax.set_yticks(y, [str(v) for v in data["policy"]])
    ax.invert_yaxis()
    ax.set_xlabel("净 Sharpe（按日收益年化）")
    ax.set_title("两种执行时钟的策略对照", loc="left")
    ax.grid(axis="x", color="#E7EBEF", linewidth=0.8, zorder=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=_COLORS["blue"], label="close5d"), Patch(color=_COLORS["orange"], label="open5d"),
                       plt.Line2D([0], [0], color=_COLORS["red"], linestyle="--", label="Sharpe = 1.5")],
              frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    return _save(fig, path)


def nav_drawdown(frame: pd.DataFrame, path: str | Path) -> tuple[Path, Path]:
    """Plot normalized NAV and drawdown, including initial NAV=1 in peaks."""
    _require(frame, ("date", "series", "nav"), "nav_drawdown")
    data = frame.copy()
    parsed_dates = pd.to_datetime(data["date"], errors="coerce")
    nav_values = pd.to_numeric(data["nav"], errors="coerce")
    if parsed_dates.isna().any() or nav_values.isna().any():
        raise ValueError("nav_drawdown 的 date/nav 不得缺失或无法解析")
    if not np.isfinite(nav_values.to_numpy(dtype=float)).all() or (nav_values <= 0).any():
        raise ValueError("nav_drawdown 的 nav 必须为有限正数")
    if data["series"].isna().any():
        raise ValueError("nav_drawdown 的 series 不得缺失")
    data["date"] = parsed_dates
    data["nav"] = nav_values
    if data.duplicated(["series", "date"]).any():
        raise ValueError("nav_drawdown 每个 series 的 date 必须唯一")
    names = list(pd.unique(data["series"]))
    if not names or len(names) > 4:
        raise ValueError("nav_drawdown 需要 1 至 4 条有效曲线")
    _style()
    fig, (ax_nav, ax_dd) = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=True,
                                        gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.08},
                                        constrained_layout=True)
    for i, name in enumerate(names):
        subset = data.loc[data["series"] == name].sort_values("date")
        vals = subset["nav"].to_numpy(dtype=float)
        peaks = np.maximum.accumulate(np.r_[1.0, vals])[1:]
        dd = vals / peaks - 1.0
        color = _SERIES_COLORS[i]
        ax_nav.plot(subset["date"], vals, label=str(name), color=color, linewidth=1.8)
        ax_dd.plot(subset["date"], dd * 100, color=color, linewidth=1.35)
        ax_dd.fill_between(subset["date"], dd * 100, 0, color=color, alpha=0.10)
    ax_nav.axhline(1, color="#AAB4BE", linestyle="--", linewidth=1)
    ax_nav.set_ylabel("净值（初始 = 1）")
    ax_nav.set_title("净值与回撤", loc="left")
    ax_nav.legend(frameon=False, ncol=min(4, len(names)), loc="best")
    ax_dd.axhline(0, color="#AAB4BE", linewidth=0.8)
    ax_dd.set_ylabel("回撤（%）")
    ax_dd.set_xlabel("日期")
    ax_dd.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))
    ax_dd.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax_dd.xaxis.get_major_locator()))
    for ax in (ax_nav, ax_dd):
        ax.grid(axis="y", color="#E7EBEF", linewidth=0.8)
    return _save(fig, path)


def annual(frame: pd.DataFrame, path: str | Path) -> tuple[Path, Path]:
    """Render annual total returns as a labeled year-by-series heatmap."""
    _require(frame, ("year", "series", "total_return"), "annual")
    data = frame.copy()
    data["year"] = pd.to_numeric(data["year"], errors="coerce")
    data["total_return"] = pd.to_numeric(data["total_return"], errors="coerce")
    if data[["year", "series", "total_return"]].isna().any().any():
        raise ValueError("annual 的 year/series/total_return 不得缺失或无法解析")
    if not np.isfinite(data["year"].to_numpy(dtype=float)).all() or not np.isfinite(data["total_return"].to_numpy(dtype=float)).all():
        raise ValueError("annual 的 year/total_return 必须为有限数值")
    if data.duplicated(["year", "series"]).any():
        raise ValueError("annual 每个 year/series 组合只能有一条记录")
    if data.empty:
        raise ValueError("annual 没有可绘制数值")
    pivot = data.pivot_table(index="year", columns="series", values="total_return", aggfunc="first").sort_index()
    _style()
    nrows, ncols = pivot.shape
    fig, ax = plt.subplots(figsize=(max(7.2, 1.35 * ncols + 2.7), max(3.5, 0.58 * nrows + 1.8)))
    vals = pivot.to_numpy(dtype=float)
    finite = vals[np.isfinite(vals)]
    scale = max(float(np.max(np.abs(finite))) if finite.size else 1.0, 0.01)
    image = ax.imshow(vals, aspect="auto", cmap="RdYlBu", vmin=-scale, vmax=scale)
    ax.set_xticks(np.arange(ncols), [str(x) for x in pivot.columns])
    ylabels = [f"{int(year)}（截至11月25日）" if int(year) == 2026 else str(int(year)) for year in pivot.index]
    ax.set_yticks(np.arange(nrows), ylabels)
    ax.set_title("年度总收益", loc="left", pad=12)
    ax.set_xlabel("策略")
    ax.set_ylabel("年份")
    for i in range(nrows):
        for j in range(ncols):
            value = vals[i, j]
            if np.isfinite(value):
                text = f"{value:.1%}" if abs(value) < 10 else f"{value:.2f}"
                ax.text(j, i, text, ha="center", va="center", fontsize=10,
                        color="white" if abs(value) > 0.58 * scale else _COLORS["ink"])
    cb = fig.colorbar(image, ax=ax, pad=0.025)
    cb.set_label("总收益（比例）")
    fig.tight_layout()
    return _save(fig, path)


def cost_risk(frame: pd.DataFrame, path: str | Path) -> tuple[Path, Path]:
    """Show net Sharpe versus turnover and encode average stock exposure."""
    _require(frame, ("policy", "sharpe", "annual_turnover", "mean_gross"), "cost_risk")
    _style()
    data = frame.copy()
    for col in ("sharpe", "annual_turnover", "mean_gross"):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["sharpe", "annual_turnover", "mean_gross"])
    if data.empty:
        raise ValueError("cost_risk 没有可绘制数值")
    # Accept either fractional exposure (0..1) or percentage-point input.
    exposure_pct = data["mean_gross"].to_numpy(dtype=float)
    if np.nanmax(np.abs(exposure_pct)) <= 1.5:
        exposure_pct = exposure_pct * 100
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    points = ax.scatter(data["annual_turnover"], data["sharpe"], c=exposure_pct,
                        cmap="viridis", s=95, edgecolors="white", linewidths=0.8, zorder=3)
    for number, (_, row) in enumerate(data.iterrows()):
        gross = float(row["mean_gross"])
        if abs(gross) <= 1.5:
            gross *= 100
        # Separate the last, frequently adjacent cost-optimized comparator.
        offset = (8, -35) if number == len(data)-1 else (8, 8)
        ax.annotate(f"{row['policy']}\n暴露 {gross:.0f}%",
                    (row["annual_turnover"], row["sharpe"]), xytext=offset,
                    textcoords="offset points", fontsize=9, color=_COLORS["ink"])
    ax.set_xlim(left=0, right=max(1., float(data.annual_turnover.max())*1.32))
    ax.margins(y=.22)
    cb = fig.colorbar(points, ax=ax, pad=0.025)
    cb.set_label("平均股票暴露（%）")
    ax.set_xlabel("年化换手（倍 / 年）")
    ax.set_ylabel("净 Sharpe（无量纲）")
    ax.set_title("净风险调整收益与换手", loc="left")
    ax.grid(color="#E7EBEF", linewidth=0.8, zorder=0)
    fig.tight_layout()
    return _save(fig, path)


def timing(path: str | Path) -> tuple[Path, Path]:
    """Render the label horizon, execution clocks, and daily equity accounting."""
    _style()
    fig, ax = plt.subplots(figsize=(13.2, 7.2))
    ax.set_xlim(-0.4, 6.45)
    ax.set_ylim(-2.15, 1.8)
    ax.axis("off")
    ax.set_title("信号、成交与标签成熟时序", loc="left", pad=12)

    xs = [0, 2, 4, 6]
    ys = [0.9, 0.9, 0.9, 0.9]
    ax.plot([xs[0], xs[-1]], [0.9, 0.9], color="#AAB4BE", linewidth=2, zorder=0)
    descriptions = [
        ("t 收盘", "取得 X 并预测"),
        ("t+1", "入场：官方开盘\n或 14:50–14:55"),
        ("t+6", "按相同执行时钟退出"),
        ("t+7", "保守标签成熟"),
    ]
    for i, (x, (head, body)) in enumerate(zip(xs, descriptions)):
        color = _SERIES_COLORS[i]
        ax.scatter([x], [0.9], s=130, color=color, edgecolor="white", linewidth=1.2, zorder=3)
        ax.text(x, 1.38, head, ha="center", va="center", fontsize=12, color=color)
        ax.text(x, 0.42, body, ha="center", va="top", fontsize=10.5, linespacing=1.45)
    ax.plot([2, 4], [0.7, 0.7], color=_COLORS["gray"], linewidth=1.1)
    ax.vlines([2, 4], 0.64, 0.76, color=_COLORS["gray"], linewidth=1.1)
    ax.text(3, 0.78, "收益覆盖 5 个交易区间", ha="center", va="bottom", fontsize=10,
            color=_COLORS["ink"])

    note_box = FancyBboxPatch((-0.18, -1.88), 6.35, 1.02,
                              boxstyle="round,pad=0.08,rounding_size=0.08",
                              linewidth=1, edgecolor="#D4DCE4", facecolor=_COLORS["light"])
    ax.add_patch(note_box)
    ax.text(0.05, -1.1, "每日净值：按原价记录现金、持股与应收权益。", ha="left", va="center", fontsize=10.5)
    ax.text(0.05, -1.47,
            "开盘执行：旧持仓承担昨日收盘→今日开盘；新成交后持仓承担今日开盘→收盘。",
            ha="left", va="center", fontsize=10)
    ax.text(0.05, -1.76,
            "t+7 仅表示训练样本可纳入的保守成熟时点，不表示模型要等到 t+7 才能产生交易预测。",
            ha="left", va="center", fontsize=10, color=_COLORS["gray"])
    fig.subplots_adjust(left=0.055, right=0.98, top=0.83, bottom=0.06)
    return _save(fig, path)
