"""Figures for realized costed long-only factor group portfolios."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quant_research.research_figures_v98 import _style


_LABELS = ("close5d", "open5d")
_GROUPS = tuple(range(11))
_INITIAL_CNY = 100_000_000.0


def _validated(metrics, curves):
    metric_cols = {"label", "group", "fees", "slippage"}
    curve_cols = {"label", "group", "date", "nav"}
    if not isinstance(metrics, pd.DataFrame) or not metric_cols.issubset(metrics.columns):
        raise ValueError("metrics must contain label, group, fees, and slippage")
    if not isinstance(curves, pd.DataFrame) or not curve_cols.issubset(curves.columns):
        raise ValueError("curves must contain label, group, date, and nav")
    m = metrics.loc[:, ["label", "group", "fees", "slippage"]].copy()
    c = curves.loc[:, ["label", "group", "date", "nav"]].copy()
    if set(m.label) != set(_LABELS) or set(c.label) != set(_LABELS):
        raise ValueError("Both close5d and open5d labels are required")
    for frame, name in ((m, "metrics"), (c, "curves")):
        try:
            numeric_group = pd.to_numeric(frame.group, errors="raise").to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} groups must be integers 0 through 10") from exc
        if (not np.isfinite(numeric_group).all() or not np.equal(numeric_group, np.floor(numeric_group)).all()
                or not np.isin(numeric_group, _GROUPS).all()):
            raise ValueError(f"{name} groups must be integers 0 through 10")
        frame["group"] = numeric_group.astype(int)
    if m.duplicated(["label", "group"]).any():
        raise ValueError("One metric row per label and group is required")
    expected_rows = {(label, group) for label in _LABELS for group in _GROUPS}
    if set(zip(m.label, m.group)) != expected_rows:
        raise ValueError("Metrics must contain groups 0 through 10 for both labels")
    try:
        costs = m[["fees", "slippage"]].to_numpy(dtype=float)
        nav = c.nav.to_numpy(dtype=float)
        c["date"] = pd.to_datetime(c.date, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Costs, NAV, and dates must be numeric/parseable") from exc
    if not np.isfinite(costs).all() or (costs < 0).any():
        raise ValueError("Fees and slippage must be finite and nonnegative")
    if not np.isfinite(nav).all() or (nav <= 0).any():
        raise ValueError("NAV values must be positive and finite")
    if c["date"].isna().any() or c.duplicated(["label", "group", "date"]).any():
        raise ValueError("Dates must be valid with no duplicate group-date rows")
    grids = {}
    for label in _LABELS:
        label_curves = c[c.label == label]
        grids[label] = {}
        for group in _GROUPS:
            dates = pd.DatetimeIndex(label_curves.loc[label_curves.group == group, "date"].sort_values())
            if not len(dates):
                raise ValueError("Every label and group must have a NAV curve")
            grids[label][group] = dates
        reference = grids[label][0]
        if any(not dates.equals(reference) for dates in grids[label].values()):
            raise ValueError("All groups for each label must share an identical date grid")
    if not grids[_LABELS[0]][0].equals(grids[_LABELS[1]][0]):
        raise ValueError("Both labels must share an identical date grid")
    return m, c


def plot_costed_groups(metrics, curves, output_stem):
    """Write PNG and SVG comparing realized NAVs and execution costs.

    Slippage is displayed as an execution cost; NAV is plotted exactly as supplied
    and is never adjusted a second time.
    """
    m, c = _validated(metrics, curves)
    _style()
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7})
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.5), constrained_layout=True)
    colors = plt.get_cmap("viridis")(np.linspace(.08, .92, 10))
    for col, label in enumerate(_LABELS):
        nav_ax, cost_ax = axes[0, col], axes[1, col]
        subset = c[c.label == label]
        for group in range(1, 11):
            rows = subset[subset.group == group].sort_values("date")
            nav_ax.plot(rows.date, rows.nav, color=colors[group - 1], lw=1.25,
                        label=f"G{group}")
        ref = subset[subset.group == 0].sort_values("date")
        nav_ax.plot(ref.date, ref.nav, color="#202020", lw=1.8, ls="--", label="主策略")
        nav_ax.set_title(f"{label}：实际成本后多头组合净值")
        nav_ax.set_ylabel("净值（初始 = 1）")
        nav_ax.set_xlabel("日期")
        nav_ax.grid(axis="y", color="#E5E9EF", lw=.65)
        nav_ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=6))
        nav_ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(nav_ax.xaxis.get_major_locator()))
        nav_ax.legend(ncol=6, loc="upper left", frameon=False, columnspacing=.8,
                      handlelength=1.5, borderaxespad=.2)

        label_metrics = m[m.label == label].set_index("group").loc[list(_GROUPS)]
        x = np.arange(11)
        fees_pct = label_metrics.fees.to_numpy(dtype=float) / _INITIAL_CNY * 100
        slip_pct = label_metrics.slippage.to_numpy(dtype=float) / _INITIAL_CNY * 100
        cost_ax.bar(x, fees_pct, color="#2878B5", width=.68, label="费用")
        cost_ax.bar(x, slip_pct, bottom=fees_pct, color="#E07A24", width=.68, label="滑点")
        cost_ax.set_xticks(x, ["主策略"] + [f"G{i}" for i in range(1, 11)])
        cost_ax.set_title(f"{label}：费用与滑点（按初始资金计）")
        cost_ax.set_ylabel("累计执行成本（初始资金 %）")
        cost_ax.grid(axis="y", color="#E5E9EF", lw=.65)
        cost_ax.set_axisbelow(True)
        cost_ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.suptitle("因子分组多头组合：成本后净值与执行成本", fontsize=14, color="#243447")
    stem = Path(output_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem = stem.with_suffix("") if stem.suffix.lower() in {".png", ".svg"} else stem
    png, svg = stem.with_suffix(".png"), stem.with_suffix(".svg")
    fig.savefig(png, dpi=260, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    return png, svg
