"""Compare the frozen-score experiments and report paired IR uncertainty."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from build_factor_risk import PROJECT, TRADING_YEAR
from summarize_enhancement_studies import block_indices

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CORE = "csi1000-frozen-scores-v2"
TURNOVER = "csi1000-frozen-scores-turnover-v3"
STAGGER = "csi1000-frozen-scores-stagger-v1"
STUDIES = (CORE, TURNOVER, STAGGER, "csi1000-frozen-scores-directional-v1",
           "csi500-frozen-scores-v1", "csi300-frozen-scores-v1",
           "csi500-frozen-turnover-v1", "csi300-frozen-turnover-v1")
PLOTS = ("F1", "f1_score_blend", "xgb_top_bottom", "tail_biweekly_a", "tail_biweekly_b")
COLORS = ("#6c7480", "#478e88", "#38689a", "#c05a3b", "#8d70a3")


def evaluate_pair(x, y, ids):
    excess = x - y
    bootstrap = excess[ids]
    std = excess.std(ddof=1)
    boot_std = bootstrap.std(axis=1, ddof=1)
    boot_ir = np.divide(bootstrap.mean(axis=1) * np.sqrt(TRADING_YEAR), boot_std,
                        out=np.full(len(ids), np.nan), where=boot_std > 0)
    bounds = np.nanquantile(boot_ir, [.025, .975]) if np.isfinite(boot_ir).any() else [np.nan] * 2
    active_nav = np.exp(np.cumsum(np.log1p(x) - np.log1p(y)))
    active_nav = np.r_[1., active_nav]
    return {
        "arithmetic_excess_annual": TRADING_YEAR * excess.mean(),
        "geometric_excess_annual": np.expm1(np.log(active_nav[-1]) * TRADING_YEAR / len(x)),
        "te_annual": np.sqrt(TRADING_YEAR) * std,
        "ir": np.sqrt(TRADING_YEAR) * excess.mean() / std if std else np.nan,
        "ir_ci_lower": bounds[0], "ir_ci_upper": bounds[1],
        "absolute_sharpe_rf0": np.sqrt(TRADING_YEAR) * x.mean() / x.std(ddof=1),
        "active_drawdown": (1 - active_nav / np.maximum.accumulate(active_nav)).max(),
    }


def comparison(daily, start, end):
    dates = daily.loc[daily["trade_date"].between(start, end)]
    wide = dates.pivot(index="trade_date", columns="strategy", values="net_return")
    if wide.isna().any().any():
        raise ValueError("Need a common calendar for paired statistics")
    wide["official"] = dates.groupby("trade_date")["official_return"].first()
    blocks = block_indices(len(wide))
    controls = ("B0", "B0_week", "B0_phase_a", "B0_phase_b", "official")
    for strategy in wide.columns.difference(controls):
        for ref in ("B0", "official", "F1", "B0_week", "B0_phase_a", "B0_phase_b"):
            if ref == strategy or ref not in wide:
                continue
            yield {"start": wide.index[0], "end": wide.index[-1], "days": len(wide),
                   "strategy": strategy, "reference": ref,
                   **evaluate_pair(wide[strategy].to_numpy(), wide[ref].to_numpy(), blocks)}


def draw(daily, output):
    wide = daily.query("trade_date >= '2022-01-01'").pivot(index="trade_date", columns="strategy", values="net_return")
    wide.index = pd.to_datetime(wide.index)
    fig, (wealth, rolling) = plt.subplots(2, 1, figsize=(11, 7), layout="constrained", sharex=True)
    for name, color in zip(PLOTS, COLORS, strict=True):
        delta = wide[name] - wide["B0"]
        relative = np.expm1((np.log1p(wide[name]) - np.log1p(wide["B0"])).cumsum()) * 100
        ratio = np.sqrt(252) * delta.rolling(252).mean() / delta.rolling(252).std()
        wealth.plot(wide.index, relative, label=name.replace("_", " "), color=color)
        rolling.plot(wide.index, ratio, color=color)
    wealth.axhline(0, color="#b6bec5", lw=.9)
    rolling.axhline(2, color="#7e868e", ls="--", lw=.9)
    wealth.set_ylabel("Net excess wealth (%)")
    rolling.set_ylabel("252-session rolling IR")
    wealth.legend(frameon=False, ncol=2)
    for ax in (wealth, rolling):
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("CSI 1000 relative to B0 · 10 bp per side · historical replay")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--analysis-root", type=Path, default=PROJECT / "analysis")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, all_metrics = [], []
    for study in STUDIES:
        for fee in (10, 20):
            path = args.analysis_root / study / f"cost-{fee}"
            daily = pd.read_csv(path / "daily.csv")
            if daily["trade_date"].max() > "2024-12-31":
                raise ValueError("The frozen model experiment ends in 2024")
            daily["official_return"] = daily["official_return"].astype(float)
            broad = study.startswith(("csi500-", "csi300-"))
            windows = [("2024-01-01", "2024-12-31")] if broad else [
                ("2022-01-01", "2024-12-31"), ("2022-01-01", "2023-12-31"), ("2024-01-01", "2024-12-31")]
            for start, end in windows:
                rows.extend({"study": study, "cost_bp": fee, **r} for r in comparison(daily, start, end))
            all_metrics.append(pd.read_csv(path / "metrics.csv").assign(study=study, cost_bp=fee))
            if fee == 10 and study == TURNOVER:
                draw(daily, args.output / "active_ir_and_nav.png")
    execution = pd.read_csv(args.analysis_root / "csi1000-frozen-scores-execution-v1" / "metrics.csv")
    all_metrics.append(execution.assign(study="fixed_weights_execution"))
    pd.DataFrame(rows).to_csv(args.output / "paired_ir.csv", index=False)
    pd.concat(all_metrics, ignore_index=True).to_csv(args.output / "all_metrics.csv", index=False)


if __name__ == "__main__":
    main()
