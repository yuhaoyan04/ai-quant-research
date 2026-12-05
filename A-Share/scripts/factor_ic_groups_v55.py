"""Training-IC factor groups; future Y never decides group membership or bins."""

import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from research_end_to_end_v51 import P, CFG, context, task_id
from quant_research.close1d_baselines import spearman_columns
from quant_research.research_review import digest
from fit_rich_factor_study import write_json


def build(figure_dir, *, output_dir=None):
    output_dir = P if output_dir is None else output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    c = context()
    records = []
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), layout="constrained")
    for ax, label in zip(axes, CFG["labels"]):
        for cut in CFG["folds"]:
            task = (
                label,
                "rank_equal_direction",
                "rank",
                "median",
                "2010-01-01",
                f"{cut}-01-01",
                "2025-01-01",
                "core",
            )
            weights = (
                pd.read_csv(P / "fits" / task_id(task) / "factor_weights.csv")
                .set_index("factor")
                .loc[c["names"]]
            )
            ic = weights.train_ic.to_numpy()
            ordered = np.lexsort((np.array(c["names"]), np.abs(ic)))
            groups = np.array_split(ordered, 10)
            w = np.zeros((len(ic), 10))
            for j, cols in enumerate(groups):
                w[cols, j] = np.sign(ic[cols]) / len(cols)
            excess = []
            rankics = []
            for sl in c["slices"]:
                if c["dates"][sl.start] < np.datetime64(f"{cut}-01-01"):
                    continue
                scores = np.asarray(c["x"]["rank"][sl], float) @ w
                # Ranking uses the entire known stock pool before missing Y.
                percentile = (rankdata(scores, axis=0) - 0.5) / len(scores)
                y = c["y"][label][sl, 0]
                valid = np.isfinite(y)
                if valid.sum() < 30:
                    continue
                market = np.mean(y[valid])
                daily = []
                for j in range(10):
                    selected = valid & (percentile[:, j] >= 0.9)
                    daily.append(
                        float(y[selected].mean() - market) if selected.any() else np.nan
                    )
                excess.append(daily)
                rankics.append(spearman_columns(scores[valid], y[valid], 30))
            for j, cols in enumerate(groups):
                records.append(
                    dict(
                        label=label,
                        cut=cut,
                        group=j + 1,
                        factors=len(cols),
                        train_abs_ic=float(np.mean(abs(ic[cols]))),
                        test_rank_ic=float(np.nanmean(rankics, axis=0)[j]),
                        top_decile_excess_5d=float(np.nanmean(excess, axis=0)[j]),
                    )
                )
        frame = pd.DataFrame(records)
        frame = frame.loc[frame.label.eq(label)]
        table = frame.groupby("group").top_decile_excess_5d.agg(
            ["median", "min", "max"]
        )
        y = table["median"].to_numpy() * 100
        ax.errorbar(
            table.index,
            y,
            yerr=np.vstack(
                [y - table["min"].to_numpy() * 100, table["max"].to_numpy() * 100 - y]
            ),
            fmt="o-",
            capsize=3,
        )
        ax.axhline(0, color="gray", ls="--", lw=0.8)
        ax.set(
            title=label,
            xlabel="按训练期单因子绝对IC分组：弱 → 强",
            ylabel="组评分最高10%股票的五日相对收益 %",
        )
        ax.grid(alpha=0.2)
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_dir / "factor_ic_groups.png", dpi=170)
    plt.close(fig)
    out = pd.DataFrame(records)
    out.to_csv(output_dir / "factor_ic_groups.csv", index=False)
    conclusions = []
    for label, g in out.groupby("label"):
        med = g.groupby("group").top_decile_excess_5d.median()
        rho = float(np.corrcoef(rankdata(med.index), rankdata(med.to_numpy()))[0, 1])
        conclusions.append(
            dict(
                label=label,
                group_monotonic_rank_correlation=rho,
                strong_minus_weak=float(med.iloc[-1] - med.iloc[0]),
            )
        )
    write_json(
        output_dir / "factor_ic_group_diagnostics.json",
        dict(
            training_only_groups=True,
            full_pool_rank_before_y_mask=True,
            overlapping_uncosted_five_day_outcomes=True,
            holdout_accessed=False,
            summary=conclusions,
            source_sha256=digest(__file__),
            table_sha256=digest(output_dir / "factor_ic_groups.csv"),
        ),
    )
    return conclusions
