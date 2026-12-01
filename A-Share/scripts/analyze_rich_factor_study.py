"""Independent matched-pool execution audit, paired uncertainty and report figures."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file as sha
from quant_research.close1d_baselines import daily_slices, spearman_columns
import analyze_execution_operations as operations
import run_close5d_liquidity as footprint
from analyze_framework_transfer import draw_sharpes
from evaluate_close5d_framework import run as compare_benchmarks
from fit_rich_factor_study import CFG, P, OLD, write_json, predictions


def run():
    if (P / "release.json").exists():
        m = json.loads((P / "release.json").read_text())
        for rel, h in m["artifacts"].items():
            assert sha(ROOT / rel) == h
        print("Released v30 artifacts verified, no overwrite.")
        return
    from audit_rich_factor_training import run as audit_training

    audit_training()
    inputs = json.loads((P / "inputs/manifest.json").read_text())
    for rel, h in inputs["files"].items():
        assert sha(P / "inputs" / rel) == h
    assert all(
        p["original_61_rankx_exact"] and p["original_93_rankx_exact"]
        for p in inputs["partitions"]
    )
    old_release = json.loads((OLD / "release.json").read_text())
    for rel in [
        OLD / "comparison.csv",
        OLD / "daily_returns.parquet",
        OLD / "protocol.json",
    ]:
        assert sha(rel) == old_release["artifacts"][str(rel.relative_to(ROOT))]
    design = pd.read_csv(P / "backtest/design.csv")
    frames = []
    pieces = []
    checks = []
    control_count = 0
    roots = sorted((P / "backtest").glob("batch_*"))
    footprint.DAILY = ROOT / CFG["daily"]
    footprint.LIQUIDITY = footprint.daily_liquidity()
    operations.SPREAD_STUDY = False
    score_m = json.loads((P / "scores/manifest.json").read_text())
    score_p = P / "scores" / score_m["scores"]["path"]
    assert sha(score_p) == score_m["scores"]["sha256"]
    for root in roots:
        m = json.loads((root / "runs/manifest.json").read_text())
        assert not m["holdout_accessed"] and m["last_mark"] == "2024-12-31"
        for rel, h in m["files"].items():
            assert sha(root / "runs" / rel) == h
        sm = json.loads((root / "scores/manifest.json").read_text())
        staged = pq.ParquetFile(root / "scores" / sm["scores"]["path"]).read()
        assert staged.equals(pq.ParquetFile(score_p).read(columns=staged.column_names))
        mm = json.loads((root / "market/manifest.json").read_text())
        assert mm["target_rows"] == int(
            (staged["trade_date"].to_numpy() <= np.datetime64("2024-12-30")).sum()
        ) * len(sm["strategies"])
        names = set(m["results"])
        selected = design.loc[design.strategy.isin(names)]
        assert len(names) == len(selected)
        operations.P = root
        operations.POLICIES = m["portfolios"]
        with ProcessPoolExecutor(
            max_workers=6, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            checks.extend(pool.map(operations.audit_case, selected.to_dict("records")))
            pieces.extend(
                pool.map(footprint.footprint, [(root, "runs", n) for n in names])
            )
        frames.append(pd.read_csv(root / "runs/summary.csv"))
        for n in ("base_ridge", "base_rf", "base_xgboost"):
            new = root / "runs" / f"rankx_rich_{n}__reference"
            if new.exists():
                old = next(
                    (OLD / "backtest_full_v2").glob(
                        f"batch_*/runs/rankx_v28_{n}__reference"
                    )
                )
                for ledger in ("nav", "positions", "orders", "fills", "sleeves"):
                    a = pd.read_parquet(old / f"{ledger}.parquet")
                    b = pd.read_parquet(new / f"{ledger}.parquet")
                    # Strategy names are metadata; numerical and event fields must be exact.
                    if "strategy" in a.columns:
                        a = a.drop(columns="strategy")
                        b = b.drop(columns="strategy")
                    pd.testing.assert_frame_equal(a, b, check_exact=True)
                control_count += 1
        print("Audited replay", root.name, flush=True)
    assert control_count == 3
    result = pd.concat(frames).merge(design, on="strategy", validate="one_to_one")
    fp = pd.DataFrame([a for a, b in pieces]).drop(columns="phase")
    result = result.merge(fp, on="strategy", validate="one_to_one")
    newreturns = pd.DataFrame({a["strategy"]: b for a, b in pieces}).sort_index()
    old = pd.read_csv(OLD / "comparison.csv")
    keep = old.variant.eq("reference") & (
        old.model.str.startswith(("base_", "pool_"))
        | old.model.str.startswith("ensemble_")
    )
    old = old.loc[keep].copy()
    assert len(old) == 22
    old["model"] = old.model.map(
        lambda n: "pool_" + n if n.startswith("ensemble_") else n
    )
    # Replayed old models establish equality; archived rows supply the final reference table.
    result = result.loc[~result.model.str.startswith("base_")]
    result = pd.concat([old, result], ignore_index=True)
    assert len(result) == 54
    oldreturns = pd.read_parquet(OLD / "daily_returns.parquet")[old.strategy]
    returns = pd.concat(
        [
            oldreturns,
            newreturns.drop(columns=[c for c in newreturns if "rich_base_" in c]),
        ],
        axis=1,
    )
    assert (
        len(returns) == 1212
        and not returns.isna().any().any()
        and len(returns.columns) == 54
    )
    result.to_csv(P / "comparison.csv", index=False)
    returns.to_parquet(P / "daily_returns.parquet")
    pd.DataFrame(checks).to_csv(P / "case_audits.csv", index=False)
    # Explanatory add-back on the same realized holdings, not a no-cost replay.
    locations = {
        case.name: case
        for parent in [
            *(OLD / "backtest_full_v2").glob("batch_*/runs"),
            *((P / "backtest").glob("batch_*/runs")),
        ]
        for case in parent.iterdir()
        if case.is_dir()
    }
    cost_rows = []
    for row in result.itertuples():
        nav = pd.read_parquet(locations[row.strategy] / "nav.parquet")
        denominator = nav.nav.shift(1).fillna(row.initial_cash_cny)
        fee = nav.fees / denominator
        slip = nav.modeled_slippage / denominator
        assert fee.ge(0).all() and slip.ge(-1e-10).all()
        addback = nav["return"] + fee + slip
        cost_rows.append(
            dict(
                model=row.model,
                variant=row.variant,
                strategy=row.strategy,
                net_sharpe=row.sharpe,
                annual_fee_return_drag=252 * fee.mean(),
                annual_modeled_slippage_return_drag=252 * slip.mean(),
                frozen_holdings_cost_addback_sharpe=np.sqrt(252)
                * addback.mean()
                / addback.std(ddof=1),
                interpretation="Explanatory return-component add-back at actual prior NAV and realized holdings; no resimulation or reinvestment; not a tradable frictionless strategy.",
            )
        )
    pd.DataFrame(cost_rows).to_csv(P / "realized_cost_diagnostics.csv", index=False)
    methods = CFG["methods"]
    ref = result.loc[result.variant.eq("reference")].set_index("model")
    columns = [
        ref.loc[f"{f}_{m}", "strategy"]
        for f in ("base", "pool", "full", "pruned")
        for m in methods
    ]
    observed, draws = draw_sharpes(
        returns[columns].to_numpy(), block=60, draws=2000, seed=42
    )
    contrasts = []
    aggregate = {}
    family = [[0, 1], [2, 3, 4, 5], [6, 7], [8]]
    for f, offset in [("pool", 9), ("full", 18), ("pruned", 27)]:
        for base, boff in [("base", 0), ("pool", 9), ("full", 18)]:
            if offset <= boff:
                continue
            delta = draws[:, offset : offset + 9] - draws[:, boff : boff + 9]
            point = observed[offset : offset + 9] - observed[boff : boff + 9]
            for j, m in enumerate(methods):
                a = ref.loc[f"{base}_{m}"]
                b = ref.loc[f"{f}_{m}"]
                contrasts.append(
                    dict(
                        reference_pool=base,
                        candidate_pool=f,
                        model=m,
                        reference_sharpe=a.sharpe,
                        candidate_sharpe=b.sharpe,
                        delta_sharpe=b.sharpe - a.sharpe,
                        delta_cagr=b.cagr - a.cagr,
                        delta_turnover=b.annual_gross_turnover
                        - a.annual_gross_turnover,
                        conditional_ci_lower=np.quantile(delta[:, j], 0.025),
                        conditional_ci_upper=np.quantile(delta[:, j], 0.975),
                    )
                )
            fd = np.mean([delta[:, ix].mean(axis=1) for ix in family], axis=0)
            aggregate[f"{f}_vs_{base}"] = dict(
                improved_models=int((point > 0).sum()),
                models=9,
                family_balanced_delta_sharpe=float(
                    np.mean([point[ix].mean() for ix in family])
                ),
                conditional_95_interval=np.quantile(fd, [0.025, 0.975]).tolist(),
            )
    pd.DataFrame(contrasts).to_csv(P / "factor_pool_pairs.csv", index=False)
    write_json(
        P / "factor_pool_effect.json",
        dict(
            contrasts=aggregate,
            resamples=2000,
            block_sessions=60,
            interpretation="Conditional on fixed recipes on reused research history; does not correct all past research selection and is not independent validation.",
            holdout_accessed=False,
        ),
    )
    for f in ("pool", "full", "pruned"):
        np.testing.assert_array_equal(
            returns[ref.loc[f"{f}_xgboost", "strategy"]],
            returns[ref.loc[f"{f}_ensemble_boosting", "strategy"]],
        )
    # Rank IC before and after the common risk overlay: separate alpha from the same defensive tilt.
    ic = pq.ParquetFile(P / "scores" / score_m["daily_ic"]["path"]).read().to_pandas()
    icmean = (
        ic.drop(columns=["date", "scorable_stocks", "market_stocks"])
        .mean()
        .rename("mean_final_rank_ic")
        .rename_axis("model")
        .reset_index()
    )
    t = pq.ParquetFile(P / "inputs/test_keys.parquet").read()
    dates = t["trade_date"].to_numpy()
    y = t["y"].to_numpy()
    pred = predictions()
    rows = []
    names = list(pred)
    for d in daily_slices(dates):
        valid = np.isfinite(y[d])
        matrix = np.column_stack([pred[n][d][valid] for n in names])
        ics = spearman_columns(matrix, y[d][valid], 30)
        rows.append(dict(date=dates[d.start], **dict(zip(names, ics, strict=True))))
    raw = pd.DataFrame(rows)
    raw.to_parquet(P / "raw_prediction_daily_ic.parquet", index=False)
    rawmean = (
        raw.drop(columns="date")
        .mean()
        .rename("mean_raw_rank_ic")
        .rename_axis("model")
        .reset_index()
    )
    icmean.merge(rawmean, on="model", validate="one_to_one").to_csv(
        P / "ic_summary.csv", index=False
    )
    compare_benchmarks(
        ROOT / "data/processed/a_share_framework_benchmarks_v1/daily.parquet",
        [r / "runs" for r in roots],
        P / "benchmark_excess.csv",
    )
    benchmark_new = pd.read_csv(P / "benchmark_excess.csv")
    benchmark_old = pd.read_csv(OLD / "benchmark_excess.csv")
    benchmark_old = benchmark_old.loc[benchmark_old.strategy.isin(old.strategy)]
    benchmark_new = benchmark_new.loc[benchmark_new.strategy.isin(result.strategy)]
    benchmark_all = pd.concat([benchmark_old, benchmark_new], ignore_index=True)
    assert set(benchmark_all.strategy) == set(result.strategy)
    assert not benchmark_all.duplicated(["strategy", "benchmark", "period"]).any()
    benchmark_all.to_csv(P / "benchmark_excess.csv", index=False)
    from inspect_rich_factor_models import run as inspect_models

    inspect_models()
    plot(result, returns)
    write_json(
        P / "audit.json",
        dict(
            holdout_accessed=False,
            new_replay_cases=len(checks),
            combined_cases=len(result),
            sessions=1212,
            exact_replayed_old_controls=control_count,
            exact_single_member_ensemble_controls=3,
            orders=sum(c["orders"] for c in checks),
            fills=sum(c["fills"] for c in checks),
            identical_original_93_rankx_rows=sum(
                p["rows"] for p in inputs["partitions"]
            ),
            inputs_sha256=sha(P / "inputs/manifest.json"),
            comparison_sha256=sha(P / "comparison.csv"),
            all_batch_scores_equal_canonical=True,
            full_candidate_depth_verified=True,
        ),
    )
    print(
        result[
            [
                "model",
                "variant",
                "sharpe",
                "cagr",
                "max_drawdown",
                "annual_gross_turnover",
            ]
        ].to_string(index=False),
        flush=True,
    )


def plot(results, returns):
    out = P / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update(
        {"axes.spines.top": False, "axes.spines.right": False, "font.size": 10}
    )
    ref = results.loc[results.variant.eq("reference")].set_index("model")
    methods = CFG["methods"]
    pools = ("base", "pool", "full", "pruned")
    colors = ["#9b7563", "#df9e4d", "#167a78", "#4c61aa"]
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    for i, f in enumerate(pools):
        ax.bar(
            np.arange(9) + (i - 1.5) * 0.19,
            [ref.loc[f"{f}_{m}", "sharpe"] for m in methods],
            width=0.19,
            label=f"{CFG['pools'][f]} factors",
            color=colors[i],
        )
    ax.set(
        xticks=np.arange(9),
        xticklabels=methods,
        ylabel="Net Sharpe",
        title="Same cohort, target, portfolio and execution | 2020–2024 reused research",
    )
    ax.tick_params(axis="x", rotation=20)
    ax.legend(ncol=4)
    ax.grid(axis="y", alpha=0.15)
    fig.savefig(out / "pool_sharpes.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    for ax, m in zip(axes, ["ridge", "rf", "xgboost"]):
        for f, c in zip(pools, colors):
            ax.plot(
                (1 + returns[ref.loc[f"{f}_{m}", "strategy"]]).cumprod(),
                label=f"{CFG['pools'][f]} factors",
                color=c,
            )
        ax.set(title=m, ylabel="Net wealth / initial capital")
        ax.legend()
        ax.grid(alpha=0.15)
    fig.savefig(out / "paired_nav.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for f, c in zip(pools, colors):
        r = ref.reindex([f"{f}_{m}" for m in methods])
        axes[0].scatter(
            r.annual_gross_turnover, r.sharpe, label=f"{CFG['pools'][f]}", color=c
        )
    axes[0].set(
        xlabel="Annual gross turnover",
        ylabel="Net Sharpe",
        title="All nine methods, no winner-only filtering",
    )
    axes[0].legend()
    r = results.loc[results.variant.eq("smooth20")]
    for f, c in zip(("full", "pruned"), colors[2:]):
        d = r.loc[r.model.str.startswith(f + "_")].set_index("model")
        ms = ["ridge", "rf", "xgboost"]
        axes[1].plot(
            ms,
            [d.loc[f"{f}_{m}", "sharpe"] - ref.loc[f"{f}_{m}", "sharpe"] for m in ms],
            marker="o",
            label=f"{CFG['pools'][f]}",
            color=c,
        )
    axes[1].set(
        title="Extra continuous volume impact k=20", ylabel="Change in net Sharpe"
    )
    axes[1].legend()
    fig.savefig(out / "turnover_and_impact.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    run()
