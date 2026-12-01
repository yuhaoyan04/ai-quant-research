"""Audit bounded follow-up, coupled parameter contrasts and cross-model transfer."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file as sha
from quant_research.research_boundary import (
    require_sealed_research_policy,
    assert_research_dates,
)
from analyze_framework_transfer import draw_sharpes
from evaluate_close5d_framework import run as compare_benchmarks
import analyze_execution_operations as operations
import run_close5d_liquidity as footprint
from fit_model_attribution import P, PARENT, CFG, CONFIG, CONTROLS, write_json
from diagnose_model_attribution import all_signals, holdings


def run():
    if (P / "release.json").exists():
        m = json.loads((P / "release.json").read_text())
        for name, h in m["artifacts"].items():
            assert sha(ROOT / name) == h
        return
    require_sealed_research_policy(CFG)
    protocol = json.loads((P / "protocol.json").read_text())
    assert protocol["fingerprint"]["config_sha256"] == sha(CONFIG)
    for job in protocol["jobs"]:
        r = json.loads((P / "fit_cache" / f"{job['name']}.json").read_text())
        assert sha(P / "models" / f"{job['name']}.joblib") == r["model_sha256"]
        assert (
            r["fingerprint"]
            == dict(protocol_sha256=sha(P / "protocol.json"), recipe=job)
            and not r["warnings"]
        )
    # Reproduce the actual training sample, including dates at the maturity boundary.
    ctx = np.load(PARENT / "inputs/context.npz")
    dates = ctx["dates"]
    assert_research_dates(dates, end="2020-01-01")
    assert_research_dates(ctx["test_dates"])
    from quant_research.close1d_baselines import daily_slices

    rng = np.random.default_rng(CFG["diagnostics"]["random_seed"])
    expected = np.concatenate(
        [
            np.sort(
                rng.choice(
                    np.arange(d.start, d.stop), min(64, d.stop - d.start), replace=False
                )
            )
            for d in daily_slices(dates)
        ]
    )
    np.testing.assert_array_equal(np.load(P / "training_sample_indices.npy"), expected)
    selected = json.loads((P / "balanced_selection.json").read_text())
    assert (
        not selected["uses_outcomes"] and selected["fit_end_exclusive"] == "2020-01-01"
    )
    designs = pd.read_csv(P / "backtest/design.csv")
    roots = sorted((P / "backtest").glob("batch_*"))
    frames = []
    pieces = []
    checks = []
    controls = 0
    footprint.DAILY = ROOT / CFG["daily"]
    footprint.LIQUIDITY = footprint.daily_liquidity()
    operations.SPREAD_STUDY = False
    sm = json.loads((P / "scores/manifest.json").read_text())
    score_path = P / "scores" / sm["scores"]["path"]
    assert sha(score_path) == sm["scores"]["sha256"]
    for root in roots:
        m = json.loads((root / "runs/manifest.json").read_text())
        assert not m["holdout_accessed"] and m["last_mark"] == "2024-12-31"
        for rel, h in m["files"].items():
            assert sha(root / "runs" / rel) == h
        bm = json.loads((root / "scores/manifest.json").read_text())
        t = pq.ParquetFile(root / "scores" / bm["scores"]["path"]).read()
        assert t.equals(pq.ParquetFile(score_path).read(columns=t.column_names))
        market = json.loads((root / "market/manifest.json").read_text())
        assert market["target_rows"] == len(t) * len(bm["strategies"])
        names = set(m["results"])
        design = designs.loc[designs.strategy.isin(names)]
        assert len(design) == len(names)
        operations.P = root
        operations.POLICIES = m["portfolios"]
        with ProcessPoolExecutor(
            max_workers=6, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            checks.extend(pool.map(operations.audit_case, design.to_dict("records")))
            pieces.extend(
                pool.map(footprint.footprint, [(root, "runs", name) for name in names])
            )
        frames.append(pd.read_csv(root / "runs/summary.csv"))
        for name in ["base_xgboost", "full_xgboost"]:
            path = root / "runs" / f"rankx_attr_{name}__reference"
            if path.exists():
                old = next(
                    (PARENT / "backtest").glob(
                        f"batch_*/runs/rankx_rich_{name}__reference"
                    )
                )
                for ledger in ["nav", "positions", "orders", "fills", "sleeves"]:
                    a = pd.read_parquet(old / f"{ledger}.parquet")
                    b = pd.read_parquet(path / f"{ledger}.parquet")
                    if "strategy" in a:
                        a = a.drop(columns="strategy")
                        b = b.drop(columns="strategy")
                    pd.testing.assert_frame_equal(a, b, check_exact=True)
                controls += 1
        print("Audited", root.name, flush=True)
    assert controls == 2 and len(checks) == 36
    new = pd.concat(frames, ignore_index=True).merge(
        designs, on="strategy", validate="one_to_one"
    )
    new = new.merge(
        pd.DataFrame([a for a, b in pieces]).drop(columns="phase"),
        on="strategy",
        validate="one_to_one",
    )
    old = pd.read_csv(PARENT / "comparison.csv")
    old = old.loc[old.variant.eq("reference") & old.model.isin(CONTROLS)]
    assert len(old) == 7
    duplicated = new.variant.eq("reference") & new.model.isin(
        ["base_xgboost", "full_xgboost"]
    )
    new = new.loc[~duplicated]
    result = pd.concat([old, new], ignore_index=True)
    assert len(result) == 41
    newreturns = pd.DataFrame({a["strategy"]: b for a, b in pieces})
    newreturns = newreturns[new.strategy]
    returns = pd.concat(
        [pd.read_parquet(PARENT / "daily_returns.parquet")[old.strategy], newreturns],
        axis=1,
    ).sort_index()
    assert len(returns) == 1212 and not returns.isna().any().any()
    result.to_csv(P / "comparison.csv", index=False)
    returns.to_parquet(P / "daily_returns.parquet")
    pd.DataFrame(checks).to_csv(P / "case_audits.csv", index=False)
    all_signals()
    holdings()
    from inspect_model_attribution_trees import run as inspect_trees

    inspect_trees()
    ref = result.loc[result.variant.eq("reference")].set_index("model")
    observed, draws = draw_sharpes(
        returns[result.strategy].to_numpy(), block=60, draws=2000, seed=42
    )
    positions = {name: i for i, name in enumerate(result.strategy)}

    def ci(vector):
        point = float(observed @ vector)
        samples = draws @ vector
        return point, *np.quantile(samples, [0.025, 0.975]).tolist()

    def vector(terms):
        v = np.zeros(len(result))
        for model, variant, weight in terms:
            name = result.loc[
                result.model.eq(model) & result.variant.eq(variant), "strategy"
            ].item()
            v[positions[name]] += weight
        return v

    contrasts = []
    for variant in CFG["paired_xgboost"]:
        v = vector(
            [
                (f"full_{variant}", "reference", 1),
                (f"base_{variant}", "reference", -1),
                ("full_xgboost", "reference", -1),
                ("base_xgboost", "reference", 1),
            ]
        )
        point, lo, hi = ci(v)
        contrasts.append(
            dict(
                contrast="pool_parameter_interaction",
                setting=variant,
                delta_sharpe=point,
                conditional_ci_lower=lo,
                conditional_ci_upper=hi,
                meaning="Change in full-minus-base pool gap after the same parameter change in both pools.",
            )
        )
    for name in (
        [j["name"] for j in protocol["jobs"]]
        + [n + "_smooth" for n in CFG["smoothing"]["apply_to"]]
        + ["full_fixed_ensemble"]
    ):
        if name.endswith("_smooth"):
            baseline = name[:-7]
        elif name in ["balanced_ridge", "balanced_rf"]:
            baseline = "base_" + name.split("_", 1)[1]
        elif name.startswith(("base_", "branch_")) or name == "new168_only":
            baseline = "base_xgboost"
        else:
            baseline = "full_xgboost"
        # Balanced XGBoost and branch recipes also have the original small-pool reference in the full table.
        if name == "balanced_xgboost":
            baseline = "base_xgboost"
        point, lo, hi = ci(
            vector([(name, "reference", 1), (baseline, "reference", -1)])
        )
        contrasts.append(
            dict(
                contrast="recipe_vs_reference",
                setting=name,
                reference=baseline,
                delta_sharpe=point,
                conditional_ci_lower=lo,
                conditional_ci_upper=hi,
                delta_cagr=ref.loc[name, "cagr"] - ref.loc[baseline, "cagr"],
                delta_turnover=ref.loc[name, "annual_gross_turnover"]
                - ref.loc[baseline, "annual_gross_turnover"],
            )
        )
    balanced = vector(
        [(f"balanced_{m}", "reference", 1 / 3) for m in ["ridge", "rf", "xgboost"]]
        + [(f"base_{m}", "reference", -1 / 3) for m in ["ridge", "rf", "xgboost"]]
    )
    point, lo, hi = ci(balanced)
    transfer = dict(
        balanced_three_model_mean_delta_sharpe=point,
        conditional_95_interval=[lo, hi],
        improved_models=int(
            sum(
                ref.loc["balanced_" + m, "sharpe"] > ref.loc["base_" + m, "sharpe"]
                for m in ["ridge", "rf", "xgboost"]
            )
        ),
        models=3,
    )
    pd.DataFrame(contrasts).to_csv(P / "paired_contrasts.csv", index=False)
    write_json(
        P / "transfer_effect.json",
        dict(
            **transfer,
            holdout_accessed=False,
            block_sessions=60,
            resamples=2000,
            interpretation="Exploratory reused historical research; conditional on fixed recipes, not independent validation or correction for all prior selection.",
        ),
    )
    compare_benchmarks(
        ROOT / "data/processed/a_share_framework_benchmarks_v1/daily.parquet",
        [r / "runs" for r in roots],
        P / "benchmark_excess.csv",
    )
    bn = pd.read_csv(P / "benchmark_excess.csv")
    bo = pd.read_csv(PARENT / "benchmark_excess.csv")
    bn = bn.loc[bn.strategy.isin(new.strategy)]
    bo = bo.loc[bo.strategy.isin(old.strategy)]
    pd.concat([bo, bn], ignore_index=True).to_csv(
        P / "benchmark_excess.csv", index=False
    )
    plot(result, returns)
    diagnostics = json.loads((P / "signal_diagnostics.json").read_text())
    write_json(
        P / "audit.json",
        dict(
            holdout_accessed=False,
            new_replays=len(checks),
            combined_cases=len(result),
            sessions=1212,
            exact_ledger_controls=controls,
            exact_score_controls=CONTROLS,
            orders=sum(c["orders"] for c in checks),
            fills=sum(c["fills"] for c in checks),
            independently_verified_causal_smoothing_rows=diagnostics[
                "independent_causal_smoothing_rows"
            ],
            training_sample_rows=len(expected),
            selection_uses_outcomes=False,
            full_candidates_verified=True,
            protocol_sha256=sha(P / "protocol.json"),
            comparison_sha256=sha(P / "comparison.csv"),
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


def plot(result, returns):
    out = P / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update(
        {"axes.spines.top": False, "axes.spines.right": False, "font.size": 10}
    )
    ref = result.loc[result.variant.eq("reference")].set_index("model")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    settings = ["xgboost", "columns20", "l2_100", "depth7"]
    x = np.arange(len(settings))
    for f, c, dx in [("base", "#a67c64", -0.17), ("full", "#167a78", 0.17)]:
        axes[0].bar(
            x + dx,
            [ref.loc[f"{f}_{s}", "sharpe"] for s in settings],
            width=0.32,
            label=f,
            color=c,
        )
        axes[1].bar(
            x + dx,
            [ref.loc[f"{f}_{s}", "annual_gross_turnover"] for s in settings],
            width=0.32,
            label=f,
            color=c,
        )
    for ax in axes:
        ax.set(xticks=x, xticklabels=settings)
        ax.legend()
        ax.grid(axis="y", alpha=0.15)
    axes[0].set(ylabel="Net Sharpe", title="Same parameter change in 61 / 261 pools")
    axes[0].set_ylim(0, result.sharpe.max() + 0.22)
    axes[1].set(ylabel="Annual gross turnover", title="Execution unchanged")
    fig.savefig(out / "parameter_pairs.png", dpi=170)
    plt.close(fig)
    signal = pd.read_csv(P / "signal_diagnostics.csv").set_index("model")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for f, c in [("base", "#a67c64"), ("full", "#167a78")]:
        for model in ["ridge", "rf", "xgboost"]:
            a = f"{f}_{model}"
            b = a + "_smooth"
            axes[0].plot(
                [
                    ref.loc[a, "annual_gross_turnover"],
                    ref.loc[b, "annual_gross_turnover"],
                ],
                [ref.loc[a, "sharpe"], ref.loc[b, "sharpe"]],
                marker="o",
                color=c,
                label=a,
            )
    axes[0].set(
        xlabel="Annual gross turnover",
        ylabel="Net Sharpe",
        title="Raw → causal three-session smoothing",
    )
    axes[0].legend(fontsize=8, ncol=2)
    ms = [
        "base_xgboost",
        "full_xgboost",
        "full_guarded",
        "balanced_xgboost",
        "full_xgboost_smooth",
    ]
    axes[1].bar(
        np.arange(len(ms)),
        [signal.loc[n, "top200_retention"] for n in ms],
        color="#4c61aa",
    )
    axes[1].set(
        xticks=np.arange(len(ms)),
        xticklabels=ms,
        ylabel="Next-session candidate retention",
        title="Ranking diagnostic, before portfolio buffers",
    )
    axes[1].tick_params(axis="x", rotation=25)
    fig.savefig(out / "stability_and_turnover.png", dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 4.5), layout="constrained")
    for n in [
        "base_xgboost",
        "full_xgboost",
        "full_guarded",
        "balanced_xgboost",
        "full_xgboost_smooth",
        "full_fixed_ensemble",
    ]:
        ax.plot((1 + returns[ref.loc[n, "strategy"]]).cumprod(), label=n)
    ax.set(
        xlim=(returns.index.min(), returns.index.max()),
        xticks=pd.to_datetime([f"{y}-01-02" for y in range(2020, 2025)]),
        xticklabels=[str(y) for y in range(2020, 2025)],
        ylabel="Net wealth / initial capital",
        title="Fixed representatives | 2020–2024 reused research, through 2024-12-31",
    )
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.15)
    fig.savefig(out / "representative_nav.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    run()
