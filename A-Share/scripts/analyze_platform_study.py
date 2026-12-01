"""Independent ledger audits, matched contrasts and compact research figures."""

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
from quant_research.experiment_registry import sha256_file
import analyze_execution_operations as operations
import run_close5d_liquidity as footprint
from analyze_framework_transfer import draw_sharpes
from evaluate_close5d_framework import run as compare_benchmarks

OUTPUT = ROOT / "data/processed/a_share_platform_study_v28"
BACKTEST = OUTPUT / "backtest_full_v2"


def feature_audit():
    root = ROOT / "data/processed/a_share_feature_expansion_v28"
    m = json.loads((root / "manifest.json").read_text())
    checks = {}
    cells = 0
    for part in m["partitions"].values():
        p = root / part["path"]
        assert sha256_file(p) == part["sha256"]
        d = pq.ParquetFile(p).read().to_pandas()
        cells += len(d) * 32
        for c in m["factor_columns"]:
            x = d[c].dropna().to_numpy()
            good = np.isfinite(x).all()
            if c.startswith("high_gap"):
                good &= (x <= 1e-8).all()
            elif c.startswith("low_gap"):
                good &= (x >= -1e-8).all()
            elif c.startswith(("channel_position", "path_efficiency")):
                good &= ((x >= -1e-8) & (x <= 1 + 1e-8)).all()
            elif c.startswith(
                (
                    "return_amount_corr",
                    "return_amount_change_corr",
                    "signed_amount_balance",
                    "amount_close_location",
                    "body_share",
                    "wick_imbalance",
                    "gap_intraday_corr",
                    "return_autocorr",
                )
            ):
                good &= (abs(x) <= 1 + 1e-7).all()
            checks[c] = checks.get(c, True) and bool(good)
    assert all(checks.values()), checks
    out = {
        "cells": cells,
        "infinite_cells": 0,
        "bound_checks": checks,
        "causal_reference_cells": m["independently_verified_cells"],
        "minimum_raw_coverage": m["minimum_coverage"],
        "holdout_accessed": False,
    }
    (root / "quality_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def run():
    if (OUTPUT / "release.json").exists():
        release = json.loads((OUTPUT / "release.json").read_text())
        for rel, h in release["artifacts"].items():
            assert sha256_file(ROOT / rel) == h
        print("Published v28 artifacts verified; no overwrite.")
        return
    quality = feature_audit()
    target_quality = json.loads(
        (ROOT / "data/processed/a_share_platform_labels_v28/audit.json").read_text()
    )
    assert not target_quality["holdout_accessed"]
    design = pd.read_csv(BACKTEST / "design.csv")
    checks = []
    frames = []
    pieces = []
    footprint.DAILY = ROOT / "data/processed/a_share_repaired_research_v24"
    footprint.LIQUIDITY = footprint.daily_liquidity()
    operations.SPREAD_STUDY = False
    score_root = OUTPUT / "scores"
    score_manifest = json.loads((score_root / "manifest.json").read_text())
    canonical_path = score_root / score_manifest["scores"]["path"]
    assert sha256_file(canonical_path) == score_manifest["scores"]["sha256"]
    for root in sorted(BACKTEST.glob("batch_*")):
        m = json.loads((root / "runs/manifest.json").read_text())
        assert not m["holdout_accessed"] and m["last_mark"] == "2024-12-31"
        for rel, h in m["files"].items():
            assert sha256_file(root / "runs" / rel) == h
        names = set(m["results"])
        batch_scores = json.loads((root / "scores/manifest.json").read_text())
        staged = pq.ParquetFile(root / "scores" / batch_scores["scores"]["path"]).read()
        canonical = pq.ParquetFile(canonical_path).read(columns=staged.column_names)
        assert staged.equals(
            canonical
        ), "Pipelined score caches differ from final fitted scores"
        market_manifest = json.loads((root / "market/manifest.json").read_text())
        expected_rows = int(
            (staged["trade_date"].to_numpy() <= np.datetime64("2024-12-30")).sum()
        ) * len(batch_scores["strategies"])
        assert (
            market_manifest["target_rows"] == expected_rows
        ), "Full cross-section was truncated by candidate depth"
        selected = design.loc[design.strategy.isin(names)]
        assert len(selected) == len(names)
        operations.P = root
        operations.POLICIES = m["portfolios"]
        with ProcessPoolExecutor(
            max_workers=8, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            checks.extend(pool.map(operations.audit_case, selected.to_dict("records")))
            pieces.extend(
                pool.map(footprint.footprint, [(root, "runs", n) for n in names])
            )
        frames.append(pd.read_csv(root / "runs/summary.csv"))
        for name in names:
            policy = m["portfolios"][name]
            if policy.get("max_account_name_weight") is not None:
                nav = pd.read_parquet(root / "runs" / name / "nav.parquet")
                assert nav.pretrade_target_max_weight.le(
                    policy["max_account_name_weight"] + 1e-12
                ).all()
                assert nav.name_cap_unpriced.ge(0).all()
        print("Ledger audit complete", root.name, flush=True)
    results = pd.concat(frames, ignore_index=True).merge(
        design, on="strategy", validate="one_to_one"
    )
    fp = pd.DataFrame([a for a, b in pieces]).drop(columns="phase")
    results = results.merge(fp, on="strategy", validate="one_to_one")
    returns = pd.DataFrame({a["strategy"]: b for a, b in pieces}).sort_index()
    assert len(returns) == 1212 and not returns.isna().any().any()
    results.to_csv(OUTPUT / "comparison.csv", index=False)
    returns.to_parquet(OUTPUT / "daily_returns.parquet")
    benchmark = ROOT / "data/processed/a_share_framework_benchmarks_v1/daily.parquet"
    compare_benchmarks(
        benchmark,
        [root / "runs" for root in sorted(BACKTEST.glob("batch_*"))],
        OUTPUT / "benchmark_excess.csv",
    )
    pd.DataFrame(checks).to_csv(OUTPUT / "case_audits.csv", index=False)
    methods = [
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
    pairs = []
    ref = results.loc[results.variant.eq("reference")].set_index("model")
    columns = [
        f"rankx_v28_{f}_{m}__reference" for f in ("base", "pool") for m in methods
    ]
    observed, draws = draw_sharpes(
        returns[columns].to_numpy(), block=60, draws=2000, seed=42
    )
    difference = draws[:, 9:] - draws[:, :9]
    for j, name in enumerate(methods):
        a = ref.loc[f"base_{name}"]
        b = ref.loc[f"pool_{name}"]
        pairs.append(
            dict(
                model=name,
                base_sharpe=a.sharpe,
                pool_sharpe=b.sharpe,
                delta_sharpe=b.sharpe - a.sharpe,
                delta_cagr=b.cagr - a.cagr,
                delta_turnover=b.annual_gross_turnover - a.annual_gross_turnover,
                bootstrap_lower=float(np.quantile(difference[:, j], 0.025)),
                bootstrap_upper=float(np.quantile(difference[:, j], 0.975)),
            )
        )
    pd.DataFrame(pairs).to_csv(OUTPUT / "factor_pool_pairs.csv", index=False)
    family_members = [[0, 1], [2, 3, 4, 5], [6, 7], [8]]
    family_point = np.mean(
        [np.mean((observed[9:] - observed[:9])[ix]) for ix in family_members]
    )
    family_draw = np.mean(
        [difference[:, ix].mean(axis=1) for ix in family_members], axis=0
    )
    aggregate = {
        "family_balanced_delta_sharpe": float(family_point),
        "conditional_bootstrap_95_interval": [
            float(np.quantile(family_draw, 0.025)),
            float(np.quantile(family_draw, 0.975)),
        ],
        "improved_models": int(sum(x["delta_sharpe"] > 0 for x in pairs)),
        "models": 9,
        "block_sessions": 60,
        "resamples": 2000,
        "interpretation": "Conditional on fixed recipes and this reused historical period; does not correct all prior research selection or establish independent validation.",
    }
    (OUTPUT / "factor_pool_effect.json").write_text(
        json.dumps(aggregate, indent=2) + "\n"
    )
    # The one-member ensemble is an exact control of score plumbing and replay.
    a = returns["rankx_v28_pool_xgboost__reference"]
    b = returns["rankx_v28_ensemble_boosting__reference"]
    np.testing.assert_array_equal(a, b)
    archived_controls = 0
    old = OUTPUT / "backtest/batch_00/runs"
    for name in design.loc[design.variant.eq("reference"), "strategy"]:
        if not (old / name / "nav.parquet").exists():
            continue
        newroot = next(
            root / "runs" / name
            for root in sorted(BACKTEST.glob("batch_*"))
            if (root / "runs" / name / "nav.parquet").exists()
        )
        for ledger in ["nav", "positions", "orders", "fills", "sleeves"]:
            pd.testing.assert_frame_equal(
                pd.read_parquet(old / name / f"{ledger}.parquet"),
                pd.read_parquet(newroot / f"{ledger}.parquet"),
                check_exact=True,
            )
        archived_controls += 1
    plot(results, returns, pd.DataFrame(pairs))
    receipt = {
        "holdout_accessed": False,
        "cases": len(results),
        "sessions": 1212,
        "orders": sum(c["orders"] for c in checks),
        "fills": sum(c["fills"] for c in checks),
        "feature_quality": quality,
        "label_quality": target_quality,
        "factor_pool_effect": aggregate,
        "exact_single_member_ensemble_control": True,
        "pipelined_scores_equal_final": True,
        "full_cross_section_candidate_counts_verified": True,
        "full_prefix_regular_reference_exact_controls": archived_controls,
        "benchmark_sha256": sha256_file(benchmark),
        "training_protocol_sha256": sha256_file(OUTPUT / "protocol.json"),
        "comparison_sha256": sha256_file(OUTPUT / "comparison.csv"),
        "source": "Frozen v24 repaired daily/minute, matched 1/5/10d train cohort; v27 execution plus explicitly named scenarios.",
    }
    (OUTPUT / "audit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        results[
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


def plot(results, returns, pairs):
    out = OUTPUT / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for i, row in enumerate(pairs.itertuples()):
        axes[0].plot([row.base_sharpe, row.pool_sharpe], [i, i], color="#bdc9d1")
        axes[0].scatter(
            row.base_sharpe, i, color="#b66b43", label="61 factors" if i == 0 else None
        )
        axes[0].scatter(
            row.pool_sharpe, i, color="#167a78", label="93 factors" if i == 0 else None
        )
    axes[0].set(
        yticks=range(len(pairs)),
        yticklabels=pairs.model,
        title="Same cohort and execution | net Sharpe",
    )
    axes[0].invert_yaxis()
    axes[0].legend()
    axes[0].grid(axis="x", alpha=0.15)
    r = results.loc[
        results.variant.eq("reference")
        & results.model.isin(
            ["pool_ridge", "pool_rf", "pool_xgboost", "ensemble_balanced"]
        )
    ]
    for row in r.itertuples():
        axes[1].plot((1 + returns[row.strategy]).cumprod(), label=row.model)
    axes[1].set(
        title="Prespecified representatives | no best-case selection",
        ylabel="Net wealth / initial capital",
    )
    axes[1].set_xlim(returns.index.min(), returns.index.max())
    axes[1].legend()
    axes[1].grid(alpha=0.15)
    fig.savefig(out / "pool_and_nav.png", dpi=170)
    plt.close(fig)
    variants = [
        "reference",
        "band_edge",
        "liquid100m",
        "name_cap",
        "smooth20",
        "smooth40",
        "spread_stress",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    models = ["pool_ridge", "pool_rf", "pool_xgboost"]
    turnover_rules = ["reference", "band_edge", "liquid100m", "name_cap"]
    for i, name in enumerate(models):
        group = (
            results.loc[results.model.eq(name)].set_index("variant").reindex(variants)
        )
        axes[0].plot(variants, group.sharpe, marker="o", label=name)
        axes[1].bar(
            np.arange(len(turnover_rules)) + (i - 1) * 0.25,
            group.reindex(turnover_rules).annual_gross_turnover,
            width=0.24,
            label=name,
        )
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].set(title="Execution and portfolio controls", ylabel="Net Sharpe")
    axes[0].legend()
    axes[1].set(
        title="Portfolio rules | actual turnover",
        xticks=np.arange(len(turnover_rules)),
        xticklabels=turnover_rules,
        ylabel="Annual gross turnover",
    )
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].set_ylim(0, 9)
    axes[1].legend(loc="upper center", ncol=3, fontsize=8)
    fig.savefig(out / "portfolio_and_cost.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    run()
