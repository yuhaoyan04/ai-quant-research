"""Independent execution, risk-guard and performance audit of all 138 cases."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd

from quant_research.ingest import ROOT
from quant_research.research_review import checked_file, digest, verify_cached_bundle
from quant_research.statistical_risk import read_statistical_risk, portfolio_variance
from research_advanced_pipeline_v37 import CFG, P, P32, P34, P35, load
from research_review_platform_v35 import require_review_runtime
from analyze_framework_review_v35 import metrics, paired_interval
from analyze_portfolio_execution_v34 import canonical_root, extra_case
from fit_rich_factor_study import write_json
import analyze_execution_operations as operations


def audit_risk(task):
    root, row = task
    path = root / "runs" / row["strategy"]
    n = pd.read_parquet(path / "nav.parquet")
    result = extra_case((root, {**row, "allocation": "joint_cash"}))
    valid = n.qp_risk_source_date.notna()
    if not (
        n.loc[valid, "qp_intended_buy_fraction"]
        <= n.loc[valid, "qp_available_buy_fraction"] + 2e-6
    ).all():
        raise ValueError("Risk projection broke cash feasibility")
    result.update(risk_projection_days=0, risk_budget_relaxed_days=0)
    if "risk_vol_target" in n:
        guard = n.loc[n.risk_vol_target.notna()]
        attainable = ~guard.risk_guard_relaxed.astype(bool)
        if not (
            guard.loc[attainable, "risk_sigma_after"]
            <= guard.loc[attainable, "risk_vol_target"] + 1e-7
        ).all():
            raise ValueError("Attainable ex-ante risk budget violated")
        if not (guard.risk_sigma_after <= guard.risk_sigma_before + 1e-7).all():
            raise ValueError("Risk projection increased forecast variance")
        result.update(
            risk_projection_days=int(guard.risk_guard_projected.sum()),
            risk_budget_relaxed_days=int(guard.risk_guard_relaxed.sum()),
            mean_target_sigma=float(guard.risk_sigma_after.mean()),
            maximum_target_sigma=float(guard.risk_sigma_after.max()),
        )
    if "statistical_risk_source_date" in n:
        r = n.loc[n.statistical_risk_source_date.notna()]
        if not (
            pd.to_datetime(r.statistical_risk_source_date)
            < pd.to_datetime(r.trade_date)
        ).all():
            raise ValueError("Future statistical risk snapshot")
    return result


def audit_root(root):
    manifest = load(root / "runs/manifest.json")
    verify_cached_bundle(root / "runs", manifest)
    if manifest["holdout_accessed"] or manifest["last_mark"] != "2024-12-31":
        raise ValueError("Unsafe replay boundary")
    adapter = manifest["allocation_adapter"]
    checked_file(root / "allocator.json", adapter["bundle_sha256"])
    checked_file(
        ROOT / "src/quant_research/advanced_portfolio.py", adapter["adapter_sha256"]
    )
    design = pd.read_csv(root / "design.csv")
    operations.P, operations.POLICIES, operations.SPREAD_STUDY = (
        root,
        manifest["portfolios"],
        False,
    )
    tasks = [
        {**r, "variant": "v37", "expected_sessions": manifest["sessions"]}
        for r in design.to_dict("records")
    ]
    with ProcessPoolExecutor(
        max_workers=8, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        checks = list(pool.map(operations.audit_case, tasks))
        diagnostics = list(pool.map(audit_risk, [(root, r) for r in tasks]))
    for check in checks:
        check["source_root"] = str(root.relative_to(P))
    result = (
        pd.read_csv(root / "runs/summary.csv")
        .merge(design, on="strategy", validate="one_to_one")
        .merge(pd.DataFrame(diagnostics), on="strategy", validate="one_to_one")
    )
    for row in result.itertuples():
        nav = pd.read_parquet(
            root / "runs" / row.strategy / "nav.parquet",
            columns=["trade_date", "nav", "return"],
        )
        dates = pd.DatetimeIndex(nav.trade_date)
        r = (
            nav.nav.to_numpy() / np.r_[row.initial_cash_cny, nav.nav.to_numpy()[:-1]]
            - 1
        )
        np.testing.assert_allclose(r, nav["return"], atol=1e-14, rtol=0)
        stat = metrics(r, (dates[-1] - pd.Timestamp(row.start)).days)
        for col in ["sharpe", "cagr", "calmar", "max_drawdown"]:
            np.testing.assert_allclose(
                stat[col], getattr(row, col), atol=1e-10, rtol=1e-10
            )
    return result, checks


def audit_preparation():
    plan = load(P / "registered_plan.json")
    for name, sha in plan["sources"].items():
        checked_file(ROOT / name, sha)
    for year in CFG["folds"]:
        m = load(P / f"fold_{year}/scores/manifest.json")
        if m["last_label_known"] >= f"{year}-01-01":
            raise ValueError("Immature transform/model cutoff")
        for name, sha in m["calibration_files"].items():
            path = P / f"fold_{year}/calibration" / name
            checked_file(path, sha)
            c = load(path)
            if (
                c["last_label_known"] >= f"{year}-01-01"
                or (np.diff(c["curve"]) < -1e-15).any()
                or not 0.25 <= c["slope"] <= 4
            ):
                raise ValueError("Invalid OOF calibration")
        for name in [
            "ridge_gaussian",
            "ridge_whiten",
            "ridge_conditional",
            "xgb_conditional",
        ]:
            path = P / f"fold_{year}/fit/{name}"
            m = load(path / "manifest.json")
            verify_cached_bundle(path, m)
            if m["last_label_known"] >= m["training_cutoff_exclusive"]:
                raise ValueError("Future model or whitening labels")
    risk = load(P / "statistical_risk_manifest.json")
    checked_file(P / "statistical_risk.npz", risk["sha256"])
    checked_file(ROOT / "src/quant_research/statistical_risk.py", risk["source_sha256"])
    verify_cached_bundle(P / "inputs", load(P / "inputs/manifest.json"))


def run():
    require_review_runtime()
    audit_preparation()
    static = []
    checks = []
    for year in CFG["folds"]:
        root = P / f"fold_{year}/backtest"
        r, c = audit_root(root)
        r["fold"] = year
        static.append(r)
        checks += c
        for source, original in [("xgb", "xgb_final"), ("ridge", "ridge")]:
            old = (
                canonical_root(year)
                / "runs"
                / f"v34_{year}_{original}__joint_cash_volume_impact"
            )
            new = root / "runs" / f"v37_{source}__legacy_volume_impact"
            for file in ["nav", "positions", "fills", "orders", "sleeves"]:
                a, b = [pd.read_parquet(p / f"{file}.parquet") for p in [old, new]]
                cols = [c for c in a if c != "strategy"]
                pd.testing.assert_frame_equal(a[cols], b[cols], check_exact=True)
        print("Advanced static independent audit", year, flush=True)
    static = pd.concat(static, ignore_index=True)
    static.to_csv(P / "static_results.csv", index=False)
    static.groupby(["model", "allocation"])[
        [
            "sharpe",
            "cagr",
            "calmar",
            "max_drawdown",
            "annual_gross_turnover",
            "mean_cash_weight",
        ]
    ].agg(["median", "min", "max"]).to_csv(P / "static_summary.csv")
    continuous, c = audit_root(P / "continuous/backtest")
    checks += c
    continuous.to_csv(P / "continuous_results.csv", index=False)
    root = P / "continuous/backtest/runs"
    daily = {}
    years = []
    hurdles = []
    risk_actual = []
    risk = read_statistical_risk(P / "statistical_risk.npz")
    for row in continuous.itertuples():
        n = pd.read_parquet(root / row.strategy / "nav.parquet")
        dates = pd.DatetimeIndex(n.trade_date)
        r = n["return"].to_numpy()
        daily[(row.model, row.allocation, row.execution)] = (dates, r)
        for year in sorted(set(dates.year)):
            ix = dates.year == year
            years.append(
                dict(
                    model=row.model,
                    allocation=row.allocation,
                    execution=row.execution,
                    year=year,
                    total_return=float(np.prod(1 + r[ix]) - 1),
                    **metrics(r[ix], 366 if year % 4 == 0 else 365),
                )
            )
        hurdles.append(
            dict(
                model=row.model,
                allocation=row.allocation,
                execution=row.execution,
                sharpe_zero=row.sharpe,
                sharpe_2pct=metrics(r, (dates[-1] - dates[0]).days, 0.02)["sharpe"],
                sharpe_3pct=metrics(r, (dates[-1] - dates[0]).days, 0.03)["sharpe"],
                realized_volatility=float(r.std(ddof=1) * np.sqrt(252)),
            )
        )
        if row.allocation.startswith("pca"):
            positions = pd.read_parquet(
                root / row.strategy / "positions.parquet",
                columns=["trade_date", "security_id", "weight"],
            )
            estimate = dict(
                zip(
                    pd.to_datetime(n.trade_date),
                    pd.to_datetime(n.statistical_risk_source_date),
                )
            )
            values = []
            for day, g in positions.groupby("trade_date"):
                source = estimate.get(pd.Timestamp(day))
                if pd.isna(source):
                    continue
                b, d, _ = risk.at(source, list(g.security_id))
                values.append(
                    float(np.sqrt(252 * portfolio_variance(g.weight.to_numpy(), b, d)))
                )
            risk_actual.append(
                dict(
                    model=row.model,
                    allocation=row.allocation,
                    execution=row.execution,
                    mean_actual_weight_forecast_sigma=float(np.mean(values)),
                    maximum_actual_weight_forecast_sigma=float(np.max(values)),
                    fraction_above_budget=(
                        float(
                            np.mean(
                                np.asarray(values)
                                > (0.08 if row.allocation == "pca08" else 0.10) + 1e-5
                            )
                        )
                        if row.allocation != "pca_only"
                        else None
                    ),
                )
            )
    for source, original in [("xgb", "xgb_final"), ("ridge", "ridge")]:
        for file in ["nav", "positions", "fills", "orders", "sleeves"]:
            old = P35 / "runs" / f"v35_{original}__joint_cash_volume_impact"
            new = root / f"v37_{source}__legacy_volume_impact"
            a, b = [pd.read_parquet(p / f"{file}.parquet") for p in [old, new]]
            cols = [c for c in a if c != "strategy"]
            pd.testing.assert_frame_equal(a[cols], b[cols], check_exact=True)
    reference_dates, reference = daily[("xgb", "legacy", "volume_impact")]
    intervals = []
    for key in [
        ("xgb_curve", "pca10", "volume_impact"),
        ("xgb", "pca10", "volume_impact"),
        ("xgb_scale", "pca10", "volume_impact"),
        ("xgb_conditional", "pca10", "volume_impact"),
    ]:
        dates, r = daily[key]
        if not dates.equals(reference_dates):
            raise ValueError("Unpaired performance clock")
        for block in [5, 20, 60]:
            lo, hi = paired_interval(r, reference, block, 2000, 20261202)
            intervals.append(
                dict(
                    model=key[0],
                    allocation=key[1],
                    block=block,
                    lower=lo,
                    upper=hi,
                    conditional=True,
                )
            )
    benchmark = pd.read_parquet(
        ROOT / "data/processed/a_share_framework_benchmarks_v1/daily.parquet"
    )
    b = benchmark.loc[
        benchmark.return_type.eq("total_return") & benchmark.benchmark.eq("CSI500")
    ].copy()
    b.index = pd.to_datetime(b.tradeDate, format="%Y%m%d")
    br = b.close.sort_index().pct_change(fill_method=None)
    attribution = []
    for row in continuous.itertuples():
        n = pd.read_parquet(root / row.strategy / "nav.parquet")
        dates = pd.DatetimeIndex(n.trade_date)
        r = n["return"].to_numpy()
        exposure = (1 - n.cash.shift(1) / n.nav.shift(1)).fillna(0).to_numpy()
        matched = exposure * br.reindex(dates).to_numpy()
        if not np.isfinite(matched).all():
            raise ValueError("Missing exposure benchmark")
        power = 365.25 / (dates[-1] - dates[0]).days
        active = r - matched
        attribution.append(
            dict(
                model=row.model,
                allocation=row.allocation,
                execution=row.execution,
                matched_relative_wealth_cagr=float(
                    (np.prod(1 + r) / np.prod(1 + matched)) ** power - 1
                ),
                matched_ir=float(np.sqrt(252) * active.mean() / active.std(ddof=1)),
            )
        )
    pd.DataFrame(years).to_csv(P / "calendar_year_results.csv", index=False)
    pd.DataFrame(hurdles).to_csv(P / "hurdle_sensitivity.csv", index=False)
    pd.DataFrame(risk_actual).to_csv(P / "actual_risk_diagnostics.csv", index=False)
    pd.DataFrame(intervals).to_csv(P / "paired_uncertainty.csv", index=False)
    pd.DataFrame(attribution).to_csv(P / "exposure_matched_benchmark.csv", index=False)
    pd.DataFrame(checks).to_csv(P / "execution_audits.csv", index=False)
    base = static.loc[
        static.model.eq("xgb") & static.allocation.eq("legacy")
    ].set_index("fold")
    paired = []
    for (model, allocation), g in static.groupby(["model", "allocation"]):
        d = g.set_index("fold").sharpe - base.sharpe
        paired.append(
            dict(
                model=model,
                allocation=allocation,
                median_delta=float(d.median()),
                min_delta=float(d.min()),
                max_delta=float(d.max()),
                better_folds=int(d.gt(0).sum()),
            )
        )
    pd.DataFrame(paired).to_csv(P / "paired_fold_deltas.csv", index=False)
    if len(static) != 100 or len(continuous) != 38:
        raise ValueError("Incomplete advanced study matrix")
    write_json(
        P / "audit.json",
        dict(
            holdout_accessed=False,
            static_replays=100,
            continuous_replays=38,
            orders=sum(r["orders"] for r in checks),
            fills=sum(r["fills"] for r in checks),
            anchor_ledger_invariance=True,
            registered_plan_sha256=digest(P / "registered_plan.json"),
            analysis_source_sha256=digest(Path(__file__)),
            files={p.name: digest(p) for p in P.glob("*.csv")},
            qualifications=[
                "Risk budget is ex-ante and may be unattainable due to carried positions or partial fills.",
                "Risk projection is a feasible-line heuristic, not an exact quadratic-constrained optimum.",
                "Historical repeated selection; overlapping five cuts; all intervals conditional.",
                "Exposure-matched index is evaluation-only and does not neutralize industry/size/style.",
            ],
        ),
    )
    print("Advanced complete audit passed: 138 accounts", flush=True)


if __name__ == "__main__":
    run()
