"""Audit the separately registered 37-account common-risk structural repair."""

from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import checked_file, digest
from quant_research.statistical_risk import read_statistical_risk, portfolio_variance
from research_common_risk_v37 import CFG, P, PARENT, load
from analyze_advanced_pipeline_v37 import audit_root
from analyze_framework_review_v35 import metrics, paired_interval
from fit_rich_factor_study import write_json


def check_covariance():
    receipt = load(P / "risk_manifest.json")
    checked_file(P / "risk.npz", receipt["sha256"])
    checked_file(PARENT / "statistical_risk.npz", receipt["source_sha256"])
    old = np.load(PARENT / "statistical_risk.npz")
    new = np.load(P / "risk.npz")
    for key in ["dates", "names"]:
        np.testing.assert_array_equal(old[key], new[key])
    b = old["loadings"].astype(float)
    added = b[:, :, 0] ** 2
    b[:, :, 0] *= np.sqrt(2)
    d = np.maximum(old["diagonal"].astype(float) - added, 0.0001)
    np.testing.assert_array_equal(new["loadings"], b.astype("float32"))
    np.testing.assert_array_equal(new["diagonal"], d.astype("float32"))
    if not np.isfinite(b).all() or not np.isfinite(d).all() or not (d > 0).all():
        raise ValueError("Nonfinite or nonpositive covariance")
    if np.max(pd.to_datetime(new["dates"])) >= pd.Timestamp("2025-01-01"):
        raise ValueError("Sealed risk observation")


def check_policy(root, source):
    actual = load(root / "runs/manifest.json")
    previous = load(source / "runs/manifest.json")
    design = pd.read_csv(root / "design.csv").set_index("strategy")
    for name, policy in actual["portfolios"].items():
        model = design.loc[name, "model"]
        reference = (
            name
            if name in previous["portfolios"]
            else name.replace("__pca_only_", "__pca10_")
        )
        old = previous["portfolios"][reference]
        for field in policy:
            expected = (
                CFG["alpha_coefficients"][model]
                if field == "qp_alpha_shrinkage"
                else old[field]
            )
            if policy[field] != expected:
                raise ValueError(f"Undeclared policy change {name}: {field}")
    market = load(root.parent / "market/manifest.json")
    parent_market = load(source.parent / "market/manifest.json")
    if market["files"]["market.parquet"] != parent_market["files"]["market.parquet"]:
        raise ValueError("Price data changed")
    bundle = load(root / "allocator.json")
    checked_file(ROOT / bundle["risk"]["path"], bundle["risk"]["sha256"])


def forecast_calibration(continuous):
    risk = read_statistical_risk(P / "risk.npz")
    rows = []
    for row in continuous.loc[continuous.execution.eq("volume_impact")].itertuples():
        path = P / "continuous/backtest/runs" / row.strategy
        n = pd.read_parquet(path / "nav.parquet")
        days = pd.DatetimeIndex(n.trade_date)
        following = dict(zip(days, n["return"].shift(-1)))
        clocks = dict(zip(days, pd.to_datetime(n.statistical_risk_source_date)))
        positions = pd.read_parquet(
            path / "positions.parquet", columns=["trade_date", "security_id", "weight"]
        )
        forecast, realized = [], []
        for day, g in positions.groupby("trade_date"):
            source, r = clocks.get(pd.Timestamp(day)), following.get(pd.Timestamp(day))
            if pd.isna(source) or not np.isfinite(r):
                continue
            b, d, _ = risk.at(source, list(g.security_id))
            forecast.append(portfolio_variance(g.weight.to_numpy(), b, d))
            realized.append(r)
        variance = np.var(realized, ddof=1)
        rows.append(
            dict(
                model=row.model,
                allocation=row.allocation,
                days=len(forecast),
                rms_forecast_annual_volatility=float(np.sqrt(252 * np.mean(forecast))),
                aligned_realized_annual_volatility=float(np.sqrt(252 * variance)),
                variance_ratio=float(variance / np.mean(forecast)),
            )
        )
    pd.DataFrame(rows).to_csv(P / "risk_forecast_calibration.csv", index=False)


def run():
    plan = load(P / "registered_plan.json")
    for name, sha in plan["sources"].items():
        checked_file(ROOT / name, sha)
    check_covariance()
    frames, checks = [], []
    for year in CFG["folds"]:
        root = P / f"fold_{year}/backtest"
        check_policy(root, PARENT / f"fold_{year}/backtest")
        r, c = audit_root(root)
        r["fold"] = year
        frames.append(r)
        checks += c
    static = pd.concat(frames, ignore_index=True)
    static.to_csv(P / "static_results.csv", index=False)
    check_policy(P / "continuous/backtest", PARENT / "continuous/backtest")
    continuous, c = audit_root(P / "continuous/backtest")
    checks += c
    continuous.to_csv(P / "continuous_results.csv", index=False)
    original = pd.read_csv(PARENT / "static_results.csv")
    units = pd.read_csv(PARENT / "return_units_followup/static_results.csv")
    base = original.loc[
        original.model.eq("xgb") & original.allocation.eq("legacy")
    ].set_index("fold")
    pairs = []
    for (model, allocation), g in static.groupby(["model", "allocation"]):
        old = units if model == "xgb_curve" else original
        matched = old.loc[
            old.model.eq(model) & old.allocation.eq(allocation)
        ].set_index("fold")
        # Additional PCA-only controls did not exist in the earlier matrix.
        references = [("frozen_xgb", base)]
        if len(matched):
            references.append(("matching_old_covariance", matched))
        for name, comparison in references:
            delta = g.set_index("fold").sharpe - comparison.sharpe
            pairs.append(
                dict(
                    model=model,
                    allocation=allocation,
                    reference=name,
                    median_delta=float(delta.median()),
                    min_delta=float(delta.min()),
                    max_delta=float(delta.max()),
                    better_folds=int(delta.gt(0).sum()),
                )
            )
    pd.DataFrame(pairs).to_csv(P / "paired_fold_deltas.csv", index=False)
    baseline = pd.read_parquet(
        PARENT / "continuous/backtest/runs/v37_xgb__legacy_volume_impact/nav.parquet"
    )
    hurdles, intervals, years = [], [], []
    for row in continuous.itertuples():
        n = pd.read_parquet(
            P / "continuous/backtest/runs" / row.strategy / "nav.parquet"
        )
        days = pd.DatetimeIndex(n.trade_date)
        r = n["return"].to_numpy()
        if not days.equals(pd.DatetimeIndex(baseline.trade_date)):
            raise ValueError("Unpaired continuous comparison")
        hurdles.append(
            dict(
                model=row.model,
                allocation=row.allocation,
                execution=row.execution,
                sharpe_zero=row.sharpe,
                sharpe_2pct=metrics(r, (days[-1] - days[0]).days, 0.02)["sharpe"],
                realized_volatility=float(r.std(ddof=1) * np.sqrt(252)),
            )
        )
        for year in range(2020, 2025):
            take = days.year == year
            years.append(
                dict(
                    model=row.model,
                    allocation=row.allocation,
                    execution=row.execution,
                    year=year,
                    **metrics(
                        r[take],
                        (pd.Timestamp(year + 1, 1, 1) - pd.Timestamp(year, 1, 1)).days,
                    ),
                )
            )
        if (
            row.model == "xgb_curve"
            and row.allocation == "pca10"
            and row.execution == "volume_impact"
        ):
            for block in [5, 20, 60]:
                lo, hi = paired_interval(
                    r, baseline["return"].to_numpy(), block, 2000, 20261202
                )
                intervals.append(
                    dict(
                        reference="frozen_xgb",
                        block=block,
                        lower=lo,
                        upper=hi,
                        conditional=True,
                    )
                )
    pd.DataFrame(hurdles).to_csv(P / "hurdle_sensitivity.csv", index=False)
    pd.DataFrame(years).to_csv(P / "calendar_year_results.csv", index=False)
    pd.DataFrame(intervals).to_csv(P / "paired_uncertainty.csv", index=False)
    pd.DataFrame(checks).to_csv(P / "execution_audits.csv", index=False)
    forecast_calibration(continuous)
    if len(static) != 30 or len(continuous) != 7:
        raise ValueError("Incomplete common-risk repair")
    write_json(
        P / "audit.json",
        dict(
            holdout_accessed=False,
            static_replays=30,
            continuous_replays=7,
            registration_scope=CFG["registration_scope"],
            source_sha256=digest(Path(__file__)),
            plan_sha256=digest(P / "registered_plan.json"),
            orders=sum(c["orders"] for c in checks),
            fills=sum(c["fills"] for c in checks),
            files={p.name: digest(p) for p in P.glob("*.csv")},
        ),
    )
    print("Common-risk structural repair audit complete: 37 accounts", flush=True)


if __name__ == "__main__":
    run()
