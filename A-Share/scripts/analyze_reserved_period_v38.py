"""Independent fixed-period ledger checks, benchmark comparisons and HAC alpha."""

from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.research_review import checked_file, digest, verify_cached_bundle
from quant_research.holdout_authorization import (
    evaluation_scope,
    validate_frozen_forecast,
)
from quant_research.capm_attribution import capm_record, newey_west_ols
from analyze_framework_review_v35 import metrics
from analyze_portfolio_execution_v34 import extra_case
from fit_rich_factor_study import write_json
from evaluate_reserved_period_v38 import (
    P,
    ROOT,
    CFG,
    CONFIG,
    FIRST,
    LAST,
    STRATEGY,
    load,
)
import analyze_execution_operations as operations


def run():
    for name, sha in load(P / "registered_plan.json")["sources"].items():
        checked_file(ROOT / name, sha)
    root = P / "backtest"
    receipt = load(root / "runs/manifest.json")
    verify_cached_bundle(root / "runs", receipt)
    scope = evaluation_scope(CONFIG, FIRST, LAST)
    # Legacy notice parser labels every output research-only and precedes the
    # merge with older notices. Preserve that receipt and expose truthful final metadata.
    notice_root = P / "notices"
    original_notice_receipt = notice_root / "parser_manifest.json"
    if not original_notice_receipt.exists():
        original_notice_receipt.write_bytes(
            (notice_root / "manifest.json").read_bytes()
        )
    notice_rows = pd.read_csv(notice_root / "listing_notices.csv")
    combined = load(notice_root / "combined_manifest.json")
    checked_file(notice_root / "listing_notices.csv", combined["sha256"])
    write_json(
        notice_root / "manifest.json",
        dict(
            holdout_accessed=True,
            evaluation_authorization_sha256=scope["config_sha256"],
            listing_notices_sha256=combined["sha256"],
            announcements=len(notice_rows),
            securities=int(notice_rows.security_id.nunique()),
            parser_manifest_sha256=digest(original_notice_receipt),
            combined_manifest_sha256=digest(notice_root / "combined_manifest.json"),
            download_manifest_sha256=digest(notice_root / "download_manifest.json"),
        ),
    )
    if (
        not receipt["holdout_accessed"]
        or receipt["strategy_count"] != 1
        or receipt["evaluation_authorization_sha256"] != scope["config_sha256"]
    ):
        raise ValueError("Wrong evaluation scope or undeclared comparisons")
    fm = load(P / "fit/manifest.json")
    if (
        fm["holdout_label_fitting"]
        or not pd.Timestamp(fm["last_label_known"]) < scope["cutoff"]
    ):
        raise ValueError("Fit used held-out targets")
    for folder, data in [
        ("controller", "exposures.parquet"),
        ("inputs", "market_views.parquet"),
    ]:
        m = load(P / folder / "manifest.json")
        validate_frozen_forecast(
            pd.read_parquet(P / folder / data).trade_date, m, scope
        )
    policy = receipt["portfolios"][STRATEGY]
    old = load(ROOT / "data/processed/a_share_framework_review_v35/runs/manifest.json")[
        "portfolios"
    ]["v35_xgb_final__joint_cash_volume_impact"]
    if {
        k: v for k, v in policy.items() if k not in ["source", "weight_score_source"]
    } != {k: v for k, v in old.items() if k not in ["source", "weight_score_source"]}:
        raise ValueError("Held-out portfolio recipe changed")
    row = dict(
        strategy=STRATEGY,
        model="xgb_final",
        allocation="joint_cash",
        variant="reserved",
        expected_sessions=receipt["sessions"],
        evaluation_end_exclusive=CFG["evaluation_end_exclusive"],
    )
    operations.P, operations.POLICIES, operations.SPREAD_STUDY = (
        root,
        receipt["portfolios"],
        False,
    )
    execution = operations.audit_case(row)
    diagnostics = extra_case((root, row))
    path = root / "runs" / STRATEGY
    n = pd.read_parquet(path / "nav.parquet")
    n.trade_date = pd.to_datetime(n.trade_date)
    dates = pd.DatetimeIndex(n.trade_date)
    ret = n.nav.to_numpy() / np.r_[1e8, n.nav.to_numpy()[:-1]] - 1
    np.testing.assert_allclose(ret, n["return"], atol=1e-14, rtol=0)
    summary = pd.read_csv(root / "runs/summary.csv").iloc[0]
    perf = metrics(ret, (dates[-1] - dates[0]).days)
    for k in ["sharpe", "cagr", "calmar", "max_drawdown"]:
        np.testing.assert_allclose(perf[k], summary[k], rtol=1e-10, atol=1e-10)
    records = [
        dict(
            period="full",
            start=str(FIRST),
            end=str(LAST),
            observations=len(ret),
            total_return=float(n.nav.iloc[-1] / 1e8 - 1),
            **perf
        )
    ]
    for year in [2025, 2026]:
        take = dates.year == year
        ix = np.flatnonzero(take)
        start = dates[max(0, ix[0] - 1)]
        records.append(
            dict(
                period=str(year),
                start=str(start.date()),
                end=str(dates[ix[-1]].date()),
                observations=len(ix),
                total_return=float(np.prod(1 + ret[take]) - 1),
                **metrics(ret[take], (dates[ix[-1]] - start).days)
            )
        )
    pd.DataFrame(records).to_csv(P / "period_metrics.csv", index=False)
    source = ROOT / "data/a_share_full/benchmark_indices.parquet"
    b = pd.read_parquet(
        source,
        columns=["trade_date", "instrument_id", "close", "pre_close"],
        filters=[
            ("trade_date", ">=", str(FIRST)),
            ("trade_date", "<=", str(LAST)),
            ("instrument_id", "in", CFG["benchmarks"]),
        ],
    )
    b.trade_date = pd.to_datetime(b.trade_date)
    if b.duplicated(["trade_date", "instrument_id"]).any():
        raise ValueError("Duplicate benchmark keys")
    returns = (
        b.assign(r=b.close / b.pre_close - 1)
        .pivot(index="trade_date", columns="instrument_id", values="r")
        .reindex(dates)
    )
    if returns.isna().any().any() or not np.isfinite(returns).all().all():
        raise ValueError("Incomplete held-out benchmark")
    # Both strategy and comparator start at the first closing mark, without prior inventory.
    returns.iloc[0] = 0
    bt = []
    alpha = []
    paired = pd.DataFrame(
        dict(
            trade_date=dates,
            strategy_return=ret,
            nav=n.nav.to_numpy(),
            cash_weight=(n.cash / n.nav).to_numpy(),
        )
    )
    cash_fraction = (n.cash / n.nav).to_numpy()
    lagged_equity = np.r_[0, 1 - cash_fraction[:-1]]
    for name in CFG["benchmarks"]:
        benchmark = returns[name].to_numpy()
        paired[name] = benchmark
        bt.append(
            dict(
                benchmark=name,
                **metrics(benchmark, (dates[-1] - dates[0]).days),
                total_return=float(np.prod(1 + benchmark) - 1),
                strategy_minus_benchmark_cagr=float(
                    perf["cagr"]
                    - metrics(benchmark, (dates[-1] - dates[0]).days)["cagr"]
                )
            )
        )
        for hurdle in [0, 0.02]:
            rf = (1 + hurdle) ** (1 / 252) - 1
            for lag in [5, 20, 60]:
                a = capm_record(
                    pd.Series(ret[1:] - rf),
                    pd.Series(benchmark[1:] - rf),
                    lags=lag,
                    annualization_days=252,
                    confidence_level=0.95,
                )
                alpha.append(
                    dict(model="CAPM", benchmark=name, annual_hurdle=hurdle, **a)
                )
    for hurdle in [0, 0.02]:
        rf = (1 + hurdle) ** (1 / 252) - 1
        x = np.c_[
            np.ones(len(ret) - 1),
            returns["sh.000300"].to_numpy()[1:] - rf,
            (returns["sh.000852"] - returns["sh.000300"]).to_numpy()[1:],
        ]
        for lag in [5, 20, 60]:
            a = newey_west_ols(ret[1:] - rf, x, lag)
            intercept = float(a["coefficients"][0])
            se = float(a["standard_errors"][0])
            alpha.append(
                dict(
                    model="market_plus_size_proxy",
                    benchmark="CSI300 + CSI1000-minus-CSI300",
                    annual_hurdle=hurdle,
                    newey_west_lags=lag,
                    observations=len(ret) - 1,
                    annualized_alpha_arithmetic=252 * intercept,
                    annualized_alpha_ci_low=252 * (intercept - 1.95996398454 * se),
                    annualized_alpha_ci_high=252 * (intercept + 1.95996398454 * se),
                    alpha_hac_t_stat=intercept / se,
                    beta=float(a["coefficients"][1]),
                    size_beta=float(a["coefficients"][2]),
                    r_squared=a["r_squared"],
                )
            )
    matched = lagged_equity * returns["sh.000905"].to_numpy()
    bt.append(
        dict(
            benchmark="CSI500 exposure_matched_diagnostic",
            **metrics(matched, (dates[-1] - dates[0]).days),
            total_return=float(np.prod(1 + matched) - 1)
        )
    )
    paired["exposure_matched_csi500"] = matched
    paired.to_parquet(P / "paired_daily_returns.parquet", index=False)
    pd.DataFrame(bt).to_csv(P / "benchmark_metrics.csv", index=False)
    pd.DataFrame(alpha).to_csv(P / "alpha_hac.csv", index=False)
    rng = np.random.default_rng(20261202)
    bootstrap = []
    br = returns["sh.000905"].to_numpy()[1:]
    sr = ret[1:]
    for _ in range(2000):
        starts = rng.integers(0, len(sr), size=int(np.ceil(len(sr) / 20)))
        ix = ((starts[:, None] + np.arange(20)) % len(sr)).ravel()[: len(sr)]
        beta = np.linalg.lstsq(np.c_[np.ones(len(sr)), br[ix]], sr[ix], rcond=None)[0]
        bootstrap.append(
            [np.sqrt(252) * sr[ix].mean() / sr[ix].std(ddof=1), 252 * beta[0]]
        )
    limits = np.quantile(bootstrap, [0.025, 0.975], axis=0)
    write_json(
        P / "conditional_intervals.json",
        dict(
            block=20,
            draws=2000,
            seed=20261202,
            sharpe=limits[:, 0].tolist(),
            csi500_alpha=limits[:, 1].tolist(),
            historical_selection_corrected=False,
        ),
    )
    m = pd.read_parquet(P / "market/market.parquet")
    good = (
        m.quote_valid.eq(True)
        & m.trades_valid.eq(True)
        & m.shares.gt(0)
        & m.amount.gt(0)
    )
    vwap = m.amount / m.shares
    bad = good & ((vwap < m.low - 0.010001) | (vwap > m.high + 0.010001))
    fills = pd.read_parquet(path / "fills.parquet")
    fills.trade_date = pd.to_datetime(fills.trade_date)
    m.trade_date = pd.to_datetime(m.trade_date)
    flagged = fills.merge(
        m.loc[bad, ["security_id", "trade_date"]],
        on=["security_id", "trade_date"],
        how="inner",
    )
    m.loc[bad].to_parquet(P / "window_range_flags.parquet", index=False)
    write_json(
        P / "execution_diagnostics.json",
        dict(
            **execution,
            **{k: v for k, v in diagnostics.items() if k != "strategy"},
            window_range_flag_days=int(bad.sum()),
            fills_on_flagged_windows=len(flagged),
            mean_cash_weight=float((n.cash / n.nav).mean()),
            fees=float(n.fees.sum()),
            modeled_slippage=float(n.modeled_slippage.sum()),
            terminal_stale_positions=int(n.stale_positions.iloc[-1]),
            terminal_delisted_positions=int(n.delisted_positions.iloc[-1]),
            annual_hurdle_2pct_sharpe=metrics(ret, (dates[-1] - dates[0]).days, 0.02)[
                "sharpe"
            ]
        ),
    )
    if len(flagged):
        raise ValueError(
            "Held-out fills used VWAP outside the archived bar range; interpretation requires data repair"
        )
    write_json(
        P / "audit.json",
        dict(
            holdout_accessed=True,
            holdout_label_fitting=False,
            one_fixed_recipe=True,
            registered_plan_sha256=digest(P / "registered_plan.json"),
            analysis_source_sha256=digest(Path(__file__)),
            orders=execution["orders"],
            fills=execution["fills"],
            files={
                name: digest(P / name)
                for name in [
                    "period_metrics.csv",
                    "benchmark_metrics.csv",
                    "alpha_hac.csv",
                    "paired_daily_returns.parquet",
                    "conditional_intervals.json",
                    "execution_diagnostics.json",
                    "window_range_flags.parquet",
                ]
            },
        ),
    )
    print("Fixed reserved-period evaluation audited; no held-out retuning", flush=True)


if __name__ == "__main__":
    run()
