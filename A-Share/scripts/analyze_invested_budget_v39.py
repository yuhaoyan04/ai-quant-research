"""Audit investment priority and actual funding; retain all historical cases."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.research_review import digest, checked_file, verify_cached_bundle
from quant_research.capm_attribution import capm_record, newey_west_ols
from analyze_framework_review_v35 import metrics
from analyze_portfolio_execution_v34 import extra_case
from fit_rich_factor_study import write_json
from research_invested_budget_v39 import P, P37, ROOT, CFG, load
import analyze_execution_operations as operations


def audit_case(task):
    root, row = task
    result = operations.audit_case(
        {**row, "expected_sessions": load(root / "runs/manifest.json")["sessions"]}
    )
    path = root / "runs" / row["strategy"]
    n = pd.read_parquet(path / "nav.parquet")
    n.trade_date = pd.to_datetime(n.trade_date)
    d = extra_case((root, {**row, "allocation": "reference"}))
    q = n.loc[n.qp_risk_source_date.notna()]
    if not (pd.to_datetime(q.qp_risk_source_date) < q.trade_date).all():
        raise ValueError("Future risk input")
    primary = row["variant"] != "cash_reference"
    if primary:
        np.testing.assert_allclose(
            q.qp_exposure, q.qp_attainable_stock_budget, atol=2e-6, rtol=0
        )
        charge = (
            q.qp_buy_cash_factor * q.qp_intended_buy_fraction
            - q.qp_sell_cash_factor * q.qp_intended_sell_fraction
        )
        if not (charge <= q.qp_available_buy_fraction + 2e-6).all():
            raise ValueError("Forecast investment exceeded cash")
        if not (
            q.loc[~q.qp_signal_supported.astype(bool), "qp_intended_buy_fraction"]
            <= 2e-6
        ).all():
            raise ValueError("Unsupported signal initiated buys")
        if not (
            q.qp_exposure
            <= q.qp_desired_stock_budget + q.qp_unavoidable_stock_excess + 2e-6
        ).all():
            raise ValueError("Budget excess without unavoidable inventory")
    else:
        if not (q.qp_intended_buy_fraction <= q.qp_available_buy_fraction + 2e-6).all():
            raise ValueError("Reference forecast cash violation")
    f = pd.read_parquet(path / "fills.parquet")
    f.trade_date = pd.to_datetime(f.trade_date)
    purchase = (
        f.loc[f.side.eq("buy")]
        .assign(value=lambda x: x.notional + x.fees)
        .groupby("trade_date")
        .value.sum()
    )
    sales = (
        f.loc[f.side.eq("sell")]
        .assign(value=lambda x: x.notional - x.fees)
        .groupby("trade_date")
        .value.sum()
    )
    cash = n.buying_cash_before_window.to_numpy()
    if row["variant"] in ["budget_sell_first", "capacity_budget_sell_first"]:
        cash = cash + sales.reindex(n.trade_date, fill_value=0).to_numpy()
        for _, g in f.groupby("trade_date", sort=False):
            side = g.side.eq("buy").to_numpy()
            if (side[:-1] & ~side[1:]).any():
                raise ValueError("Cash reused before actual sales")
    if not (
        purchase.reindex(n.trade_date, fill_value=0).to_numpy() <= cash + 0.011
    ).all():
        raise ValueError("Actual buy exceeded realized funding")
    r = n.nav.to_numpy() / np.r_[1e8, n.nav.to_numpy()[:-1]] - 1
    np.testing.assert_allclose(r, n["return"], atol=1e-14, rtol=0)
    stat = metrics(r, (n.trade_date.iloc[-1] - n.trade_date.iloc[0]).days)
    warm = n.iloc[20:]
    diagnostic = dict(
        mean_cash_weight=float((n.cash / n.nav).mean()),
        warm_mean_stock_weight=float((1 - warm.cash / warm.nav).mean()),
        warm_fraction_stock_below90=float((1 - warm.cash / warm.nav).lt(0.9).mean()),
        mean_target_stock_weight=float(q.qp_exposure.mean()),
        qp_calls=len(q),
        qp_fallbacks=int(q.qp_fallback.sum()),
        max_primal_residual=float(q.qp_primal_residual.max()),
        budget_shortfall_days=(
            int(q.qp_budget_shortfall.gt(1e-6).sum()) if primary else None
        ),
        unsupported_signal_days=(
            int((~q.qp_signal_supported.astype(bool)).sum()) if primary else None
        ),
        mean_holdings=float(n.n_holdings.mean()),
        annual_gross_turnover=float(n.turnover.mean() * 252),
        costs=float(n.fees.sum() + n.modeled_slippage.sum()),
        cash_reasons=(
            q.qp_cash_reason.value_counts().to_dict()
            if primary
            else {"discretionary_cash": len(q)}
        ),
    )
    return {
        **row,
        **stat,
        **{k: v for k, v in d.items() if k != "strategy"},
        **diagnostic,
    }, result


def audit_root(root):
    m = load(root / "runs/manifest.json")
    if m["holdout_accessed"] or m["last_mark"] != "2024-12-31":
        raise ValueError("Unsafe replay scope")
    verify_cached_bundle(root / "runs", m)
    checked_file(root / "allocator.json", m["allocation_adapter"]["bundle_sha256"])
    checked_file(
        ROOT / "src/quant_research/invested_allocation.py",
        m["allocation_adapter"]["invested_adapter_sha256"],
    )
    operations.P, operations.POLICIES, operations.SPREAD_STUDY = (
        root,
        m["portfolios"],
        False,
    )
    rows = pd.read_csv(root / "design.csv").to_dict("records")
    with ProcessPoolExecutor(
        max_workers=8, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        out = list(pool.map(audit_case, [(root, r) for r in rows]))
    results = pd.DataFrame([a for a, _ in out])
    checks = [b for _, b in out]
    for row in results.itertuples():
        expected = (
            pd.read_csv(root / "runs/summary.csv")
            .set_index("strategy")
            .loc[row.strategy]
        )
        for col in ["sharpe", "cagr", "calmar", "max_drawdown"]:
            np.testing.assert_allclose(
                getattr(row, col), expected[col], atol=1e-10, rtol=1e-10
            )
    return results, checks


def verify_reference(root, previous):
    for model in CFG["models"]:
        for name in [
            "nav",
            "positions",
            "orders",
            "fills",
            "sleeves",
            "order_events",
            "proxy_actions",
        ]:
            a = pd.read_parquet(
                root / f"runs/v39_{model}__cash_reference/{name}.parquet"
            )
            b = pd.read_parquet(
                previous / f"runs/v37_{model}__legacy_volume_impact/{name}.parquet"
            )
            cols = [c for c in b if c != "strategy"]
            pd.testing.assert_frame_equal(a[cols], b[cols], check_exact=True)


def run():
    for name, sha in load(P / "registered_plan.json")["sources"].items():
        checked_file(ROOT / name, sha)
    frames = []
    checks = []
    for year in CFG["folds"]:
        root = P / f"fold_{year}/backtest"
        a, c = audit_root(root)
        a["fold"] = year
        frames.append(a)
        checks += c
        verify_reference(root, P37 / f"fold_{year}/backtest")
    static = pd.concat(frames, ignore_index=True)
    static.drop(columns="cash_reasons").to_csv(P / "static_results.csv", index=False)
    continuous, c = audit_root(P / "continuous/backtest")
    checks += c
    verify_reference(P / "continuous/backtest", P37 / "continuous/backtest")
    continuous.drop(columns="cash_reasons").to_csv(
        P / "continuous_results.csv", index=False
    )
    write_json(
        P / "cash_reasons.json",
        dict(
            static=static[["strategy", "fold", "cash_reasons"]].to_dict("records"),
            continuous=continuous[["strategy", "cash_reasons"]].to_dict("records"),
        ),
    )
    pairs = []
    for model in CFG["models"]:
        base = static.loc[
            static.model.eq(model) & static.variant.eq("cash_reference")
        ].set_index("fold")
        for variant in CFG["variants"][1:]:
            new = static.loc[
                static.model.eq(model) & static.variant.eq(variant)
            ].set_index("fold")
            delta = new.sharpe - base.sharpe
            pairs.append(
                dict(
                    model=model,
                    variant=variant,
                    median_sharpe=float(new.sharpe.median()),
                    min_sharpe=float(new.sharpe.min()),
                    max_sharpe=float(new.sharpe.max()),
                    median_delta=float(delta.median()),
                    min_delta=float(delta.min()),
                    max_delta=float(delta.max()),
                    better_folds=int(delta.gt(0).sum()),
                    median_cash=float(new.mean_cash_weight.median()),
                )
            )
    pd.DataFrame(pairs).to_csv(P / "paired_folds.csv", index=False)
    bench = ROOT / "data/a_share_full/benchmark_indices.parquet"
    b = pd.read_parquet(
        bench,
        columns=["trade_date", "instrument_id", "close", "pre_close"],
        filters=[
            ("trade_date", ">=", "2020-01-01"),
            ("trade_date", "<", "2025-01-01"),
            ("instrument_id", "in", ["sh.000300", "sh.000905", "sh.000852"]),
        ],
    )
    b.trade_date = pd.to_datetime(b.trade_date)
    br = b.assign(r=b.close / b.pre_close - 1).pivot(
        index="trade_date", columns="instrument_id", values="r"
    )
    alpha = []
    annual = []
    for row in continuous.itertuples():
        n = pd.read_parquet(P / f"continuous/backtest/runs/{row.strategy}/nav.parquet")
        dates = pd.DatetimeIndex(n.trade_date)
        r = n["return"].to_numpy()
        benchmark = br.reindex(dates)
        if benchmark.isna().any().any():
            raise ValueError("Missing historical benchmark")
        for sid in ["sh.000300", "sh.000905", "sh.000852"]:
            a = capm_record(
                pd.Series(r[1:]),
                pd.Series(benchmark[sid].to_numpy()[1:]),
                lags=20,
                annualization_days=252,
                confidence_level=0.95,
            )
            alpha.append(dict(model=row.model, variant=row.variant, benchmark=sid, **a))
        for year in range(2020, 2025):
            ix = np.flatnonzero(dates.year == year)
            start = dates[max(0, ix[0] - 1)]
            annual.append(
                dict(
                    model=row.model,
                    variant=row.variant,
                    year=year,
                    **metrics(r[ix], (dates[ix[-1]] - start).days),
                    mean_stock=float((1 - n.cash.iloc[ix] / n.nav.iloc[ix]).mean()),
                )
            )
    pd.DataFrame(alpha).to_csv(P / "alpha_hac.csv", index=False)
    pd.DataFrame(annual).to_csv(P / "annual_results.csv", index=False)
    pd.DataFrame(checks).to_csv(P / "execution_audits.csv", index=False)
    if len(static) != 40 or len(continuous) != 8:
        raise ValueError("Incomplete investment repair matrix")
    files = [
        "static_results.csv",
        "continuous_results.csv",
        "paired_folds.csv",
        "alpha_hac.csv",
        "annual_results.csv",
        "execution_audits.csv",
        "cash_reasons.json",
    ]
    write_json(
        P / "audit.json",
        dict(
            holdout_accessed=False,
            static_replays=40,
            continuous_replays=8,
            all_twelve_reference_accounts_seven_ledgers_exact=True,
            orders=sum(c["orders"] for c in checks),
            fills=sum(c["fills"] for c in checks),
            plan_sha256=digest(P / "registered_plan.json"),
            analysis_source_sha256=digest(Path(__file__)),
            files={f: digest(P / f) for f in files},
        ),
    )
    print(
        "All 48 invested-budget cases audited; no reserved-period data used", flush=True
    )


if __name__ == "__main__":
    run()
