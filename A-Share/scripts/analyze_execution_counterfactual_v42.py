"""Independent accounts/fees/impact audit for the explicit ideal-fill scenarios."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.research_review import checked_file, digest, verify_cached_bundle
from analyze_framework_review_v35 import metrics
from analyze_execution_operations import reference_fees
from fit_rich_factor_study import write_json
from research_execution_counterfactual_v42 import ROOT, P, PARENT, CFG, load


def audit_case(task):
    root, row = task
    path = root / "runs" / row["strategy"]
    mode = row["variant"]
    n = pd.read_parquet(path / "nav.parquet")
    n.trade_date = pd.to_datetime(n.trade_date)
    f = pd.read_parquet(path / "fills.parquet")
    f.trade_date = pd.to_datetime(f.trade_date)
    o = pd.read_parquet(path / "orders.parquet")
    o.trade_date = pd.to_datetime(o.trade_date)
    e = pd.read_parquet(path / "order_events.parquet")
    pos = pd.read_parquet(path / "positions.parquet")
    pos.trade_date = pd.to_datetime(pos.trade_date)
    a = pd.read_parquet(path / "proxy_actions.parquet")
    d = pd.read_parquet(path / "diagnostic_executions.parquet")
    d.trade_date = pd.to_datetime(d.trade_date)
    if not (n.trade_date.max() < pd.Timestamp("2025-01-01") and n.cash.ge(0).all()):
        raise ValueError("Unsafe scope/cash")
    if f.duplicated(["trade_date", "security_id"]).any():
        raise ValueError("Duplicate daily fill")
    np.testing.assert_array_equal(
        o.requested_shares, o.filled_shares + o.remaining_shares
    )
    if not pd.to_datetime(o.signal_date).lt(o.trade_date).all():
        raise ValueError("Future order signal")
    if (
        not pd.to_datetime(o.reference_at)
        .le(o.trade_date + pd.Timedelta(hours=14, minutes=45))
        .all()
    ):
        raise ValueError("Future reference")
    if (
        not pd.to_datetime(o.submitted_at)
        .eq(o.trade_date + pd.Timedelta(hours=14, minutes=49))
        .all()
    ):
        raise ValueError("Wrong order time")
    np.testing.assert_array_equal(
        e.cumulative_filled_shares + e.remaining_shares, e.requested_shares
    )
    terminal = e.groupby("order_id", sort=False).tail(1)
    if not (
        terminal.status.isin(["filled", "expired"]).all()
        and n.pending_shares.eq(0).all()
    ):
        raise ValueError("Unclosed window")
    wanted = f.groupby("order_id").filled_shares.sum()
    np.testing.assert_array_equal(
        e.groupby("order_id").event_filled_shares.sum(),
        wanted.reindex(e.order_id.unique(), fill_value=0).sort_index(),
    )
    stock = (
        pos.groupby("trade_date")
        .market_value.sum()
        .reindex(n.trade_date, fill_value=0)
        .to_numpy()
    )
    np.testing.assert_allclose(n.nav - n.cash, stock, atol=0.011, rtol=0)
    previous = dict(zip(n.trade_date.iloc[1:], n.trade_date.iloc[:-1]))
    inventory = (
        pos.set_index(["trade_date", "security_id"])
        .shares.reindex(
            pd.MultiIndex.from_arrays([f.trade_date.map(previous), f.security_id])
        )
        .fillna(0)
        .to_numpy()
    )
    if not a.empty:
        a.trade_date = pd.to_datetime(a.trade_date)
        inventory = inventory + (
            a.set_index(["trade_date", "security_id"])
            .shares_delta.reindex(
                pd.MultiIndex.from_frame(f[["trade_date", "security_id"]])
            )
            .fillna(0)
            .to_numpy()
        )
    if (
        not f.loc[f.side.eq("sell"), "filled_shares"]
        .le(inventory[f.side.eq("sell")])
        .all()
    ):
        raise ValueError("T+1 sell violation")
    reference_fees(f, inventory)
    if f.loc[f.side.eq("buy"), "session_is_st"].astype(bool).any():
        raise ValueError("ST purchase")
    buys = (
        f.loc[f.side.eq("buy")]
        .assign(cash=lambda x: x.notional + x.fees)
        .groupby("trade_date")
        .cash.sum()
        .reindex(n.trade_date, fill_value=0)
        .to_numpy()
    )
    sells = (
        f.loc[f.side.eq("sell")]
        .assign(cash=lambda x: x.notional - x.fees)
        .groupby("trade_date")
        .cash.sum()
        .reindex(n.trade_date, fill_value=0)
        .to_numpy()
    )
    if not (buys <= n.buying_cash_before_window.to_numpy() + sells + 0.011).all():
        raise ValueError("Unfunded purchase")
    for _, g in f.groupby("trade_date", sort=False):
        side = g.side.eq("buy").to_numpy()
        if (side[:-1] & ~side[1:]).any():
            raise ValueError("Buy before sale")
    joined = f.merge(
        d,
        on=["trade_date", "order_id", "security_id"],
        suffixes=("", "_diagnostic"),
        validate="one_to_one",
    )
    np.testing.assert_array_equal(joined.filled_shares, joined.actual_filled_shares)
    np.testing.assert_allclose(
        joined.window_vwap, joined.base_price, atol=1e-12, rtol=1e-12
    )
    np.testing.assert_array_equal(
        joined.window_market_shares, joined.original_window_shares
    )
    fallback = joined.price_basis.eq("known_order_reference")
    np.testing.assert_allclose(
        joined.loc[fallback, "window_vwap"],
        joined.loc[fallback, "reference_price"],
        atol=1e-12,
        rtol=0,
    )
    if mode == "uncapped_valid" and (
        fallback.any() or joined.original_bar_reason.ne("").any()
    ):
        raise ValueError("Volume-only arm relaxed a price/data guard")
    fee_only = mode == "full_fill_fee_only"
    spread = (
        np.zeros(len(f)) if fee_only else np.maximum(2.0, 50 / f.window_vwap.to_numpy())
    )
    impact = (
        np.zeros(len(f))
        if fee_only
        else (
            10000
            * 0.5
            * (2 / 3)
            * f.historical_daily_volatility.to_numpy()
            * np.sqrt(
                f.filled_shares.to_numpy()
                * f.window_vwap.to_numpy()
                / f.historical_daily_adv.to_numpy()
            )
        )
    )
    base_capacity = np.maximum(1, np.floor(0.05 * f.window_market_shares.to_numpy()))
    overflow = np.maximum(0, f.filled_shares.to_numpy() - base_capacity)
    if not fee_only:
        impact += (
            8
            * (2 / 3)
            * overflow
            * np.sqrt(overflow / base_capacity)
            / f.filled_shares.to_numpy()
        )
    np.testing.assert_array_equal(f.overflow_shares, overflow)
    st = (
        np.zeros(len(f))
        if fee_only
        else np.where(f.side.eq("sell") & f.session_is_st.astype(bool), 50.0, 0.0)
    )
    np.testing.assert_allclose(f.half_spread_bps, spread, atol=1e-10, rtol=1e-12)
    np.testing.assert_allclose(f.market_impact_bps, impact, atol=1e-10, rtol=1e-12)
    np.testing.assert_allclose(f.st_exit_discount_bps, st, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        f.modeled_bps, spread + impact + st, atol=1e-10, rtol=1e-12
    )
    sign = np.where(f.side.eq("buy"), 1, -1)
    theoretical = f.window_vwap.to_numpy() * (
        1 + sign * f.modeled_bps.to_numpy() / 10000
    )
    rounding = sign * (f.fill_price.to_numpy() - theoretical)
    if not (
        (rounding >= -1e-10)
        & (rounding <= 0.010001 / f.filled_shares.to_numpy() + 1e-10)
    ).all():
        raise ValueError("Wrong average-fill rounding")
    ret = n.nav.to_numpy() / np.r_[1e8, n.nav.to_numpy()[:-1]] - 1
    np.testing.assert_allclose(n["return"], ret, atol=1e-14, rtol=0)
    q = n.loc[n.qp_risk_source_date.notna()]
    if not pd.to_datetime(q.qp_risk_source_date).lt(q.trade_date).all():
        raise ValueError("Future optimizer risk")
    np.testing.assert_allclose(
        q.qp_exposure, q.qp_attainable_stock_budget, atol=2e-6, rtol=0
    )
    stat = metrics(ret, (n.trade_date.iloc[-1] - n.trade_date.iloc[0]).days)
    v = f.notional.sum()
    over = f.filled_shares.gt(0.05 * f.window_market_shares)
    summary = dict(
        **row,
        **stat,
        warm_mean_stock_weight=float((1 - n.iloc[20:].cash / n.iloc[20:].nav).mean()),
        mean_cash_weight=float((n.cash / n.nav).mean()),
        annual_gross_turnover=float(n.turnover.mean() * 252),
        costs=float(n.fees.sum() + n.modeled_slippage.sum()),
        modeled_slippage_bps=float(10000 * n.modeled_slippage.sum() / v),
        fees_bps=float(10000 * n.fees.sum() / v),
        orders=len(o),
        fills=len(f),
        fallback_fill_count=int(fallback.sum()),
        fallback_notional_fraction=float(joined.loc[fallback, "notional"].sum() / v),
        fills_above_original_5pct=int(over.sum()),
        over_5pct_notional_fraction=float(f.loc[over, "notional"].sum() / v),
        zero_fill_order_count=int(o.filled_shares.eq(0).sum()),
        zero_fill_reasons=d.loc[d.actual_filled_shares.eq(0)]
        .reason.value_counts()
        .to_dict(),
    )
    return summary


def audit_root(root):
    m = load(root / "runs/manifest.json")
    if (
        m["holdout_accessed"]
        or m["last_mark"] != "2024-12-31"
        or m["strategy_count"] != 6
    ):
        raise ValueError("Unsafe counterfactual scope")
    verify_cached_bundle(root / "runs", m)
    if m["execution_diagnostic"]["synthetic_market_volume_used"]:
        raise ValueError("Synthetic impact volume")
    checked_file(
        ROOT / "scripts/execution_counterfactual_v42.py",
        m["execution_diagnostic"]["adapter_sha256"],
    )
    rows = pd.read_csv(root / "design.csv").to_dict("records")
    with ProcessPoolExecutor(
        max_workers=4, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        result = pd.DataFrame(list(pool.map(audit_case, [(root, row) for row in rows])))
    summary = pd.read_csv(root / "runs/summary.csv").set_index("strategy")
    for r in result.itertuples():
        for k in ["sharpe", "cagr", "calmar", "max_drawdown"]:
            np.testing.assert_allclose(
                getattr(r, k), summary.loc[r.strategy, k], atol=1e-10, rtol=1e-10
            )
    return result


def run():
    for name, sha in load(P / "registered_plan.json")["sources"].items():
        checked_file(ROOT / name, sha)
    pa = load(PARENT / "audit.json")
    for name, sha in pa["files"].items():
        checked_file(PARENT / name, sha)
    frames = []
    for year in CFG["folds"]:
        frame = audit_root(P / f"fold_{year}/backtest")
        frame["fold"] = year
        frames.append(frame)
    static = pd.concat(frames, ignore_index=True)
    continuous = audit_root(P / "continuous/backtest")
    write_json(
        P / "zero_fill_reasons.json",
        dict(
            static=static[["strategy", "fold", "zero_fill_reasons"]].to_dict("records"),
            continuous=continuous[["strategy", "zero_fill_reasons"]].to_dict("records"),
        ),
    )
    static = static.drop(columns="zero_fill_reasons")
    continuous = continuous.drop(columns="zero_fill_reasons")
    static.to_csv(P / "static_results.csv", index=False)
    continuous.to_csv(P / "continuous_results.csv", index=False)
    ref_static = pd.read_csv(PARENT / "static_results.csv").assign(
        variant="strict_reference"
    )
    ref_cont = pd.read_csv(PARENT / "continuous_results.csv").assign(
        variant="strict_reference"
    )
    all_static = pd.concat([ref_static, static], ignore_index=True)
    all_cont = pd.concat([ref_cont, continuous], ignore_index=True)
    all_static.to_csv(P / "all_static_results.csv", index=False)
    all_cont.to_csv(P / "all_continuous_results.csv", index=False)
    pair = []
    for model in CFG["models"]:
        ref = ref_static.loc[ref_static.model.eq(model)].set_index("fold")
        for mode in CFG["variants"]:
            arm = static.loc[
                static.model.eq(model) & static.variant.eq(mode)
            ].set_index("fold")
            delta = arm.sharpe - ref.sharpe
            pair.append(
                dict(
                    model=model,
                    variant=mode,
                    median_delta_sharpe=float(delta.median()),
                    min_delta_sharpe=float(delta.min()),
                    max_delta_sharpe=float(delta.max()),
                    better_folds=int(delta.gt(0).sum()),
                )
            )
    pd.DataFrame(pair).to_csv(P / "paired_folds.csv", index=False)
    if len(static) != 30 or len(continuous) != 6:
        raise ValueError("Incomplete diagnostic matrix")
    files = [
        "static_results.csv",
        "continuous_results.csv",
        "all_static_results.csv",
        "all_continuous_results.csv",
        "paired_folds.csv",
        "zero_fill_reasons.json",
    ]
    write_json(
        P / "audit.json",
        dict(
            holdout_accessed=False,
            new_accounts=36,
            reused_strict_references=12,
            orders=int(static.orders.sum() + continuous.orders.sum()),
            fills=int(static.fills.sum() + continuous.fills.sum()),
            plan_sha256=digest(P / "registered_plan.json"),
            parent_audit_sha256=digest(PARENT / "audit.json"),
            analysis_source_sha256=digest(Path(__file__)),
            files={name: digest(P / name) for name in files},
        ),
    )
    print(
        "All 36 execution diagnostics audited; 12 strict references preserved",
        flush=True,
    )


if __name__ == "__main__":
    run()
