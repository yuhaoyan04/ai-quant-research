"""Audit execution semantics, legacy replay invariance, and all model comparisons."""

from concurrent.futures import ProcessPoolExecutor
import json
import argparse
import multiprocessing
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.intraday_backtest import split_parent_quantity
import run_close5d_liquidity as footprint
from run_execution_operations import CONFIG

P = None
POLICIES = None
SPREAD_STUDY = False


def reference_fees(f, inventory):
    dates = pd.to_datetime(f.trade_date)
    later = dates.ge("2023-08-28").to_numpy()
    bj = f.instrument_id.str.startswith("bj.").to_numpy()
    handling = np.where(
        bj,
        np.where(later, 1250, np.where(dates.ge("2022-12-01"), 2500, 5000)),
        np.where(later, 341, 487),
    )
    stamp = np.where(f.side.eq("sell"), np.where(later, 5000, 10000), 0)
    transfer = np.where(dates.ge("2022-04-29"), 100, np.where(bj, 250, 200))
    notional = np.rint(f.notional.to_numpy() * 100).astype(np.int64)
    expected = np.zeros((len(f), 3), dtype=np.int64)
    for i, (n, h, s, t) in enumerate(zip(notional, handling, stamp, transfer)):
        children = int(f.fee_child_count.iloc[i])
        amounts = [int(n)]
        if children > 1:
            q = int(f.filled_shares.iloc[i])
            sizes = split_parent_quantity(
                f.instrument_id.iloc[i],
                q,
                closing=f.side.iloc[i] == "sell" and q == inventory[i],
            )
            assert len(sizes) == children
            pieces = [divmod(int(n) * x, q) for x in sizes]
            amounts = [x[0] for x in pieces]
            for j in sorted(range(len(sizes)), key=lambda j: (-pieces[j][1], j))[
                : int(n) - sum(amounts)
            ]:
                amounts[j] += 1
        for a in amounts:
            cents = lambda rate: (a * int(rate) + 5000000) // 10000000
            expected[i] += [
                max(500, cents(2313) + cents(h) + cents(200)),
                cents(s),
                cents(t),
            ]
    for j, col in enumerate(["commission", "stamp_tax", "transfer_fee"]):
        np.testing.assert_array_equal(np.rint(f[col] * 100), expected[:, j])
    np.testing.assert_array_equal(np.rint(f.fees * 100), expected.sum(1))


def audit_case(row):
    case = row["strategy"]
    path = P / "runs" / case
    policy = POLICIES[case]
    n = pd.read_parquet(path / "nav.parquet")
    f = pd.read_parquet(path / "fills.parquet")
    o = pd.read_parquet(path / "orders.parquet")
    events = pd.read_parquet(path / "order_events.parquet")
    assert len(n) == row.get("expected_sessions", 1212) and pd.to_datetime(n.trade_date).max() < pd.Timestamp(
        row.get("evaluation_end_exclusive", "2025-01-01")
    )
    assert (
        n.cash.ge(0).all()
        and (o.requested_shares == o.filled_shares + o.remaining_shares).all()
    )
    assert not f.duplicated(["trade_date", "security_id"]).any()
    assert f.filled_shares.le(0.05 * f.window_market_shares).all()
    positions = pd.read_parquet(
        path / "positions.parquet",
        columns=["trade_date", "security_id", "shares", "market_value"],
    )
    stock_value = (
        positions.groupby("trade_date")
        .market_value.sum()
        .reindex(n.trade_date, fill_value=0)
        .to_numpy()
    )
    np.testing.assert_allclose(n.nav - n.cash, stock_value, atol=0.011, rtol=0)
    previous = dict(zip(n.trade_date.iloc[1:], n.trade_date.iloc[:-1]))
    inventory = (
        positions.set_index(["trade_date", "security_id"])
        .shares.reindex(
            pd.MultiIndex.from_arrays([f.trade_date.map(previous), f.security_id])
        )
        .fillna(0)
        .to_numpy()
    )
    actions = pd.read_parquet(path / "proxy_actions.parquet")
    if not actions.empty:
        changes = (
            actions.set_index(["trade_date", "security_id"])
            .shares_delta.reindex(
                pd.MultiIndex.from_frame(f[["trade_date", "security_id"]])
            )
            .fillna(0)
            .to_numpy()
        )
        inventory = inventory + changes
    reference_fees(f, inventory)
    expected_spread = np.maximum(
        2.0,
        float(policy.get("half_spread_tick_floor", 0)) * 100 / f.window_vwap.to_numpy(),
    )
    np.testing.assert_allclose(
        f.half_spread_bps, expected_spread, rtol=1e-12, atol=1e-10
    )
    np.testing.assert_allclose(
        f.modeled_bps,
        f.half_spread_bps + f.market_impact_bps + f.st_exit_discount_bps,
        atol=1e-10,
    )
    assert f.overflow_shares.eq(0).all()
    # These cases retain the five-percent capacity ceiling and at most one fill
    # per security/day. Independently integrate the continuous participation cost.
    continuous = float(policy.get("smooth_impact_bps", 0)) * (2 / 3) * np.sqrt(
        f.filled_shares.to_numpy() / f.window_market_shares.to_numpy()
    )
    if policy.get("volatility_impact_coefficient", 0):
        assert f.historical_daily_volatility.gt(0).all() and f.historical_daily_adv.gt(0).all()
        continuous += (10000 * float(policy["volatility_impact_coefficient"]) * (2 / 3)
                       * f.historical_daily_volatility.to_numpy()
                       * np.sqrt(f.filled_shares.to_numpy() * f.window_vwap.to_numpy() / f.historical_daily_adv.to_numpy()))
    np.testing.assert_allclose(f.market_impact_bps, continuous, atol=1e-10, rtol=1e-12)
    assert (
        (events.cumulative_filled_shares + events.remaining_shares)
        .eq(events.requested_shares)
        .all()
    )
    actual = events.groupby("order_id").event_filled_shares.sum()
    wanted = (
        f.groupby("order_id").filled_shares.sum().reindex(actual.index, fill_value=0)
    )
    np.testing.assert_array_equal(actual, wanted)
    terminal = events.groupby("order_id", sort=False).tail(1)
    if policy.get("expire_window_orders"):
        assert n.pending_shares.eq(0).all()
        assert terminal.status.isin(["filled", "expired"]).all()
        np.testing.assert_array_equal(n.unfilled_window_shares, n.expired_shares)
    buy = (
        f.loc[f.side.eq("buy")]
        .assign(spent=lambda x: x.notional + x.fees)
        .groupby("trade_date")
        .spent.sum()
        .reindex(n.trade_date, fill_value=0)
    )
    if policy.get("execution_cash_mode") == "window_start":
        assert (buy.to_numpy() <= n.buying_cash_before_window.to_numpy() + 0.011).all()
    assert (
        pd.to_datetime(o.reference_at)
        .le(pd.to_datetime(o.trade_date) + pd.Timedelta(hours=14, minutes=45))
        .all()
    )
    assert (
        pd.to_datetime(o.submitted_at)
        .eq(pd.to_datetime(o.trade_date) + pd.Timedelta(hours=14, minutes=49))
        .all()
    )
    # Check the average-price rounding bound independently of the engine formula.
    sign = np.where(f.side.eq("buy"), 1, -1)
    theory = f.window_vwap.to_numpy() * (1 + sign * f.modeled_bps.to_numpy() / 10000)
    rounding = sign * (f.fill_price.to_numpy() - theory)
    assert (rounding >= -1e-10).all()
    bound = (
        0.010001 / f.filled_shares.to_numpy()
        if policy.get("average_fill_price")
        else 0.01000001
    )
    assert (rounding <= bound + 1e-10).all()
    if row["variant"] == "legacy" or (SPREAD_STUDY and row["variant"] == "operational"):
        old = (
            ROOT
            / "data/processed/a_share_framework_transfer_repaired_v24/factorial"
            / f'rankx_transfer_{row["model"]}_defensive_vwap5d__d1b1w1m1'
        )
        if SPREAD_STUDY:
            old = (
                ROOT
                / "data/processed/a_share_execution_operations_v25/runs"
                / f'rankx_operational_{row["model"]}__operational'
            )
        for name in ["nav", "positions", "orders", "fills", "sleeves"]:
            left = pd.read_parquet(old / f"{name}.parquet")
            right = pd.read_parquet(path / f"{name}.parquet")
            columns = [c for c in left.columns if c in right and c != "strategy"]
            pd.testing.assert_frame_equal(
                left[columns], right[columns], check_exact=True
            )
    return dict(
        strategy=case,
        orders=len(o),
        fills=len(f),
        lifecycle_events=len(events),
        child_fee_fills=int(f.fee_child_count.gt(1).sum()),
        expired_orders=int(terminal.status.eq("expired").sum()),
    )


def run():
    global P, POLICIES, SPREAD_STUDY
    cfg = yaml.safe_load(CONFIG.read_text())
    P = ROOT / cfg["output"]
    m = json.loads((P / "runs/manifest.json").read_text())
    protocol = json.loads((P / "protocol.json").read_text())
    assert (
        protocol["config_sha256"] == sha256_file(CONFIG)
        and not m["holdout_accessed"]
        and m["last_mark"] == "2024-12-31"
    )
    for name, digest in m["files"].items():
        assert sha256_file(P / "runs" / name) == digest
    design = pd.read_csv(P / "design.csv")
    POLICIES = m["portfolios"]
    assert len(design) == 9 * len(cfg["variants"])
    SPREAD_STUDY = "legacy" not in cfg["variants"]
    with ProcessPoolExecutor(
        max_workers=8, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        checks = list(pool.map(audit_case, design.to_dict("records")))
    pd.DataFrame(checks).to_csv(P / "case_audits.csv", index=False)
    footprint.DAILY = ROOT / cfg["daily"]
    footprint.LIQUIDITY = footprint.daily_liquidity()
    with ProcessPoolExecutor(
        max_workers=8, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        pieces = list(
            pool.map(footprint.footprint, [(P, "runs", n) for n in design.strategy])
        )
    fp = pd.DataFrame([a for a, b in pieces]).drop(columns="phase")
    daily = pd.DataFrame({a["strategy"]: b for a, b in pieces})
    comparison = (
        pd.read_csv(P / "runs/summary.csv")
        .merge(design, on="strategy", validate="one_to_one")
        .merge(fp, on="strategy", validate="one_to_one")
    )
    comparison.to_csv(P / "comparison.csv", index=False)
    daily.to_parquet(P / "daily_returns.parquet")
    pairs = []
    for model, group in comparison.groupby("model", sort=False):
        base = group.set_index("variant").loc[
            "operational" if SPREAD_STUDY else "legacy"
        ]
        for r in group.itertuples():
            pairs.append(
                dict(
                    model=model,
                    variant=r.variant,
                    sharpe=r.sharpe,
                    cagr=r.cagr,
                    max_drawdown=r.max_drawdown,
                    delta_sharpe=r.sharpe - base.sharpe,
                    delta_cagr=r.cagr - base.cagr,
                    annual_turnover=r.annual_gross_turnover,
                    mean_cash=r.mean_cash_weight,
                    fill_fraction=r.share_fill_fraction,
                )
            )
    pd.DataFrame(pairs).to_csv(P / "paired_effects.csv", index=False)
    # A fixed existing stock head is used for cost and path explanations, not the best new case.
    records = []
    for variant in cfg["variants"]:
        name = f"rankx_operational_xgboost__{variant}"
        f = pd.read_parquet(P / "runs" / name / "fills.parquet")
        excess = (
            np.where(f.side.eq("buy"), 1, -1)
            * (f.fill_price / f.window_vwap - 1)
            * 10000
            - f.modeled_bps
        )
        f = f.assign(
            rounding_excess_bps=excess,
            bucket=pd.cut(
                f.window_vwap,
                [0, 3, 5, 10, 20, 50, np.inf],
                right=False,
                labels=["<3", "3-5", "5-10", "10-20", "20-50", "50+"],
            ),
        )
        for bucket, g in f.groupby("bucket", observed=True):
            records.append(
                dict(
                    variant=variant,
                    price_bucket=str(bucket),
                    fills=len(g),
                    notional=g.notional.sum(),
                    weighted_rounding_excess_bps=np.average(
                        g.rounding_excess_bps, weights=g.notional
                    ),
                )
            )
    pd.DataFrame(records).to_csv(P / "rounding_cost.csv", index=False)
    name = "rankx_operational_xgboost__" + cfg["recommended_default"]
    orders = pd.read_parquet(P / "runs" / name / "orders.parquet")
    events = pd.read_parquet(P / "runs" / name / "order_events.parquet")
    sample = orders.loc[
        orders.side.eq("buy")
        & orders.filled_shares.gt(0)
        & orders.remaining_shares.gt(0)
    ].iloc[0]
    trace = events.loc[events.order_id.eq(sample.order_id)]
    trace.to_csv(P / "partial_order_example.csv", index=False)
    receipt = {
        "cases": len(design),
        "models": 9,
        "sessions": 1212,
        "orders": sum(x["orders"] for x in checks),
        "fills": sum(x["fills"] for x in checks),
        "lifecycle_events": sum(x["lifecycle_events"] for x in checks),
        "legacy_control_cases_verified_exactly": 0 if SPREAD_STUDY else 9,
        "prior_version_control_cases_verified_exactly": 9,
        "checks": [
            "all_five_legacy_ledgers_unchanged",
            "historical_fees",
            "child_fee_minima",
            "window_cash_budget",
            "price_rounding_bound",
            "partial_order_lifecycle",
            "capacity",
            "reference_and_order_clocks",
        ],
        "holdout_used": False,
        "manifest_sha256": sha256_file(P / "runs/manifest.json"),
        "config_sha256": sha256_file(CONFIG),
        "runner_sha256": sha256_file(Path(__file__)),
    }
    (P / "audit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        comparison.pivot(index="model", columns="variant", values="sharpe").to_string(),
        flush=True,
    )
    print(receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    CONFIG = parser.parse_args().config.resolve()
    run()
