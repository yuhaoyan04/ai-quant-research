from concurrent.futures import ProcessPoolExecutor
from datetime import date
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from quant_research.experiment_registry import sha256_file


ROOT = Path(sys.argv[1])
RUNS = tuple(ROOT / value for value in sys.argv[2:]) or (ROOT / "signals", ROOT / "portfolios")
MANIFESTS = {run: json.loads((run / "manifest.json").read_text()) for run in RUNS}
DAY = pd.Timestamp("2025-01-01")
STATE = None


def fees(fills, multiplier):
    d = pd.to_datetime(fills.trade_date)
    later = d.ge("2023-08-28")
    bj = fills.instrument_id.str.startswith("bj.")
    notional = np.rint(fills.notional.to_numpy() * 100).astype(np.int64)

    def cents(millibps):
        return (notional * millibps + 5_000_000) // 10_000_000

    handling = cents(np.where(bj, np.where(later, 1250, np.where(d.ge("2022-12-01"), 2500, 5000)),
                              np.where(later, 341, 487)))
    commission = np.maximum(cents(2313) + handling + cents(200), 500)
    stamp = cents(np.where(fills.side.eq("sell"), np.where(later, 5000, 10000), 0))
    transfer = cents(np.where(d.ge("2022-04-29"), 100, np.where(bj, 250, 200)))
    for col, expected in [("commission", commission), ("stamp_tax", stamp), ("transfer_fee", transfer),
                          ("fees", commission + stamp + transfer)]:
        np.testing.assert_array_equal(np.rint(fills[col].to_numpy() * 100), expected)
    base = fills.window_market_shares // 20
    overflow = (fills.filled_shares - base).clip(lower=0)
    assert fills.overflow_shares.eq(overflow).all()
    np.testing.assert_allclose(fills.half_spread_bps, 2 * multiplier, rtol=0, atol=1e-10)
    np.testing.assert_allclose(fills.market_impact_bps,
                               multiplier * (16/3) * overflow / fills.filled_shares * np.sqrt(overflow / base.clip(lower=1)),
                               rtol=1e-8, atol=1e-9)


def audit(job):
    run, name = job
    rec = MANIFESTS[run]
    policy = rec["portfolios"][name]
    directory = run / name
    for relative, digest in rec["files"].items():
        if relative.startswith(f"{name}/"):
            assert sha256_file(run / relative) == digest
    n = pd.read_parquet(directory / "nav.parquet").set_index("trade_date")
    assert n.index.is_unique and len(n) == rec["sessions"] == 1212
    assert max(n.index) < DAY.date()
    assert n.cash.ge(0).all()
    p = pd.read_parquet(directory / "positions.parquet",
                        columns=["trade_date", "shares", "market_value", "delisted"])
    assert p.shares.gt(0).all() and p.loc[p.delisted, "market_value"].eq(0).all()
    np.testing.assert_allclose(n.nav - n.cash, p.groupby("trade_date").market_value.sum().reindex(n.index).fillna(0),
                               rtol=0, atol=.011)
    a = pd.read_parquet(directory / "sleeves.parquet")
    assert len(a) == len(n) * policy["sleeves"] and a.cash.ge(0).all()
    np.testing.assert_allclose(a.end_nav - a.start_nav - a.cash_flow, a.pnl, rtol=0, atol=.001)
    b = a.groupby("trade_date")[["end_nav", "start_nav", "cash", "cash_flow", "fees", "account_return_contribution"]].sum()
    for actual, expected in [(b.end_nav, n.nav), (b.start_nav, n.nav.shift(fill_value=100_000_000)),
                             (b.cash, n.cash), (b.cash_flow, 0), (b.fees, n.fees)]:
        np.testing.assert_allclose(actual, expected, rtol=0, atol=.001)
    np.testing.assert_allclose(b.account_return_contribution, n["return"], rtol=0, atol=1e-12)
    turn = a[a.refreshed]
    assert turn.trade_date.tolist() == n[n.portfolio_refresh].index.tolist()
    np.testing.assert_array_equal(turn.sleeve, np.arange(len(turn)) % policy["sleeves"])
    o = pd.read_parquet(directory / "orders.parquet")
    assert not o.duplicated(["trade_date", "security_id"]).any()
    assert o.requested_shares.eq(o.filled_shares + o.remaining_shares).all()
    assert o.loc[o.reason.eq("locked_limit"), "filled_shares"].eq(0).all()
    buys = o.side.eq("buy")
    assert o.loc[buys, "trade_date"].isin(n[n.portfolio_refresh].index).all()
    assert (o.loc[buys, "signal_date"] < o.loc[buys, "trade_date"]).all()
    assert n["requested_shares"].sum() == o["requested_shares"].sum()
    f = pd.read_parquet(directory / "fills.parquet")
    assert n["filled_shares"].sum() == f.filled_shares.sum()
    assert f.filled_shares.le(f.window_market_shares * (policy.get("max_participation") or .25)).all()
    assert not f.duplicated(["trade_date", "security_id"]).any()
    match = STATE.index.get_indexer(pd.MultiIndex.from_frame(f[["trade_date", "security_id"]]))
    assert (match >= 0).all()
    s = STATE.iloc[match].reset_index(drop=True)
    bought = f.side.eq("buy").to_numpy()
    assert s.loc[bought, ["pretrade_is_st", "session_is_st"]].eq(0).all().all()
    assert s.loc[bought, "listing_status"].eq("no_known_restriction").all()
    assert not s.listing_status.eq("delisted").any() and not s.session_trade_status.eq(0).any()
    fees(f, policy.get("slippage_multiplier", 1))
    return len(f)


def main():
    global STATE
    total, fills = 0, 0
    for run in RUNS:
        m = MANIFESTS[run]
        assert not m["holdout_accessed"] and m["last_mark"] == "2024-12-31"
        assert m["minimum_listing_age_days"] == 30
        assert all(p["initial_cash_cny"] == 100_000_000 and p["sleeves"] == 5 for p in m["portfolios"].values())
        for fn, digest in m["files"].items():
            if "/" not in fn:
                assert sha256_file(run / fn) == digest
        cols = ["trade_date", "security_id", "pretrade_is_st", "session_is_st", "listing_status", "session_trade_status"]
        STATE = pd.read_parquet(run / "security_status.parquet", columns=cols).set_index(["trade_date", "security_id"])
        assert STATE.index.is_unique
        with ProcessPoolExecutor(max_workers=16, mp_context=multiprocessing.get_context("fork")) as pool:
            fills += sum(pool.map(audit, [(run, name) for name in m["portfolios"]]))
        total += len(m["portfolios"])
        print(f"{run.name} verified", flush=True)
    report = {"runs": total, "fills_checked": fills, "holdout_accessed": False,
              "ledger_checks": ["nav", "cash", "positions", "sleeves", "orders", "point_in_time_status",
                                "historical_commission_stamp_transfer", "participation", "impact"]}
    report["phase_manifests"] = {str(run): sha256_file(run / "manifest.json") for run in RUNS}
    report["runner_sha256"] = sha256_file(Path(__file__))
    (ROOT / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
