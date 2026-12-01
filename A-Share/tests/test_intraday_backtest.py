from dataclasses import replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal

import numpy as np
import pytest
import yaml

from quant_research.close1d_sleeves import SleeveBook
from quant_research.intraday_backtest import (
    CONFIG, AccountMark, Action, Bar, Order, Replay, child_size, load_settings, nav_metrics,
)


D = Decimal
FIRST = date(2023, 8, 25)
NEXT = date(2023, 8, 28)
SH = "sh.600000"
SZ = "sz.000001"


def order(day=FIRST, *, oid="order", code=SH, side="buy", shares=1_000, reference=9.98, limit=None):
    return Order(oid, code, code, side, shares, day - timedelta(days=1), datetime.combine(day, time(14, 49)),
                 datetime.combine(day, time(14, 45)), reference, limit)


def bar(day=FIRST, *, code=SH, shares=8_500, price=10.0, low=9.96, high=10.04):
    return Bar(code, code, datetime.combine(day, time(14, 55)), shares, shares * price,
               low, high, True, True, 9.0, 11.0)


def test_liquidity_partial_fills_then_remaining_executes_next_session():
    replay = Replay(load_settings(slippage="vwap_only"), initial_cash=D("20000"))
    replay.begin(FIRST)
    replay.submit(order())
    fill, = replay.execute([bar()])
    assert fill.shares == 400 and fill.price == D("10")
    assert replay.pending == {"order": 600}
    assert replay.positions == {SH: 400} and replay.available.get(SH, 0) == 0
    assert replay.events[-1].status == "partial"
    assert replay.events[-1].reason == "volume_capacity"
    replay.close({SH: 10})
    replay.begin(NEXT)
    assert replay.available[SH] == 400
    fill, = replay.execute([bar(NEXT, shares=30_000)])
    assert fill.shares == 600 and replay.pending == {}
    assert replay.positions == {SH: 1_000} and replay.events[-1].status == "filled"
    marks = replay.close({SH: 10})
    assert marks.nav == D("19989.90")


def test_partial_sell_retries_and_uses_effective_date_of_each_fill():
    replay = Replay(load_settings(slippage="vwap_only"), initial_cash=D("0"), initial_positions={SH: 1_000})
    replay.begin(FIRST)
    replay.submit(order(side="sell"))
    a, = replay.execute([bar(shares=8_000)])
    assert a.shares == 400 and a.fees.stamp == D("4")
    replay.close({SH: 10})
    replay.begin(NEXT)
    b, = replay.execute([bar(NEXT, shares=20_000)])
    assert b.shares == 600 and b.fees.stamp == D("3")
    assert not replay.positions and not replay.pending
    replay.close({})


@pytest.mark.parametrize(
    ("day", "code", "expected"),
    [
        (date(2020, 1, 2), SH, "2.00"),
        (date(2022, 4, 28), SZ, "2.00"),
        (date(2022, 4, 28), "bj.920001", "2.50"),
        (date(2022, 4, 29), SH, "1.00"),
        (date(2022, 4, 29), "bj.920001", "1.00"),
    ],
)
def test_transfer_fee_effective_day_and_venue(day, code, expected):
    fees = load_settings().fees
    fill = fees.quote(day, code, "buy", D("100000"))
    assert fill.transfer == D(expected)
    assert fill.commission == (D("75.13") if code.startswith("bj.") else D("30.00")) and fill.stamp == 0


@pytest.mark.parametrize(("day", "bps", "commission"), [
    (date(2022, 11, 30), "50.00", "75.13"),
    (date(2022, 12, 1), "25.00", "50.13"),
    (date(2023, 8, 28), "12.50", "37.63"),
])
def test_beijing_handling_changes_are_included_in_commission_once(day, bps, commission):
    f = load_settings().fees.quote(day, "bj.920001", "buy", D("100000"))
    assert f.handling_in_commission == D(bps) and f.regulatory_in_commission == D(2)
    assert f.commission == D(commission)
    assert f.total == f.commission + f.transfer


def test_small_order_fee_and_separate_fixed_reference():
    assert load_settings().fees.quote(NEXT, SH, "buy", D("100")).commission == D("5")
    f = load_settings(fee_mode="fixed_20bp").fees.quote(NEXT, SH, "sell", D("100000"))
    assert f.fixed == D("100") and f.total == f.fixed
    with pytest.raises(ValueError, match="does not cover"):
        load_settings().fees.quote(date(2025, 1, 2), SH, "buy", D("100"))


def test_broker_commission_can_change_by_effective_date(tmp_path):
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["fee_scenarios"]["broker_net_schedule"] = [
        {"start": date(2020, 1, 1), "bps": 3},
        {"start": NEXT, "bps": 2},
    ]
    path = tmp_path / "fees.yaml"
    path.write_text(yaml.safe_dump(cfg))
    fees = load_settings(path).fees
    a, b = (fees.quote(day, SH, "sell", D("100000")) for day in (FIRST, NEXT))
    assert (a.commission, b.commission) == (D("36.87"), D("25.41"))
    assert (a.stamp, b.stamp) == (D("100"), D("50"))
    assert b.total == b.commission + b.stamp + b.transfer


def test_vwap_overflow_charges_incremental_impact_and_obeys_protection():
    settings = load_settings(slippage="vwap_with_impact")
    market = replace(bar(shares=10_000, price=500, low=499, high=501), lower_limit=450, upper_limit=550)
    for limit, shares, price, overflow in [(None, 1_000, "500.24", 500), (500.15, 700, "500.15", 200)]:
        replay = Replay(settings)
        replay.begin(FIRST)
        replay.submit(order(reference=500, limit=limit))
        fill, = replay.execute([market])
        assert (fill.shares, fill.price, fill.overflow_shares) == (shares, D(price), overflow)
        assert fill.impact_bps > 0 and fill.half_spread_bps == 2
        assert replay.cash == replay.initial_cash - fill.notional - fill.fees.total
        assert replay.pending == ({"order": 300} if limit else {})


def test_vwap_overflow_shares_both_budgets_across_orders():
    replay = Replay(load_settings(slippage="vwap_with_impact"))
    replay.begin(FIRST)
    replay.submit(order(oid="a", shares=300))
    replay.submit(order(oid="b", shares=3_000))
    first, second = replay.execute([bar(shares=10_000)])
    assert (first.shares, first.overflow_shares, first.impact_bps) == (300, 0, 0)
    assert (second.shares, second.overflow_shares) == (2_200, 2_000)
    assert replay.pending == {"b": 800}
    assert replay.events[-1].reason == "volume_capacity"


def test_vwap_overflow_reuses_only_filled_sale_proceeds():
    settings = load_settings(slippage="vwap_with_impact")
    replay = Replay(settings, initial_cash=D("0"), initial_positions={SH: 1_000})
    replay.begin(FIRST)
    replay.submit(order(oid="a-buy", code=SZ, shares=1_000))
    replay.submit(order(oid="z-sell", side="sell"))
    sell, buy = replay.execute([bar(shares=3_200), bar(code=SZ, shares=20_000)])
    assert (sell.side, sell.shares, buy.side, buy.shares) == ("sell", 800, "buy", 700)
    assert replay.pending == {"a-buy": 300, "z-sell": 200}
    assert replay.cash == sell.notional - buy.notional - buy.fees.total - sell.fees.total
    assert replay.available.get(SZ, 0) == 0


def test_st_sell_discount_still_requires_an_unlocked_window():
    settings = replace(load_settings(slippage="vwap_only"), st_exit_discount_bps=D("50"))
    replay = Replay(settings, initial_positions={SH: 1_000})
    replay.begin(FIRST)
    replay.submit(order(side="sell"))
    replay.submit(order(oid="other", code=SZ))
    fill, = replay.execute([replace(bar(shares=20_000), is_st=True),
                            replace(bar(code=SZ, shares=20_000), is_st=True)])
    assert (fill.side, fill.shares, fill.price, fill.st_exit_discount_bps) == ("sell", 1_000, D("9.95"), D("50"))
    assert replay.events[-1].reason == "st_no_buy"
    locked = Replay(settings, initial_positions={SH: 1_000})
    locked.begin(FIRST)
    locked.submit(order(side="sell"))
    assert not locked.execute([replace(bar(shares=20_000, price=9.5, low=9.5, high=9.5), lower_limit=9.5, is_st=True)])
    assert locked.pending == {"order": 1_000}
    assert locked.events[-1].reason == "locked_limit"


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_slippage_decomposition_with_actual_vwap(side):
    replay = Replay(load_settings(), initial_positions={SH: 1_000} if side == "sell" else None)
    replay.begin(FIRST)
    replay.submit(order(side=side))
    fill, = replay.execute([bar()])
    sign = 1 if side == "buy" else -1
    assert fill.window_vwap == D("10") and fill.reference_price == D("9.98")
    assert fill.execution_slippage >= 0
    assert fill.market_move + fill.execution_slippage == sign * fill.shares * (fill.price - fill.reference_price)
    assert fill.fees.total > 0


def test_fractional_aggregate_vwap_preserves_cash_and_has_no_added_slippage():
    replay = Replay(load_settings(slippage="vwap_only"))
    replay.begin(FIRST)
    replay.submit(order())
    b = replace(bar(shares=9_000), amount=90001.0)
    fill, = replay.execute([b])
    assert fill.price == D("90001") / 9_000
    assert fill.execution_slippage == 0
    assert replay.cash == replay.initial_cash - fill.notional - fill.fees.total


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (None, "missing_bar"),
        ({"shares": 0, "amount": 0}, "no_trades"),
        ({"shares": 0, "amount": 10}, "invalid_bar"),
        ({"amount": None}, "invalid_bar"),
        ({"halted": True}, "halted"),
        ({"limits_known": False}, "unknown_limits"),
        ({"low": 11.0, "high": 11.0, "amount": 93_500}, "locked_limit"),
        ({"low": 11.01, "high": 11.01, "amount": 93_585}, "bar_outside_limits"),
    ],
)
def test_blocked_execution_retains_order(change, reason):
    replay = Replay(load_settings())
    replay.begin(FIRST)
    replay.submit(order())
    assert not replay.execute([] if change is None else [replace(bar(), **change)])
    event = replay.events[-1]
    assert event.reason == reason and event.remaining == 1_000 and event.filled == 0
    assert replay.pending == {"order": 1_000} and replay.cash == replay.initial_cash


def test_protection_limit_caps_fill_instead_of_clipping_price():
    replay = Replay(load_settings())
    replay.begin(FIRST)
    replay.submit(order(limit=10.01))
    fill, = replay.execute([bar(shares=20_000, price=10.004)])
    assert 0 < fill.shares < 1_000
    assert fill.price <= D("10.01") and replay.pending["order"] == 1_000 - fill.shares
    assert replay.events[-1].reason == "order_limit"


def test_duplicate_bars_cannot_partially_commit_and_order_cannot_look_ahead():
    replay = Replay(load_settings())
    replay.begin(FIRST)
    with pytest.raises(ValueError, match="available before"):
        replay.submit(replace(order(), reference_at=datetime.combine(FIRST, time(14, 55))))
    replay.submit(order())
    with pytest.raises(ValueError, match="duplicate"):
        replay.execute([bar(), bar()])
    assert replay.pending["order"] == 1_000 and not replay.fills
    replay.execute([bar()])
    with pytest.raises(ValueError, match="Exactly one"):
        replay.execute([bar()])


def test_two_orders_share_the_same_volume_and_residual_can_be_cancelled():
    replay = Replay(load_settings(slippage="vwap_only"))
    replay.begin(FIRST)
    replay.submit(order(oid="a", shares=300))
    replay.submit(order(oid="b", shares=500))
    assert [x.shares for x in replay.execute([bar()])] == [300, 100]
    assert replay.pending == {"b": 400}
    replay.close({SH: 10})
    replay.begin(NEXT)
    replay.cancel("b")
    assert replay.pending == {} and replay.events[-1].remaining == 400


def test_same_bar_sale_never_funds_a_buy_and_next_session_may_spend_proceeds():
    replay = Replay(load_settings(slippage="vwap_only"), initial_cash=D("0"), initial_positions={SH: 1_000})
    replay.begin(FIRST)
    replay.submit(order(oid="a-sell", side="sell"))
    replay.submit(order(oid="b-buy", code=SZ, shares=100))
    fills = replay.execute([bar(shares=20_000), bar(code=SZ)])
    assert len(fills) == 1 and fills[0].side == "sell"
    assert replay.events[-1].reason == "cash" and replay.pending == {"b-buy": 100}
    replay.close({})
    replay.begin(NEXT)
    assert replay.execute([bar(NEXT, code=SZ)])[0].shares == 100
    replay.close({SZ: 10})


def test_cash_limited_order_keeps_residual_and_impossible_sell_stays_open():
    replay = Replay(load_settings(slippage="vwap_only"), initial_cash=D("3005.30"))
    replay.begin(FIRST)
    replay.submit(order())
    fill, = replay.execute([bar(shares=20_000)])
    assert fill.shares == 300 and replay.cash >= 0 and replay.events[-1].reason == "cash"
    replay.close({SH: 10})
    replay.begin(NEXT)
    replay.cancel("order")
    replay.submit(order(NEXT, oid="sell", side="sell"))
    sale, = replay.execute([bar(NEXT, shares=30_000)])
    assert sale.shares == 300 and not replay.positions and replay.pending == {"sell": 700}


def test_verified_corporate_action_cancels_stale_quantity_and_forces_new_mark():
    replay = Replay(load_settings(slippage="vwap_only"), initial_positions={SH: 100})
    replay.begin(FIRST)
    replay.submit(order())
    replay.execute([])
    replay.close({SH: 10})
    replay.begin(NEXT, [Action("split", SH, D("5"), 100)])
    assert replay.positions[SH] == 200 and replay.pending == {}
    assert replay.events[-1].reason == "corporate_action"
    replay.execute([])
    with pytest.raises(ValueError, match="No valuation"):
        replay.close({})
    assert replay.close({SH: 5}).nav == replay.initial_cash + D("1005")


def test_venue_lots_and_odd_lot_full_exit():
    assert child_size(SH, "buy", 425, 0) == 400
    assert child_size("sh.688001", "buy", 199, 0) == 0
    assert child_size("sh.688001", "buy", 257, 0) == 257
    assert child_size("bj.920001", "buy", 157, 0) == 157
    assert child_size(SH, "sell", 17, 17) == 17


def test_netted_sleeve_transfer_uses_no_market_volume_and_reconciles_return():
    account = Replay(load_settings(slippage="vwap_only"), initial_cash=D("10000"), initial_positions={SH: 100})
    book = SleeveBook(account.initial_cash, 2)
    book.sleeves[0].positions[SH] = 100
    book.sleeves[0].previous_nav += D("1000")
    account.begin(FIRST)
    desired = [{}, {SH: 100}]
    assert book.net_targets(desired, {SH: D(10)}) == {SH: 100}
    assert account.positions == {SH: 100} and not account.execute([])
    mark = account.close({SH: 11})
    rows = book.close(account, mark, frozenset(), 1, [D(0), D(0)])
    assert [row["pnl"] for row in rows] == [0, 100]
    assert sum(row["end_nav"] for row in rows) == mark.nav
    assert sum(row["account_return_contribution"] for row in rows) == pytest.approx(100/11000)


def test_sleeve_cash_sweep_keeps_external_fees_and_returns_consistent():
    account = Replay(load_settings(slippage="vwap_only"), initial_cash=D("1000"))
    book = SleeveBook(account.initial_cash, 2)
    account.begin(FIRST)
    account.submit(order(shares=100, reference=8))
    fills = account.execute([replace(bar(shares=10_000, price=8, low=8, high=8), lower_limit=7.2)])
    fees = book.book_fills(fills, [{SH: 100}, {}])
    mark = account.close({SH: 8})
    rows = book.close(account, mark, frozenset(), 0, fees)
    assert sum(row["cash_flow"] for row in rows) == 0
    assert rows[0]["cash_flow"] > 300 and rows[0]["pnl"] == -float(fills[0].fees.total)
    assert rows[1]["pnl"] == 0
    assert rows[0]["cash"] == 0 and rows[1]["cash"] == float(account.cash)


def test_large_parent_retains_shared_market_capacity():
    star = "sh.688001"
    settings = replace(load_settings(slippage="vwap_with_impact"), split_parent_orders=True)
    account = Replay(settings)
    account.begin(FIRST)
    account.submit(order(code=star, shares=300_000))
    fill, = account.execute([bar(code=star, shares=1_000_000)])
    assert child_size(star, "buy", 300_000, 0) == 100_000
    assert fill.shares == 250_000
    assert account.pending == {"order": 50_000}


def test_nav_metrics_use_net_daily_nav_and_calendar_elapsed():
    marks = [AccountMark(FIRST, D("100"), D("100"), D("0"), ()),
             AccountMark(NEXT, D("95"), D("95"), D("0"), ()),
             AccountMark(date(2024, 8, 26), D("110"), D("110"), D("0"), ())]
    v = nav_metrics(marks, FIRST, D("100"))
    expected_cagr = 1.1 ** (365.25 / (marks[-1].day - FIRST).days) - 1
    np.testing.assert_allclose(v["cagr"], expected_cagr)
    np.testing.assert_allclose(v["calmar"], expected_cagr / .05)
    assert v["sharpe"] is not None


@pytest.mark.parametrize("cap,expected", [(0.05, 500), (0.01, 100)])
def test_participation_cap_can_be_at_or_below_base_without_overflow(tmp_path, cap, expected):
    config = yaml.safe_load(CONFIG.read_text())
    config['slippage_scenarios']['vwap_with_impact']['max_participation'] = cap
    path = tmp_path/'cap.yaml'
    path.write_text(yaml.safe_dump(config))
    account = Replay(load_settings(path, slippage='vwap_with_impact'))
    account.begin(FIRST)
    account.submit(order(shares=1000))
    fill, = account.execute([bar(shares=10000)])
    assert fill.shares == expected and fill.overflow_shares == 0 and fill.impact_bps == 0
    assert account.pending == {'order': 1000-expected}
