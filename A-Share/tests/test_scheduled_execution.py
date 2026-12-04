from dataclasses import replace
from datetime import datetime, time
from decimal import Decimal as D
import numpy as np
import pandas as pd
import pytest
from quant_research.execution_timeline import HoldingTimeline, scheduled_returns
from quant_research.scheduled_long_replay import (
    ScheduledLongReplay,
    Signal,
    SessionQuote,
    Entitlement,
)
from quant_research.intraday_backtest import load_settings, Bar

SID = "sh.600000"
DAYS = pd.bdate_range("2024-01-02", periods=15)


def test_small_exit_notional_cannot_overdraw_cash_to_pay_minimum_commission():
    s = settings()

    def zeros(schedule):
        return tuple((date, D(0)) for date, rate in schedule)

    fee = replace(
        s.fees,
        fixed_round_trip_bps=None,
        commission_min=D(5),
        broker_net_bps=D(0),
        regulatory_bps=D(0),
        handling={v: zeros(a) for v, a in s.fees.handling.items()},
        transfer={v: zeros(a) for v, a in s.fees.transfer.items()},
        stamp_sell=zeros(s.fees.stamp_sell),
    )
    s = replace(s, fees=fee)
    e = ScheduledLongReplay(DAYS, s, capital=1005, horizon=1, mode="open")
    e.step(0, {SID: quote(0)})
    e.step(1, {SID: quote(1)}, signal(0, 1))
    assert e.cash[0] == 0
    e.step(2, {SID: quote(2, opening=0.02, closing=0.02)})
    assert e.cash[0] == 0 and e.cohorts[0][0].positions[SID] == 100
    assert e.orders[-1]["filled"] == 0 and e.bridges[-1]["overdue_positions"] == 1


def test_capital_is_positive_and_split_without_losing_cents():
    with pytest.raises(ValueError):
        ScheduledLongReplay(DAYS, settings(), capital=0)
    e = ScheduledLongReplay(DAYS, settings(), capital=100000.03)
    assert sum(e.cash) == D("100000.03")
    with pytest.raises(ValueError):
        ScheduledLongReplay([], settings())


def settings(cost=False):
    s = load_settings(slippage="vwap_only", fee_mode="fixed_20bp")
    fees = replace(s.fees, fixed_round_trip_bps=D(20 if cost else 0))
    return replace(s, fees=fees, participation=D(".05"), average_fill_price=True)


def quote(i, opening=10, closing=10, price=None, volume=1000000, kind="auction", **kw):
    price = opening if price is None else price
    end = time(14, 55) if kind == "tail" else time(9, 25)
    bar = Bar(
        SID,
        SID,
        datetime.combine(DAYS[i].date(), end),
        volume,
        price * volume,
        price - 0.01,
        price + 0.01,
        True,
        True,
        None,
        None,
        False,
        False,
        0.02,
        1e8,
    )
    return SessionQuote(
        opening, closing, bar, kind, datetime.combine(DAYS[i].date(), time(9)), **kw
    )


def signal(t, weight=0.9, ref=10):
    return Signal(t, {SID: weight}, {SID: ref})


@pytest.mark.parametrize("h", [1, 5])
def test_calendar_label_endpoints_and_maturity(h):
    f = pd.DataFrame(
        dict(
            security_id=[SID] * 15,
            trade_date=DAYS,
            open=np.arange(10, 25, dtype=float),
            close=np.arange(20, 35, dtype=float),
            vwap=np.arange(30, 45, dtype=float),
            official_close=np.arange(21, 36, dtype=float),
            segment=0,
            observed_trade=True,
        )
    )
    r = scheduled_returns(f, DAYS)
    assert HoldingTimeline(0, h).exit == h + 1
    assert r.loc[0, f"exit{h}d_date"] == DAYS[h + 1]
    assert r.loc[0, f"label{h}d_known_date"] == DAYS[h + 2]
    assert r.loc[0, f"open{h}d"] == pytest.approx((11 + h) / 11 - 1)
    assert r.loc[0, f"close{h}d"] == pytest.approx((21 + h) / 21 - 1)
    assert r.loc[0, f"vwap{h}d"] == pytest.approx((31 + h) / 31 - 1)
    # Calendar positions cross weekends; they are not security-observation offsets.
    missing = scheduled_returns(f.loc[~f.trade_date.eq(DAYS[1])], DAYS)
    assert np.isnan(missing.loc[0, f"open{h}d"])


def test_segment_break_missing_endpoint_and_reserved_period():
    f = pd.DataFrame(
        dict(
            security_id=[SID] * 15,
            trade_date=DAYS,
            open=10.0,
            close=10.0,
            vwap=10.0,
            official_close=10.0,
            segment=0,
            observed_trade=True,
        )
    )
    f.loc[6, "segment"] = 1
    assert np.isnan(scheduled_returns(f, DAYS).loc[0, "open5d"])
    f.loc[6, "segment"] = 0
    f.loc[1, "vwap"] = np.nan
    assert np.isnan(scheduled_returns(f, DAYS).loc[0, "vwap5d"])
    assert scheduled_returns(f, DAYS).loc[0, "open5d"] == 0
    f.loc[14, "trade_date"] = pd.Timestamp("2025-01-02")
    with pytest.raises(ValueError, match="Reserved"):
        scheduled_returns(f, DAYS)


@pytest.mark.parametrize("mode,kind", [("open", "auction"), ("tail", "tail")])
def test_no_signal_day_holdings_and_exit_at_t_plus_six(mode, kind):
    e = ScheduledLongReplay(DAYS, settings(), capital=100000, horizon=5, mode=mode)
    for i in range(7):
        e.step(i, {SID: quote(i, kind=kind)}, signal(0) if i == 1 else None)
        assert not e.fills if i == 0 else True
    assert [f["side"] for f in e.fills] == ["buy", "sell"]
    assert [f["trade_date"] for f in e.fills] == [DAYS[1].date(), DAYS[6].date()]
    assert not any(c.positions for cs in e.cohorts for c in cs)


def test_opening_pnl_uses_old_inventory_then_new_inventory_and_initial_cash():
    e = ScheduledLongReplay(
        DAYS,
        settings(),
        capital=100000,
        horizon=1,
        mode="open",
        reuse_auction_sell_cash=True,
    )
    e.step(0, {SID: quote(0)})
    r = e.step(
        1, {SID: quote(1, opening=11, closing=12)}, signal(0, weight=0.9, ref=10)
    )
    q = e.fills[0]["filled"]
    assert r["overnight_pnl"] == 0  # no holdings before the first auction
    assert r["after_execution_pnl"] == pytest.approx(q * (12 - 11))
    assert r["nav"] == pytest.approx(100000 + q)
    # Exit at the next opening, then no position earns its open-to-close move.
    r = e.step(2, {SID: quote(2, opening=13, closing=20)})
    assert r["overnight_pnl"] == pytest.approx(q * (13 - 12))
    assert r["after_execution_pnl"] == 0
    assert r["before_execution_pnl"] == 0


def test_tail_purchase_includes_fill_to_same_day_close_pnl():
    e = ScheduledLongReplay(DAYS, settings(), capital=100000, horizon=5, mode="tail")
    e.step(0, {SID: quote(0, kind="tail")})
    r = e.step(
        1, {SID: quote(1, opening=10, closing=12, price=11, kind="tail")}, signal(0)
    )
    q = e.fills[0]["filled"]
    assert r["overnight_pnl"] == 0 and r["before_execution_pnl"] == 0
    assert r["after_execution_pnl"] == pytest.approx(q)


def test_five_minute_first_bar_is_not_an_opening_auction():
    e = ScheduledLongReplay(DAYS, settings(), capital=100000, horizon=5, mode="open")
    e.step(0, {SID: quote(0)})
    e.step(1, {SID: quote(1, kind="tail")}, signal(0))
    assert not e.fills and e.orders[-1]["reason"] == "missing_auction"


def test_open_proxy_is_an_explicit_different_assumption():
    for mode, expected in [("open", False), ("open_proxy", True)]:
        e = ScheduledLongReplay(DAYS, settings(), capital=100000, horizon=1, mode=mode)
        e.step(0, {SID: quote(0, kind="open_proxy")})
        e.step(1, {SID: quote(1, kind="open_proxy")}, signal(0))
        assert bool(e.fills) == expected


def test_partial_entry_expiry_and_blocked_exit_retry_do_not_extend_horizon():
    e = ScheduledLongReplay(DAYS, settings(), capital=100000, horizon=5, mode="tail")
    for i in range(8):
        q = quote(i, kind="tail", volume=10000, no_sell=(i == 6))
        e.step(i, {SID: q}, signal(0) if i == 1 else None)
    assert e.fills[0]["filled"] == 500
    assert len([f for f in e.fills if f["side"] == "buy"]) == 1
    assert e.fills[-1]["trade_date"] == DAYS[7].date()
    assert e.fills[-1]["expiry_session"] == 6
    assert e.bridges[6]["overdue_positions"] == 1


def test_cash_fees_and_shared_capacity_reconcile():
    e = ScheduledLongReplay(
        DAYS,
        settings(True),
        capital=100000,
        horizon=5,
        mode="tail",
        entry_retry_sessions=5,
    )
    for i in range(5):
        e.step(
            i, {SID: quote(i, kind="tail", volume=10000)}, signal(i - 1) if i else None
        )
    byday = pd.DataFrame(e.fills).groupby("trade_date").filled.sum()
    assert (byday <= 500).all()  # not 5% independently in every sleeve
    for r in e.bridges:
        assert sum(
            r[k]
            for k in [
                "overnight_pnl",
                "before_execution_pnl",
                "execution_pnl",
                "after_execution_pnl",
            ]
        ) == pytest.approx(r["nav"] - r["previous_nav"])
    assert float(sum(e.cash)) >= 0
    assert e.bridges[-1]["nav"] < 100000  # flat prices and explicit costs


def test_historical_stamp_duty_is_charged_on_actual_sell_date():
    s = load_settings(slippage="vwap_only")
    for day, expected in [("2023-08-25", D("100.00")), ("2023-08-28", D("50.00"))]:
        assert (
            s.fees.quote(pd.Timestamp(day).date(), SID, "sell", D(100000)).stamp
            == expected
        )


def test_future_factor_and_future_state_are_not_allowed():
    e = ScheduledLongReplay(DAYS, settings(), capital=100000, horizon=1, mode="open")
    e.step(0, {SID: quote(0)})
    with pytest.raises(ValueError, match="preceding"):
        e.step(1, {SID: quote(1)}, signal(1))
    q = replace(quote(1), state_asof=datetime.combine(DAYS[1].date(), time(15)))
    e.step(1, {SID: q}, signal(0))
    assert not e.fills
    assert e.orders[-1]["reason"] == "future_state"


def test_verified_cash_dividend_is_not_inferred_from_opening_drop():
    e = ScheduledLongReplay(DAYS, settings(), capital=100000, horizon=5, mode="open")
    e.step(0, {SID: quote(0)})
    e.step(1, {SID: quote(1)}, signal(0))
    q = e.fills[0]["filled"]
    r = e.step(
        2,
        {SID: quote(2, opening=9, closing=9)},
        actions=[
            Entitlement(
                "cash1",
                SID,
                True,
                D(1),
                payment_session=4,
                known_at=DAYS[1].to_pydatetime(),
            )
        ],
    )
    assert r["overnight_pnl"] == 0 and r["receivables"] == q
    e.step(3, {SID: quote(3, opening=9, closing=9)})
    paid = e.step(4, {SID: quote(4, opening=9, closing=9)})
    assert paid["receivables"] == 0 and paid["return_"] == 0
    with pytest.raises(ValueError, match="Verified"):
        e.step(5, {SID: quote(5)}, actions=[Entitlement("cash1", SID, True)])


def test_unverified_drop_does_not_generate_stock_or_cash():
    e = ScheduledLongReplay(DAYS, settings(), capital=100000, horizon=5, mode="open")
    e.step(0, {SID: quote(0)})
    e.step(1, {SID: quote(1)}, signal(0))
    q = e.fills[0]["filled"]
    r = e.step(2, {SID: quote(2, opening=8, closing=8)})
    assert r["overnight_pnl"] == pytest.approx(-2 * q) and r["receivables"] == 0


def test_total_return_is_nav_weighted_not_average_of_sleeve_percentages():
    e = ScheduledLongReplay(DAYS, settings(), capital=100000, horizon=5, mode="open")
    for i in range(4):
        e.step(
            i,
            {SID: quote(i, opening=10 + i, closing=11 + i)},
            signal(i - 1, 0.9, 10 + i - 1) if i else None,
        )
    sl = pd.DataFrame(e.sleeves)
    day = sl.loc[sl.trade_date.eq(DAYS[3])]
    expected = (day.nav.sum() - day.previous_nav.sum()) / day.previous_nav.sum()
    assert e.bridges[-1]["return_"] == pytest.approx(expected)


def test_verified_split_and_stock_level_cash_dividend_bridge():
    e = ScheduledLongReplay(DAYS, settings(), capital=100000, horizon=5, mode="open")
    e.step(0, {SID: quote(0)})
    e.step(1, {SID: quote(1)}, signal(0))
    action = Entitlement("split", SID, True, D(1), D(2), 4, DAYS[1].to_pydatetime())
    r = e.step(2, {SID: quote(2, opening=4.5, closing=4.6)}, actions=[action])
    pos = pd.DataFrame(e.positions)
    today = pos.loc[pos.trade_date.eq(DAYS[2])]
    pnl = (
        today[
            [
                "stock_overnight_pnl",
                "stock_before_execution_pnl",
                "stock_execution_pnl",
                "intraday_pnl_after_execution",
            ]
        ]
        .sum()
        .sum()
    )
    assert pnl == pytest.approx(r["nav"] - r["previous_nav"])
    assert r["overnight_pnl"] == 0


def test_invalid_second_action_is_rejected_atomically():
    e = ScheduledLongReplay(DAYS, settings(), capital=100000, horizon=5, mode="open")
    e.step(0, {SID: quote(0)})
    e.step(1, {SID: quote(1)}, signal(0))
    cash = e.cash.copy()
    shares = e.cohorts[0][0].positions.copy()
    valid = Entitlement("good", SID, True, D(1), D(1), 4, DAYS[1].to_pydatetime())
    invalid = Entitlement("bad", SID, False)
    with pytest.raises(ValueError):
        e.step(2, {SID: quote(2)}, actions=[valid, invalid])
    assert e.cash == cash and e.cohorts[0][0].positions == shares
    assert not e.actions_seen


def test_auction_cash_budget_cannot_use_same_auction_sales_by_default():
    for reuse in [False, True]:
        e = ScheduledLongReplay(
            DAYS,
            settings(),
            capital=100000,
            horizon=1,
            mode="open",
            reuse_auction_sell_cash=reuse,
        )
        e.step(0, {SID: quote(0)})
        e.step(1, {SID: quote(1)}, signal(0, 0.99))
        e.step(2, {SID: quote(2)}, signal(1, 0.99))
        buys = [
            f
            for f in e.fills
            if f["side"] == "buy" and f["trade_date"] == DAYS[2].date()
        ]
        assert sum(f["notional"] + f["fee"] for f in buys) <= (
            100000 if reuse else 1000
        )


def test_terminated_position_still_has_daily_pnl_record():
    e = ScheduledLongReplay(DAYS, settings(), capital=100000, horizon=1, mode="open")
    e.step(0, {SID: quote(0)})
    e.step(1, {SID: quote(1, closing=11)}, signal(0))
    r = e.step(2, {SID: quote(2, opening=12, closing=20)})
    pos = pd.DataFrame(e.positions)
    last = pos.loc[pos.trade_date.eq(DAYS[2])]
    assert len(last) == 1 and last.shares_close.iloc[0] == 0
    assert last.stock_overnight_pnl.sum() == pytest.approx(r["nav"] - r["previous_nav"])
    assert last.return_contribution.sum() == pytest.approx(r["return_"])


@pytest.mark.parametrize("mode", ["tail", "open"])
def test_randomized_partial_fills_missing_quotes_and_pnl_conservation(mode):
    rng = np.random.default_rng(812)
    for scenario in range(10):
        e = ScheduledLongReplay(
            DAYS,
            settings(True),
            capital=1e6,
            horizon=5,
            mode=mode,
            entry_retry_sessions=3,
        )
        price = 10.0
        for i in range(len(DAYS)):
            opening = price * np.exp(rng.normal(0, 0.03))
            closing = opening * np.exp(rng.normal(0, 0.02))
            mid = (opening + closing) / 2 if mode == "tail" else opening
            v = int(rng.integers(0, 4000)) * 100
            q = quote(
                i,
                opening,
                closing,
                mid,
                v,
                "tail" if mode == "tail" else "auction",
                no_sell=bool(rng.random() < 0.2),
            )
            s = signal(i - 1, 0.9, price) if i else None
            r = e.step(i, {SID: q}, s)
            price = closing
            assert min(e.cash) >= 0 and r["cash"] >= 0
            assert all(
                q >= 0 for cs in e.cohorts for c in cs for q in c.positions.values()
            )
            today = [f for f in e.fills if f["trade_date"] == DAYS[i].date()]
            assert sum(f["filled"] for f in today) <= int(0.05 * v)
            positions = pd.DataFrame(e.positions)
            if len(positions):
                p = positions.loc[positions.trade_date.eq(DAYS[i])]
                total = (
                    p[
                        [
                            "stock_overnight_pnl",
                            "stock_before_execution_pnl",
                            "stock_execution_pnl",
                            "intraday_pnl_after_execution",
                        ]
                    ]
                    .sum()
                    .sum()
                )
                assert total == pytest.approx(r["nav"] - r["previous_nav"], abs=1e-6)
