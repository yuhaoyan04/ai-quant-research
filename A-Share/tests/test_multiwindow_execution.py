from dataclasses import replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal as D
import pytest
from quant_research.intraday_backtest import Replay, Bar, Order, load_settings
from quant_research.multiwindow_execution import MultiWindowReplay

DAY = date(2024, 1, 3)
A = "sh.600000"
B = "sh.600001"


def order(sid=A, side="buy", oid="a", qty=1000):
    return Order(
        oid,
        sid,
        sid,
        side,
        qty,
        DAY - timedelta(days=1),
        datetime.combine(DAY, time(14, 49)),
        datetime.combine(DAY, time(14, 45)),
        10.0,
        10.5 if side == "buy" else 9.5,
    )


def bar(sid=A, end=time(14, 55), volume=10000, price=10):
    return Bar(
        sid,
        sid,
        datetime.combine(DAY, end),
        volume,
        volume * price,
        price,
        price,
        True,
        True,
        9.0,
        11.0,
    )


def settings():
    return replace(
        load_settings(slippage="vwap_only"),
        max_participation=D(".05"),
        average_fill_price=True,
    )


def test_resting_order_fills_in_two_windows_and_minimum_commission_is_not_recharged():
    r = MultiWindowReplay(settings(), initial_cash=D("20000"))
    r.begin(DAY)
    r.submit(order())
    events = r.execute_windows(
        [
            (datetime.combine(DAY, time(14, 55)), [bar()]),
            (datetime.combine(DAY, time(15, 0)), [bar(end=time(15))]),
        ]
    )
    assert [e.fills[0].shares for e in events] == [500, 500] and not r.pending
    assert sum((f.fees.commission for f in r.fills), D(0)) == D(5)
    assert r.positions[A] == 1000 and r.available.get(A, 0) == 0
    assert events[1].cash_before == events[0].cash_after
    assert r.close({A: 10}).nav == D("19994.90")


def test_sale_proceeds_are_available_only_in_the_next_completed_window():
    r = MultiWindowReplay(settings(), initial_cash=D(0), initial_positions={A: 1000})
    r.begin(DAY)
    r.submit(order(A, "sell", "s"))
    r.submit(order(B, "buy", "b"))
    events = r.execute_windows(
        [
            (
                datetime.combine(DAY, time(14, 55)),
                [bar(A, volume=20000), bar(B, volume=20000)],
            ),
            (datetime.combine(DAY, time(15)), [bar(B, end=time(15), volume=20000)]),
        ]
    )
    assert all(f.side == "sell" for f in events[0].fills)
    assert events[1].fills[0].side == "buy" and events[1].fills[0].shares == 900
    assert r.cash >= 0 and not r.pending and r.available.get(B, 0) == 0
    assert r.events[-1].status == "expired"


def test_single_window_is_identical_to_legacy_execution():
    a = Replay(settings(), initial_cash=D("20000"))
    b = MultiWindowReplay(settings(), initial_cash=D("20000"))
    for r in [a, b]:
        r.begin(DAY)
        r.submit(order())
    fills = a.execute([bar()])
    events = b.execute_windows(
        [(datetime.combine(DAY, time(14, 55)), [bar()])], expire=False
    )
    assert fills == events[0].fills and a.cash == b.cash and a.positions == b.positions


def test_no_future_reordering_and_parent_must_be_explicitly_split():
    r = MultiWindowReplay(settings(), initial_cash=D("20000"))
    r.begin(DAY)
    r.submit(order())
    with pytest.raises(ValueError):
        r.execute_windows(
            [
                (datetime.combine(DAY, time(15)), []),
                (datetime.combine(DAY, time(14, 55)), []),
            ]
        )
    with pytest.raises(ValueError, match="Duplicate"):
        r.execute_windows(
            [
                (datetime.combine(DAY, time(14, 55)), [bar()]),
                (
                    datetime.combine(DAY, time(15)),
                    [bar(end=time(15)), bar(end=time(15))],
                ),
            ]
        )
    assert r.cash == D("20000.00") and not r.fills
    with pytest.raises(ValueError):
        r.submit(order(qty=1000100))


def test_zero_trade_first_window_never_fabricates_a_fill_or_double_fee():
    r = MultiWindowReplay(settings(), initial_cash=D("20000"))
    r.begin(DAY)
    r.submit(order())
    events = r.execute_windows(
        [
            (datetime.combine(DAY, time(14, 55)), [bar(volume=0)]),
            (datetime.combine(DAY, time(15)), [bar(end=time(15), volume=20000)]),
        ]
    )
    assert not events[0].fills and events[1].fills[0].shares == 1000
    assert sum((f.fees.commission for f in r.fills), D(0)) == D(5)


def test_closing_window_does_not_accept_an_undefined_market_order():
    r = MultiWindowReplay(settings(), initial_cash=D("20000"))
    r.begin(DAY)
    r.submit(replace(order(), limit_price=None))
    with pytest.raises(ValueError, match="limit order"):
        r.execute_windows(
            [
                (datetime.combine(DAY, time(14, 55)), [bar()]),
                (datetime.combine(DAY, time(15)), [bar(end=time(15))]),
            ]
        )
    assert not r.fills and r.cash == D("20000.00")
