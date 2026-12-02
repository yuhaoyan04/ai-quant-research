"""Tail fills and official closing marks must conserve the entire holding return."""

from dataclasses import replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal
import pytest
from quant_research.intraday_backtest import Bar, Order, Replay, load_settings


def fill_day(account, day, transactions, closing_marks):
    account.begin(day)
    bars = []
    for sid, side, quantity, price in transactions:
        account.submit(
            Order(
                f"{day}_{sid}",
                sid,
                sid,
                side,
                quantity,
                day - timedelta(days=1),
                datetime.combine(day, time(14, 49)),
                datetime.combine(day, time(14, 45)),
                price,
            )
        )
        bars.append(
            Bar(
                sid,
                sid,
                datetime.combine(day, time(14, 55)),
                1_000_000,
                1_000_000 * price,
                price * 0.995,
                price * 1.005,
                True,
                True,
                price * 0.9,
                price * 1.1,
            )
        )
    fills = account.execute(bars)
    assert sum(f.shares for f in fills) == sum(t[2] for t in transactions)
    return account.close(closing_marks)


def account(cash):
    settings = load_settings(slippage="vwap_only")
    return Replay(
        replace(settings, fees=replace(settings.fees, fixed_round_trip_bps=Decimal(0))),
        initial_cash=Decimal(cash),
    )


def test_entry_tail_to_close_is_not_lost_from_next_day_return():
    a = account("1000000")
    tuesday = fill_day(
        a, date(2024, 1, 9), [("sh.600000", "buy", 10000, 100)], {"sh.600000": 101}
    )
    wednesday = fill_day(a, date(2024, 1, 10), [("sh.600000", "sell", 10000, 102)], {})
    assert tuesday.nav == Decimal("1010000.00")
    assert wednesday.nav == Decimal("1020000.00")
    first = float(tuesday.nav / Decimal(1000000) - 1)
    second = float(wednesday.nav / tuesday.nav - 1)
    assert first == pytest.approx(0.01)
    assert second == pytest.approx(102 / 101 - 1)
    assert (1 + first) * (1 + second) - 1 == pytest.approx(0.02)


def test_rebalance_day_includes_new_holdings_tail_to_close_profit():
    a = account("2000000")
    before = fill_day(
        a, date(2024, 1, 9), [("sh.600000", "buy", 10000, 100)], {"sh.600000": 101}
    )
    after = fill_day(
        a,
        date(2024, 1, 10),
        [("sh.600000", "sell", 10000, 102), ("sz.000001", "buy", 10000, 50)],
        {"sz.000001": 51},
    )
    # Old stock: 10k * (102-101). New stock: 10k * (51-50).
    assert after.nav - before.nav == Decimal("20000.00")
    assert after.nav == Decimal("2030000.00")
