"""Portfolio intentions survive broker expiry; execution constraints still bind."""

from dataclasses import replace
from datetime import date, datetime, time
from decimal import Decimal as D
from types import SimpleNamespace as S
import pytest
from quant_research.close1d_sleeves import Sleeve, SleeveBook
from quant_research.intraday_backtest import Replay, Order, Bar, load_settings


def test_expired_partial_order_is_recreated_from_portfolio_intent():
    sid = "sh.600000"
    signal = date(2023, 8, 24)
    account = Replay(load_settings(slippage="vwap_only"), initial_cash=D("20000"))
    book = SleeveBook(D("20000"), 1)
    sleeve = book.sleeves[0]
    sleeve.set_intent({sid: 1000}, signal)
    for day, volume, wanted_fill in [
        (date(2023, 8, 25), 8500, 400),
        (date(2023, 8, 28), 30000, 600),
    ]:
        account.begin(day)
        desired = [sleeve.retry_targets({sid}, set(), buy_allowed={sid})]
        total = book.net_targets(desired, {sid: D("10")})
        quantity = total[sid] - account.positions.get(sid, 0)
        account.submit(
            Order(
                str(day),
                sid,
                sid,
                "buy",
                quantity,
                book.intent_source(desired, sid, day),
                datetime.combine(day, time(14, 49)),
                datetime.combine(day, time(14, 45)),
                10.0,
            )
        )
        fills = account.execute(
            [
                Bar(
                    sid,
                    sid,
                    datetime.combine(day, time(14, 55)),
                    volume,
                    volume * 10.0,
                    9.96,
                    10.04,
                    True,
                    True,
                    9.0,
                    11.0,
                )
            ]
        )
        assert sum(f.shares for f in fills) == wanted_fill
        assert sum(f.shares for f in fills) <= volume * 0.05
        fees = book.book_fills(fills, desired)
        account.expire_window_orders()
        assert not account.pending
        mark = account.close({sid: 10})
        book.close(account, mark, frozenset(), None, fees)
        assert account.cash >= 0 and sleeve.intent_signal_date == signal
    assert account.positions == {sid: 1000} and sleeve.positions == {sid: 1000}
    assert [o.signal_date for o in account.orders.values()] == [signal, signal]


def test_new_signal_and_state_cancel_buy_gap_without_forced_rank_sale():
    s = Sleeve(D("0"), D("0"), positions={"a": 400})
    s.set_intent({"a": 1000, "b": 1000}, date(2020, 1, 2))
    assert s.retry_targets({"a", "b"}, set(), buy_allowed={"b"}) == {
        "a": 400,
        "b": 1000,
    }
    assert s.retry_targets({"a", "b"}, {"a"}, buy_allowed={"a", "b"}) == {"b": 1000}
    s.set_intent({"c": 500}, date(2020, 1, 9))
    assert s.retry_targets({"a", "b", "c"}, set()) == {"c": 500}
    with pytest.raises(ValueError):
        s.set_intent({"a": -1}, date(2020, 1, 9))


def test_share_action_scales_held_intention_and_source_lineage():
    book = SleeveBook(D("10000"), 2)
    a, b = book.sleeves
    a.positions = {"a": 400}
    a.set_intent({"a": 1000}, date(2020, 1, 2))
    b.positions = {"a": 600}
    b.set_intent({"a": 800}, date(2020, 1, 3))
    book.apply_actions([S(security_id="a", shares_delta=1000, cash=D("0"))])
    assert a.positions["a"] == 800 and a.target_intents["a"] == 2000
    assert b.positions["a"] == 1200 and b.target_intents["a"] == 1600
    assert book.intent_source(
        [a.target_intents, b.target_intents], "a", date(2020, 1, 6)
    ) == date(2020, 1, 2)
