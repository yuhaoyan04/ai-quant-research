"""Matching profiles differ only at declared gates; caching cannot alter financing."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from dataclasses import replace
from datetime import date, datetime, time
from decimal import Decimal as D
from types import MappingProxyType
import pytest
from direction_account_v44 import DirectionAccount
from long_short_account_v43 import SignedAccount
from quant_research.intraday_backtest import load_settings, Bar

DAY = date(2024, 1, 5)
SID = "sh.600000"


def settings():
    s = load_settings(slippage="vwap_with_impact")
    return replace(
        s,
        max_participation=D(".05"),
        reuse_sell_cash=True,
        average_fill_price=True,
        split_parent_orders=True,
        volatility_impact_coefficient=D(".5"),
    )


def bar(volume=10000, price=10):
    return Bar(
        SID,
        SID,
        datetime.combine(DAY, time(14, 55)),
        volume,
        price * volume,
        price - 0.02,
        price + 0.02,
        True,
        True,
        9,
        11,
        False,
        False,
        0.02,
        1e7,
    )


def trade(a, kind="long_buy", q=1000, p=10, b=None, marks=None, sid=SID):
    return a.execute(
        sid,
        sid,
        kind,
        q,
        p,
        b,
        signal=date(2024, 1, 4),
        marks=marks or {**a.prices, sid: p},
    )


@pytest.mark.parametrize("mode", ["strict", "ideal"])
def test_existing_profile_economics_are_preserved(mode):
    a = SignedAccount(settings(), capital=100000, strict=mode == "strict")
    b = DirectionAccount(settings(), capital=100000, execution_mode=mode)
    for x in [a, b]:
        x.begin(DAY)
        trade(x, b=bar(100000))
    assert a.fills == b.fills and a.cash == b.cash and a.positions == b.positions
    assert a.close({SID: 10}) == b.close({SID: 10})


def test_relaxed_removes_capacity_but_not_spread_or_protection():
    strict = DirectionAccount(settings(), capital=100000, execution_mode="strict")
    relaxed = DirectionAccount(settings(), capital=100000, execution_mode="relaxed")
    for a in [strict, relaxed]:
        a.begin(DAY)
        trade(a, b=bar())
    assert strict.fills[0]["shares"] == 500 and relaxed.fills[0]["shares"] == 1000
    assert relaxed.fills[0]["impact_bps"] > strict.fills[0]["impact_bps"]
    a = DirectionAccount(settings(), capital=100000, execution_mode="relaxed")
    a.begin(DAY)
    locked = replace(bar(), low=11, high=11, amount=110000, upper_limit=11)
    assert trade(a, p=11, b=locked) == 0


def test_immutable_intraday_mark_cache_matches_uncached_money_path():
    a = DirectionAccount(settings(), capital=100000, execution_mode="ideal")
    b = DirectionAccount(settings(), capital=100000, execution_mode="ideal")
    marks = MappingProxyType({SID: 10, "sz.000001": 10})
    for x in [a, b]:
        x.begin(DAY)
    b.prepare_marks(marks)
    for sid, kind in [(SID, "short_open"), ("sz.000001", "long_buy")]:
        for x in [a, b]:
            trade(
                x,
                kind=kind,
                b=replace(bar(), security_id=sid, instrument_id=sid),
                marks=marks,
                sid=sid,
            )
    assert a.fills == b.fills and a.restricted == b.restricted and a.cash == b.cash
    assert a.close(dict(marks)) == b.close(dict(marks))


def test_matrix_holds_gross_margin_pool_cost_and_breadth_constant():
    from research_direction_execution_v44 import CFG

    assert len(CFG["variants"]) == 9
    for v in CFG["variants"].values():
        assert v["long"] + v["short"] == pytest.approx(0.99)
        assert v["margin"] == 1 and v["borrow_rate"] == 0.08 and not v["liquid_short"]
        legs = int(v["long"] > 0) + int(v["short"] > 0)
        assert (200 // legs) * legs == 200


def test_out_of_domain_overflow_price_is_rejected_before_fee_quote():
    a = DirectionAccount(settings(), capital=1e9, execution_mode="relaxed")
    a.begin(DAY)
    b = Bar(
        SID,
        SID,
        datetime.combine(DAY, time(14, 55)),
        1,
        0.01,
        0.01,
        0.011,
        True,
        True,
        0.009,
        0.011,
        False,
        False,
        0.02,
        1e7,
    )
    quantity = trade(a, kind="short_open", q=100000000, p=0.01, b=b)
    assert quantity == 0 and a.cash == 1e9 and not a.positions
