"""Hand-checkable short liability, borrowing, margin and dividend examples."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from dataclasses import replace
from datetime import date, datetime, time
from decimal import Decimal as D
import pytest
from long_short_account_v43 import SignedAccount
from quant_research.intraday_backtest import load_settings, Bar

SID = "sh.600000"
DAY = date(2024, 1, 5)
MON = date(2024, 1, 8)


def account(capital=10000, borrow=0, strict=False):
    s = load_settings(slippage="vwap_only")
    s = replace(
        s,
        fees=replace(s.fees, fixed_round_trip_bps=D("0")),
        reuse_sell_cash=True,
        average_fill_price=True,
        split_parent_orders=True,
    )
    return SignedAccount(s, capital=capital, borrow_rate=borrow, strict=strict)


def trade(a, kind, q, p, *, bar=None, sid=SID):
    return a.execute(
        sid, sid, kind, q, p, bar, signal=date(2024, 1, 4), marks={**a.prices, sid: p}
    )


def test_short_profit_is_liability_change_not_reused_proceeds():
    a = account()
    a.begin(DAY)
    assert trade(a, "short_open", 100, 10) == 100
    assert (
        a.cash == 11000 and a.restricted[SID] == 1000 and a.free_cash({SID: 10}) == 9000
    )
    assert a.close({SID: 10})["nav"] == 10000
    a.begin(MON)
    assert trade(a, "cover", 100, 8) == 100
    n = a.close({SID: 8})
    assert n["nav"] == 10200 and n["return_"] == pytest.approx(0.02)
    assert not a.restricted and not a.positions


def test_short_price_can_generate_loss_above_initial_short_notional():
    a = account()
    a.begin(DAY)
    trade(a, "short_open", 100, 10)
    a.close({SID: 10})
    a.begin(MON)
    n = a.close({SID: 30})
    assert n["nav"] == 8000 and n["short_liability"] == 3000


def test_calendar_borrow_fee_counts_weekends():
    a = account(borrow=0.08)
    a.begin(DAY)
    trade(a, "short_open", 100, 10)
    a.close({SID: 10})
    a.begin(MON)
    n = a.close({SID: 10})
    assert n["borrow_fee"] == 0.66 and n["nav"] == 9999.34
    assert a.funding[-1]["calendar_days"] == 3


def test_short_proceeds_cannot_finance_new_longs():
    a = account(capital=1000)
    a.begin(DAY)
    assert trade(a, "short_open", 1000, 10) == 100
    assert a.free_cash({SID: 10}) == 0
    assert trade(a, "long_buy", 100, 10, sid="sz.000001") == 0
    assert a.cash == 2000 and a.positions == {SID: -100}


@pytest.mark.parametrize("posted,newshares", [(5, -200), (9, -111)])
def test_short_company_action_preserves_nav_and_avoids_free_dividend_profit(
    posted, newshares
):
    a = account()
    a.begin(DAY)
    trade(a, "short_open", 100, 10)
    a.close({SID: 10})
    a.begin(MON)
    a.apply_action(SID, posted)
    n = a.close({SID: posted})
    assert a.positions[SID] == newshares and n["nav"] == 10000 and n["return_"] == 0


def test_delisting_does_not_erase_short_obligation():
    a = account()
    a.begin(DAY)
    trade(a, "short_open", 100, 10)
    a.close({SID: 10})
    a.begin(MON)
    n = a.close({SID: 0}, closed={SID})
    assert (
        n["nav"] == 10000
        and n["short_liability"] == 1000
        and n["unresolved_closed_shorts"] == 1
    )


@pytest.mark.parametrize(
    "opening,closing", [("long_buy", "long_sell"), ("short_open", "cover")]
)
def test_new_inventory_cannot_close_same_day(opening, closing):
    a = account()
    a.begin(DAY)
    trade(a, opening, 100, 10)
    assert trade(a, closing, 100, 10) == 0


def test_strict_short_price_proxy_and_squeezed_cover():
    a = account(strict=True)
    a.begin(DAY)
    b = Bar(
        SID,
        SID,
        datetime.combine(DAY, time(14, 55)),
        100000,
        999000,
        9.98,
        10.01,
        True,
        True,
        9,
        11,
        False,
        False,
        0.02,
        1e7,
    )
    assert trade(a, "short_open", 100, 10, bar=b) == 0
    b = replace(b, amount=1010000, low=10.09, high=10.11)
    assert trade(a, "short_open", 100, 10, bar=b) == 100
    a.close({SID: 10.1})
    a.begin(MON)
    b = replace(
        b,
        end=datetime.combine(MON, time(14, 55)),
        low=11,
        high=11,
        amount=1100000,
        upper_limit=11,
    )
    assert trade(a, "cover", 100, 11, bar=b) == 0


def test_pending_targets_scale_with_signed_inventory_after_actions():
    from long_short_account_v43 import adjust_intents

    targets = [{SID: -100, "sz.000001": 50}, {SID: 200}]
    adjust_intents(targets, dict(security_id=SID, old_price=10, reference_price=5))
    assert targets == [{SID: -200, "sz.000001": 50}, {SID: 400}]
