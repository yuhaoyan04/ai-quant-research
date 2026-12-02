"""The ideal-fill diagnostic must not create free funding or understated impact."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal as D
import pytest
from execution_counterfactual_v42 import CounterfactualReplay
from quant_research.intraday_backtest import Replay, Bar, Order, load_settings

DAY = date(2024, 1, 3)
SID = "sh.600000"


def account(mode, cash="20000", positions=None, impact=False):
    s = replace(
        load_settings(slippage="vwap_only"),
        reuse_sell_cash=True,
        average_fill_price=True,
        volatility_impact_coefficient=D(".5") if impact else D("0"),
    )
    return CounterfactualReplay(
        s, mode=mode, initial_cash=D(cash), initial_positions=positions
    )


def order(side="buy", shares=1000):
    return Order(
        "o",
        SID,
        SID,
        side,
        shares,
        DAY - timedelta(days=1),
        datetime.combine(DAY, time(14, 49)),
        datetime.combine(DAY, time(14, 45)),
        10.0,
        10.01 if side == "buy" else 9.99,
    )


def bar(shares=100, locked=False, halted=False, valid=True):
    return Bar(
        SID,
        SID,
        datetime.combine(DAY, time(14, 55)),
        shares,
        shares * 10.0,
        10 if locked else 9.96,
        10 if locked else 10.04,
        valid,
        True,
        9.0,
        10 if locked else 11.0,
        halted,
        False,
        0.02,
        1e6,
    )


@pytest.mark.parametrize(
    "mode", ["uncapped_valid", "full_fill_impact", "full_fill_fee_only"]
)
def test_small_observed_volume_does_not_cap_diagnostic_fill(mode):
    a = account(mode)
    a.begin(DAY)
    a.submit(order())
    (f,) = a.execute([bar()])
    assert f.shares == 1000 and a.cash >= 0
    assert a.diagnostics[0]["original_window_shares"] == 100
    assert f.fees.total > 0


def test_impact_uses_true_volume_and_historical_adv_not_synthetic_liquidity():
    a = account("full_fill_impact", impact=True)
    a.begin(DAY)
    a.submit(order())
    (f,) = a.execute([bar()])
    expected = 10000 * 0.5 * 0.02 * (2 / 3) * (1000 * 10 / 1e6) ** 0.5
    assert float(f.impact_bps) == pytest.approx(expected)
    assert f.price > D("10")


@pytest.mark.parametrize("problem", ["halted", "locked", "invalid"])
def test_full_quote_assumption_relaxes_market_guards_but_keeps_fees(problem):
    b = bar(
        locked=problem == "locked",
        halted=problem == "halted",
        valid=problem != "invalid",
    )
    strict = account("uncapped_valid")
    strict.begin(DAY)
    strict.submit(order())
    assert strict.execute([b]) == ()
    ideal = account("full_fill_fee_only")
    ideal.begin(DAY)
    ideal.submit(order())
    (f,) = ideal.execute([b])
    assert f.shares == 1000 and f.fees.total > 0 and f.modeled_bps == 0
    if problem == "invalid":
        assert ideal.diagnostics[0]["price_basis"] == "known_order_reference"


def test_cash_and_t_plus_one_still_prevent_impossible_ideal_fills():
    a = account("full_fill_fee_only", cash="5000")
    a.begin(DAY)
    a.submit(order())
    (f,) = a.execute([bar()])
    assert f.shares == 400 and a.cash >= 0 and a.available.get(SID, 0) == 0
    a.close({SID: 10})
    b = account("full_fill_fee_only", positions={SID: 1000})
    b.begin(DAY)
    b.available[SID] = 400
    b.submit(order("sell"))
    (f,) = b.execute([bar()])
    assert f.shares == 400 and b.positions[SID] == 600


def test_duplicate_bar_rejected_before_account_mutation():
    a = account("full_fill_fee_only")
    a.begin(DAY)
    a.submit(order())
    with pytest.raises(ValueError):
        a.execute([bar(), bar()])
    assert a.cash == D("20000") and not a.positions and a.pending == {"o": 1000}


def test_original_overflow_impact_is_retained_beyond_five_percent():
    settings = replace(
        load_settings(slippage="vwap_with_impact"),
        max_participation=D(".05"),
        average_fill_price=True,
    )
    a = CounterfactualReplay(settings, mode="full_fill_impact", initial_cash=D("20000"))
    a.begin(DAY)
    a.submit(order())
    (f,) = a.execute([bar(shares=100)])
    expected = 8 * (2 / 3) * 995 * (995 / 5) ** 0.5 / 1000
    assert f.shares == 1000 and f.overflow_shares == 995
    assert float(f.impact_bps) == pytest.approx(expected)


def test_counterfactual_matches_primary_when_no_matching_constraint_binds():
    settings = replace(
        load_settings(slippage="vwap_with_impact"),
        max_participation=D(".05"),
        average_fill_price=True,
        volatility_impact_coefficient=D(".5"),
        fee_scope="child",
        split_parent_orders=True,
    )
    ordinary = Replay(settings, initial_cash=D("20000"))
    diagnostic = CounterfactualReplay(
        settings, mode="full_fill_impact", initial_cash=D("20000")
    )
    for a in [ordinary, diagnostic]:
        a.begin(DAY)
        a.submit(order())
    expected = ordinary.execute([bar(shares=1000000)])
    actual = diagnostic.execute([bar(shares=1000000)])
    assert actual == expected
    assert (
        diagnostic.cash == ordinary.cash and diagnostic.positions == ordinary.positions
    )
    assert diagnostic.events == ordinary.events
    assert diagnostic.close({SID: 10}) == ordinary.close({SID: 10})


def test_ideal_orders_only_spend_actual_net_sale_proceeds():
    other = "sz.000001"
    a = account("full_fill_fee_only", cash="0", positions={SID: 1000})
    a.begin(DAY)
    purchase = replace(
        order(), order_id="a_buy", security_id=other, instrument_id=other
    )
    sale = replace(order("sell"), order_id="z_sell")
    a.submit(purchase)
    a.submit(sale)
    fills = a.execute([bar(), replace(bar(), security_id=other, instrument_id=other)])
    assert [f.side for f in fills] == ["sell", "buy"]
    assert fills[0].shares == 1000 and fills[1].shares == 900
    assert (
        fills[1].notional + fills[1].fees.total
        <= fills[0].notional - fills[0].fees.total
    )
    assert a.cash >= 0 and a.available.get(other, 0) == 0
