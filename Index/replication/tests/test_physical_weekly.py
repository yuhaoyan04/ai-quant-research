from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("quant_research.physical_entitlements")

from index_build.physical_weekly import replay_physical
from quant_research.physical_entitlements import Distribution
from quant_research.rights_subscriptions import RightsIssue


def fixture():
    days = list(pd.bdate_range("2024-01-02", periods=5).date)
    ids = ["sh.600001", "sz.000001"]
    marks, states, auction = {}, {}, {}
    for i, day in enumerate(days[1:], start=1):
        a = 10. if i == 1 else 8.18
        marks[day] = pd.DataFrame({"open": [a, 10.], "close": [a, 10.], "resolved": True}, index=ids)
        states[day] = pd.DataFrame({"instrument_id": ids, "reference": [a, 10.], "lower_limit": [round(.9 * a, 2), 9.],
                                    "upper_limit": [round(1.1 * a, 2), 11.], "is_st": False, "halted": False,
                                    "prior_adv": 1e8, "prior_volatility": .01, "prior_auction_shares": 1e6,
                                    "known_at": f"{day}T09:10:00+08:00"}, index=ids)
        auction[day] = pd.DataFrame({"instrument_id": ids, "auction_price": [a, 10.],
                                     "auction_volume_shares": 1_000_000}, index=ids)
    targets = {days[1]: pd.Series({ids[0]: 1.}), days[3]: pd.Series({ids[1]: 1.})}
    dividend = Distribution("event", ids[0], days[1], days[2], Decimal("1"), Decimal(".1"),
                            pay_date=days[4], stock_listing_date=days[4], stock_credit_date=days[3],
                            evidence="verified example")
    return days, targets, marks, states, auction, dividend


def test_cash_receivable_survives_sale_and_whole_shares_unlock_at_listing():
    days, targets, *inputs, event = fixture()
    ledger, account, events = replay_physical(days, targets, *inputs, [event], capital_cny=100_000)
    first, ex_date, sale_date, pay_date = list(ledger.itertuples())
    shares = first.positions[event.security_id]
    assert shares == 9000
    assert ex_date.cash_claim_cny == sale_date.cash_claim_cny == shares
    assert sale_date.locked_shares == 900
    assert event.security_id not in sale_date.positions
    assert pay_date.positions[event.security_id] == 900
    assert pay_date.cash_claim_cny == pay_date.locked_shares == 0.
    assert {event["phase"] for event in events} == {"accrue", "cash_payment", "stock_delivery"}
    fills = [f for f in account.fills if f.day == days[3]]
    assert sum(float(f.notional + f.fees.total) for f in fills if f.side == "buy") <= ex_date.cash_cny + 1e-9
    pnl = ledger.overnight_pnl_cny + ledger.intraday_pnl_cny - ledger.fees_cny - ledger.slippage_cny
    nav_change = ledger.nav - ledger.nav.shift().fillna(100_000)
    np.testing.assert_allclose(pnl, nav_change, atol=.02, rtol=0)


def test_late_state_missing_auction_and_unresolved_held_mark_fail_closed():
    days, targets, marks, states, auction, _ = fixture()
    sid = next(iter(targets[days[1]].index))
    states[days[1]].loc[sid, "known_at"] = f"{days[1]}T09:15:00+08:00"
    with pytest.raises(ValueError, match="timing"):
        replay_physical(days, targets, marks, states, auction, capital_cny=100_000)
    states[days[1]].loc[sid, "known_at"] = f"{days[1]}T09:14:00+08:00"
    missing = {**auction, days[1]: auction[days[1]].drop(sid)}
    with pytest.raises(ValueError, match="auction coverage"):
        replay_physical(days, targets, marks, states, missing, capital_cny=100_000)
    marks[days[2]].loc[sid, "resolved"] = False
    with pytest.raises(ValueError, match="raw mark"):
        replay_physical(days, targets, marks, states, auction, capital_cny=100_000)


def test_higher_realized_liquidity_changes_fills_but_not_the_opening_orders():
    days, targets, marks, states, auction, _ = fixture()
    targets = {days[1]: targets[days[1]]}
    wide, narrow = auction, {**auction, days[1]: auction[days[1]].assign(auction_volume_shares=10000)}
    normal, first, _ = replay_physical(days, targets, marks, states, wide, capital_cny=100_000)
    stressed, second, _ = replay_physical(days, targets, marks, states, narrow, capital_cny=100_000)
    assert first.orders == second.orders
    assert stressed.iloc[0].filled_cny_at_open < normal.iloc[0].filled_cny_at_open
    assert second.fills[0].shares == 500
    assert any(e.status == "expired" for e in second.events)


def test_paid_rights_move_cash_to_deposit_then_locked_shares():
    days, targets, marks, states, auction, event = fixture()
    quota = RightsIssue("rights", event.security_id, days[1], days[2], days[2], days[3], days[4],
                        Decimal(".3"), Decimal("8"), "actual shareholder terms")
    ledger, _, events = replay_physical(days, {days[1]: targets[days[1]]}, marks, states, auction,
                                         rights_issues=[quota], capital_cny=100_000)
    _, paid, excluded, listed = list(ledger.itertuples())
    assert 0 < paid.right_deposit_cny < 9000 * .3 * 8
    assert paid.cash_cny >= 0
    assert excluded.right_deposit_cny == 0
    assert excluded.locked_shares > 0
    assert listed.locked_shares == 0
    assert listed.positions[event.security_id] == 9000 + excluded.locked_shares
    assert "rights_stock_delivery" in {e["phase"] for e in events}
