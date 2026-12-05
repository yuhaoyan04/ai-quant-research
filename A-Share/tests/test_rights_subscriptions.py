from datetime import date
from decimal import Decimal
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from physical_account_v56 import PhysicalAccount
from quant_research.intraday_backtest import load_settings
from quant_research.rights_subscriptions import (
    RightsIssue,
    RightsSubscriptions,
    proportional_subscriptions,
)

R, P, X, L = [date(2024, 1, d) for d in (2, 3, 4, 5)]
SID = "sh.600000"


def issue(**changes):
    return RightsIssue(
        **(
            dict(
                event_id="rights:issuer-document",
                security_id=SID,
                record_date=R,
                payment_session=P,
                payment_deadline=P,
                ex_date=X,
                listing_date=L,
                quota_per_share=Decimal("0.5"),
                subscription_price=Decimal("5"),
                evidence="issuer:sha256:example",
                credit_date=X,
            )
            | changes
        )
    )


@pytest.mark.parametrize("cash, expected", [(2500, 500), (1250, 250), (0, 0)])
def test_subscription_uses_only_known_cash_and_retains_unsubscribed_dilution(
    cash, expected
):
    e = issue()
    a = PhysicalAccount(
        load_settings(slippage="vwap_with_impact"),
        distributions=[],
        rights_issues=[e],
        capital=10000 + cash,
        execution_mode="ideal",
    )
    a.begin(R)
    a.positions[SID] = 1000
    a.prices[SID] = 10
    a.cash = cash
    a.close({SID: 10})
    a.begin(P)
    assert a.rights.subscribed[e.event_id] == expected
    assert a.cash == cash - expected * 5
    assert (
        a.close({SID: 10})["nav"] == 10000 + cash
    )  # Deposit at cost, not free market-value shares.
    a.begin(X)
    theoretical_ex_price = (10 + 0.5 * 5) / 1.5
    n = a.close({SID: theoretical_ex_price})
    expected_nav = (1000 + expected) * theoretical_ex_price + cash - expected * 5
    assert n["nav"] == pytest.approx(expected_nav)
    assert a.positions[SID] == 1000  # New shares remain locked until listing.
    assert a.rights.deposit_value() == 0
    a.begin(L)
    assert a.positions[SID] == a.available[SID] == 1000 + expected
    assert a.close({SID: theoretical_ex_price})["nav"] == pytest.approx(expected_nav)
    payments = [r for r in a.rights.entries if r["phase"] == "rights_payment"]
    assert len(payments) == 1
    assert payments[0]["unsubscribed"] == 500 - expected
    assert a.cash == cash - expected * 5  # Cash is charged only once.


def test_simultaneous_issues_share_cash_proportionally_not_by_security_order():
    q = [("a", 100, Decimal(5), 1), ("b", 100, Decimal(10), 1)]
    assert proportional_subscriptions(q, 750) == {"a": 50, "b": 50}
    assert proportional_subscriptions(list(reversed(q)), 750) == {"a": 50, "b": 50}
    assert proportional_subscriptions(q, 1500) == {"a": 100, "b": 100}
    assert proportional_subscriptions(q, -1) == {"a": 0, "b": 0}


def test_opposite_short_cannot_be_opened_against_locked_subscribed_stock():
    e = issue()
    a = PhysicalAccount(
        load_settings(slippage="vwap_with_impact"),
        distributions=[],
        rights_issues=[e],
        capital=12500,
        execution_mode="ideal",
    )
    a.begin(R)
    a.positions[SID], a.prices[SID], a.cash = 1000, 10, 2500
    a.close({SID: 10})
    a.begin(P)
    a.close({SID: 10})
    a.begin(X)
    a.positions.clear()  # Original shares sold; subscribed shares stay locked.
    assert (
        a.execute(SID, SID, "short_open", 100, 8, None, signal=R, marks={SID: 8}) == 0
    )
    assert a.events[-1]["reason"] == "opposite_locked_distribution_pending"


def test_unit_rounding_never_exceeds_budget_or_entitlement():
    q = [("a", 3, Decimal(7), 1), ("b", 5, Decimal(11), 1)]
    for cash in range(100):
        allocation = proportional_subscriptions(q, cash)
        assert allocation["a"] <= 3 and allocation["b"] <= 5
        assert allocation["a"] * 7 + allocation["b"] * 11 <= cash


def test_disclosed_quota_is_not_replaced_by_aggregate_actual_issuance_ratio():
    e = issue(quota_per_share="0.3", subscription_price="8.75")
    b = RightsSubscriptions([e])
    positions = {SID: 1000}
    b.begin(R, positions, 10000)
    b.capture_record(positions)
    cash, _ = b.begin(P, positions, 10000)
    assert (
        b.subscribed[e.event_id] == 300
    )  # Not 293 from an aggregate 0.293... reference ratio.
    assert cash == -2625


def test_new_owner_after_record_date_does_not_receive_old_rights():
    b = RightsSubscriptions([issue()])
    b.begin(R, {}, 10000)
    b.capture_record({})
    cash, _ = b.begin(P, {SID: 1000}, 10000)
    assert cash == 0
    assert b.subscribed[issue().event_id] == 0


def test_rights_survive_a_sale_after_record_date():
    b = RightsSubscriptions([issue()])
    b.begin(R, {SID: 1000}, 2500)
    b.capture_record({SID: 1000})
    cash, _ = b.begin(P, {}, 2500)
    assert cash == -2500 and b.subscribed[issue().event_id] == 500


def test_short_rights_are_not_silently_assumed_free_or_erased():
    b = RightsSubscriptions([issue()])
    b.begin(R, {SID: -1000}, 10000)
    with pytest.raises(ValueError, match="loan-compensation"):
        b.capture_record({SID: -1000})


def test_paid_rights_and_deposits_reconcile_to_shared_sleeve_nav():
    from quant_research.physical_sleeves import PhysicalSleeves

    e = issue()
    a = PhysicalAccount(
        load_settings(slippage="vwap_with_impact"),
        distributions=[],
        rights_issues=[e],
        capital=12500,
        execution_mode="ideal",
    )
    book = PhysicalSleeves(12500, [], rights_issues=[e])
    cursor = 0
    for day, price in [(R, 10), (P, 10), (X, 25 / 3), (L, 25 / 3)]:
        a.begin(day)
        if day == R:
            a.positions[SID] = 1000
            a.prices[SID] = 10
            a.cash -= 10000
        book.apply_rights(a.rights.entries[cursor:])
        cursor = len(a.rights.entries)
        record = a.close({SID: price})
        book.reconcile(a.positions, [{SID: 1500}, {}, {}, {}, {}], {SID: price}, a.cash)
        book.capture_record(day)
        ss = book.close(a.prices, record["nav"])
        assert sum(s["nav"] for s in ss) == pytest.approx(record["nav"])
        assert sum(s["return_contribution"] for s in ss) == pytest.approx(
            record["return_"]
        )
        if day == P:
            assert ss[0]["rights_subscription_deposit"] == 2500


@pytest.mark.parametrize(
    "changes",
    [
        {"payment_deadline": X},
        {"listing_date": P},
        {"quota_per_share": 0},
        {"subscription_price": -1},
        {"subscription_unit": 0},
    ],
)
def test_incomplete_or_inconsistent_rights_dates_and_terms_require_review(changes):
    with pytest.raises(ValueError):
        issue(**changes)
