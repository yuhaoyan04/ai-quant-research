from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from physical_account_v56 import PhysicalAccount
from quant_research.physical_entitlements import Distribution, PhysicalEntitlements
from quant_research.intraday_backtest import load_settings, Bar

R = date(2024, 6, 18)
X = R + timedelta(days=1)
L = R + timedelta(days=2)
P = R + timedelta(days=3)
SID = "sh.600519"


def distribution(**changes):
    fields = dict(
        event_id="issuer-document:event1",
        security_id=SID,
        record_date=R,
        ex_date=X,
        pay_date=P,
        stock_listing_date=L,
        cash_per_share=Decimal("0.2"),
        stock_per_share=Decimal("0.4"),
        evidence="issuer-pdf:sha256:test",
    )
    return Distribution(**(fields | changes))


def account(event=None, capital=10000):
    return PhysicalAccount(
        load_settings(slippage="vwap_with_impact"),
        distributions=[event or distribution()],
        capital=capital,
        execution_mode="ideal",
    )


def held(a, q=100, price=10):
    a.begin(R)
    a.positions[SID] = q
    a.prices[SID] = price
    a.cash -= q * price
    return a.close({SID: price})


def test_record_holding_entitled_after_original_shares_are_sold():
    a = account()
    held(a)
    a.begin(X)
    assert a.positions == {SID: 100}
    assert a.available == {SID: 100}  # Forty bonus shares are still locked.
    assert a.entitlements.stock_claims == {"issuer-document:event1": 40}
    assert a.entitlements.cash_value() == 20
    # An ex-date exit sells only the original shares; receivables survive it.
    a.positions.clear()
    a.cash += 100 * 7
    n = a.close({SID: 7})
    assert n["nav"] == 10000
    assert n["cash"] == 9700
    assert n["stock_receivable_value"] == 280
    a.begin(L)
    assert a.positions[SID] == 40
    assert a.available[SID] == 40
    assert a.close({SID: 7})["nav"] == 10000
    a.begin(P)
    assert a.cash == 9700  # Same-day dividend does not fund the auction.
    n = a.close({SID: 7})
    assert n["cash"] == 9720 and n["nav"] == 10000
    assert a.entitlements.settle_eod() == 0  # No duplicate payment.


def test_ex_date_buyer_has_no_old_shareholder_entitlement():
    a = account()
    a.begin(R)
    a.close({})
    a.begin(X)
    a.positions[SID] = 100
    a.prices[SID] = 7
    a.cash -= 700
    a.close({SID: 7})
    assert not a.entitlements.cash_claims and not a.entitlements.stock_claims
    a.begin(L)
    assert a.positions[SID] == 100


def test_record_day_buyer_counts_and_record_day_seller_does_not():
    for q in (0, 100):
        book = PhysicalEntitlements([distribution()])
        book.begin(R, {})
        book.capture_record({SID: q})
        book.begin(X, {})
        assert book.cash_value() == q * 0.2


def test_actual_ratio_replaces_virtual_reference_ratio():
    a = account(capital=20000)
    held(a, 1000, 14.28)
    a.begin(X)
    assert a.positions[SID] == 1000
    # Reference-price ratios are not an account input and cannot invent shares.
    assert a.entitlements.stock_claims["issuer-document:event1"] == 400
    assert a.net_asset_value({SID: 10}) == pytest.approx(a.cash + 14000 + 200)
    with pytest.raises(RuntimeError, match="forbidden"):
        a.apply_action(SID, 10.2)


def test_cash_wealth_is_additive_not_reference_price_reinvestment():
    a = account(distribution(cash_per_share=10, stock_per_share=0), capital=10000)
    held(a, 100, 100)
    a.begin(X)
    n = a.close({SID: 99})
    assert a.positions[SID] == 100
    assert n["nav"] == 10900
    assert n["return_"] == pytest.approx(0.09)
    assert a.cash == 0  # The dividend is still a receivable.


def test_short_manufactured_dividend_survives_cover():
    a = account(distribution(stock_per_share=0), capital=10000)
    held(a, -100, 10)
    a.begin(X)
    assert a.entitlements.cash_value() == -20
    assert a.entitlements.cash_obligations() == 20
    # Covering the stock does not erase the recorded manufactured dividend.
    a.positions.clear()
    a.cash -= 980
    n = a.close({SID: 9.8})
    assert n["nav"] == 10000
    a.begin(L)
    a.close({})
    a.begin(P)
    n = a.close({})
    assert n["cash"] == 10000 and n["nav"] == 10000


def test_short_bonus_liability_survives_cover_and_delisting_is_not_free_profit():
    a = account(distribution(cash_per_share=0), capital=10000)
    held(a, -100, 14)
    a.begin(X)
    a.positions.clear()
    a.cash -= 1000
    n = a.close({SID: 10})
    assert n["stock_distribution_liability"] == 400
    assert n["nav"] == 10000
    # A missing/delisted price cannot value a pending short distribution at 0.
    a.begin(L)
    assert a.positions[SID] == -40
    n = a.close({}, closed={SID})
    assert n["nav"] == 10000 and n["short_liability"] == 400


@pytest.mark.parametrize(
    "changes",
    [
        {"pay_date": None},
        {"stock_listing_date": None},
        {"pay_date": R},
        {"record_date": X},
        {"terms_basis": "total_capital_virtual_reference"},
        {"cash_per_share": float("nan")},
        {"stock_per_share": -0.1},
    ],
)
def test_incomplete_or_virtual_terms_cannot_enter_account(changes):
    with pytest.raises(ValueError):
        distribution(**changes)


def test_missing_record_capture_and_skipped_ex_session_are_detected():
    b = PhysicalEntitlements([distribution()])
    b.begin(R, {})
    with pytest.raises(ValueError, match="capture"):
        b.begin(X, {})
    b.capture_record({SID: 100})
    with pytest.raises(ValueError, match="Missed ex-date"):
        b.begin(L, {})


def test_fractional_share_approximation_is_explicit_and_signed():
    for sign in (1, -1):
        b = PhysicalEntitlements([distribution(stock_per_share="0.333333")])
        b.begin(R, {})
        b.capture_record({SID: sign * 100})
        _, events = b.begin(X, {})
        assert events[0]["stock_claim_delta"] == sign * 33
        assert events[0]["fractional_stock_unallocated"] == pytest.approx(sign * 0.3333)


def test_cash_receivable_survives_underlying_delisting():
    a = account(distribution(stock_per_share=0))
    held(a)
    a.begin(X)
    n = a.close({}, closed={SID})
    assert n["long_value"] == 0 and n["nav"] == 9020
    a.begin(L)
    a.close({}, closed={SID})
    a.begin(P)
    assert a.close({}, closed={SID})["cash"] == 9020


def test_starting_after_record_date_does_not_invent_entitlements():
    a = account()
    a.begin(X)
    assert not a.entitlements.entries
    assert a.close({})["nav"] == 10000


def test_new_same_day_stock_buys_do_not_become_sellable_with_bonus_delivery():
    a = account(distribution(stock_listing_date=X))
    held(a)
    a.begin(X)
    assert a.available[SID] == 140
    a.positions[SID] += 100  # Execution adds buys without changing availability.
    assert a.available[SID] == 140


def test_physical_sleeves_keep_record_owners_after_internal_reallocation():
    from quant_research.physical_sleeves import PhysicalSleeves

    e = distribution()
    a = account(e)
    book = PhysicalSleeves(10000, [e])
    a.begin(R)
    a.positions[SID] = 100
    a.prices[SID] = 10
    a.cash -= 1000
    book.reconcile(a.positions, [{SID: 100}, {}, {}, {}, {}], {SID: 10}, a.cash)
    book.capture_record(R)
    record = a.close({SID: 10})
    book.close(a.prices, record["nav"])
    cursor = 0
    for day, price in [(X, 7), (L, 7), (P, 7)]:
        a.begin(day)
        book.apply_entitlements(a.entitlements.entries[cursor:])
        cursor = len(a.entitlements.entries)
        # Another sleeve now wants all original inventory. Claims remain owned
        # by sleeve 0, which was the record-date shareholder.
        book.reconcile(a.positions, [{}, {SID: 140}, {}, {}, {}], {SID: price}, a.cash)
        n = a.close({SID: price})
        book.apply_entitlements(a.entitlements.entries[cursor:])
        cursor = len(a.entitlements.entries)
        book.capture_record(day)
        ss = book.close(a.prices, n["nav"])
        assert sum(s["nav"] for s in ss) == pytest.approx(n["nav"])
        assert sum(s["return_contribution"] for s in ss) == pytest.approx(n["return_"])
        if day == X:
            assert ss[0]["cash_receivable"] == 20
            assert ss[0]["stock_receivable"] == 280
            assert ss[1]["cash_receivable"] == 0
    assert not book.cash_claims and not book.stock_claims


def test_strict_execution_cannot_sell_locked_bonus_and_keeps_partial_remainder():
    a = PhysicalAccount(
        load_settings(slippage="vwap_with_impact"),
        distributions=[distribution()],
        capital=10000,
        execution_mode="strict",
        clock="close",
    )
    held(a)
    a.begin(X)
    b = Bar(
        SID,
        SID,
        datetime.combine(X, time(14, 55)),
        1000000,
        7000000,
        6.9,
        7.1,
        True,
        True,
        6,
        8,
        False,
        False,
        0.02,
        1e8,
    )
    filled = a.execute(SID, SID, "long_sell", 140, 7, b, signal=R, marks={SID: 7})
    assert filled == 100
    assert not a.positions
    assert a.economic_positions() == {SID: 40}
    assert a.entitlements.stock_claims["issuer-document:event1"] == 40
    assert a.fills[0]["fee"] > 0
    a.close({SID: 7})
    a.begin(L)
    assert a.available[SID] == 40 and a.positions[SID] == 40


def test_opening_auction_cannot_spend_a_dividend_receivable():
    from quant_research.auction_funding import reserve_opening_intents

    a = account(
        distribution(cash_per_share=1, stock_per_share=0, pay_date=X), capital=1000
    )
    held(a, 100, 10)
    a.begin(X)
    assert a.entitlements.cash_value() == 100 and a.cash == 0
    caps, records = reserve_opening_intents(
        a,
        [
            dict(
                security_id=SID,
                instrument_id=SID,
                kind="long_buy",
                quantity=100,
                upper_limit=10,
                reference=9,
                signal=R,
            )
        ],
        {SID: 9},
    )
    assert caps[SID, "long_buy"] == 0
    assert records[0]["initial_cash"] == 0
    assert a.close({SID: 9})["cash"] == 100


def test_opposite_short_cannot_be_opened_against_locked_bonus():
    a = account()
    held(a)
    a.begin(X)
    a.positions.clear()
    assert (
        a.execute(SID, SID, "short_open", 100, 7, None, signal=R, marks={SID: 7}) == 0
    )
    assert a.events[-1]["reason"] == "opposite_locked_distribution_pending"


def test_share_credit_and_listing_are_separate_and_both_must_have_arrived():
    a = account(distribution(stock_credit_date=P))
    held(a)
    a.begin(X)
    a.close({SID: 7})
    a.begin(L)
    assert a.positions[SID] == 100  # Listing alone cannot deliver uncredited stock.
    assert a.close({SID: 7})["stock_receivable_value"] == 280
    a.begin(P)
    assert a.positions[SID] == 140


def test_complementary_sources_fill_dates_but_credit_is_never_called_listing():
    from build_entitlement_registry_v56 import reconcile

    common = dict(
        code=SID,
        dividOperateDate=str(X),
        dividRegistDate=str(R),
        dividCashPsBeforeTax="0.2",
        dividStocksPs="0.4",
        dividReserveToStockPs="0",
    )
    a = dict(
        common,
        dividPayDate=str(P),
        stock_credit_date=str(X),
        source_path="cninfo:example",
    )
    b = dict(common, dividStockMarketDate=str(L), source_path="sina:example")
    e = reconcile([a, b], [], SID)
    assert e.pay_date == P and e.stock_listing_date == L and e.stock_credit_date == X
    with pytest.raises(ValueError, match="listing date"):
        reconcile([a], [], SID)
    with pytest.raises(ValueError, match="conflicting_dividPayDate"):
        reconcile([a, dict(b, dividPayDate=str(L))], [], SID)
    with pytest.raises(ValueError, match="actual_terms_source_conflict"):
        reconcile([a, dict(b, dividStocksPs="0.3")], [], SID)


@pytest.mark.parametrize("credit_known", [True, False])
def test_unlisted_but_credited_shares_qualify_for_subsequent_record_date(credit_known):
    e1 = distribution(
        stock_credit_date=X if credit_known else None, stock_listing_date=P
    )
    e2 = distribution(
        event_id="next-dividend",
        record_date=L,
        ex_date=P,
        cash_per_share=1,
        stock_per_share=0,
        pay_date=P,
    )
    a = PhysicalAccount(
        load_settings(slippage="vwap_with_impact"),
        distributions=[e1, e2],
        capital=10000,
        execution_mode="ideal",
    )
    held(a)
    a.begin(X)
    a.close({SID: 7})
    a.begin(L)
    assert a.positions[SID] == 100 and a.economic_positions()[SID] == 140
    if not credit_known:
        with pytest.raises(ValueError, match="credit date"):
            a.close({SID: 7})
    else:
        a.close({SID: 7})
        assert a.entitlements.snapshots[e2.event_id] == 140
        a.begin(P)
        assert a.close({SID: 7})["cash"] == 9160  # 9000 initial cash +20+140.
