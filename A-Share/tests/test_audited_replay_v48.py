"""New kernel must preserve ordinary order accounting and gate unit normalization."""

from datetime import datetime, time
from dataclasses import replace
import importlib
import pandas as pd
import pytest
from quant_research.scheduled_long_replay_v48 import (
    ScheduledLongReplayV48,
    ReferenceAction,
)
from quant_research.scheduled_long_replay import Signal

BASE = importlib.import_module("test_scheduled_execution")


@pytest.mark.parametrize(
    "name",
    [
        "test_opening_pnl_uses_old_inventory_then_new_inventory_and_initial_cash",
        "test_tail_purchase_includes_fill_to_same_day_close_pnl",
        "test_partial_entry_expiry_and_blocked_exit_retry_do_not_extend_horizon",
        "test_cash_fees_and_shared_capacity_reconcile",
        "test_verified_cash_dividend_is_not_inferred_from_opening_drop",
        "test_unverified_drop_does_not_generate_stock_or_cash",
        "test_total_return_is_nav_weighted_not_average_of_sleeve_percentages",
        "test_terminated_position_still_has_daily_pnl_record",
        "test_small_exit_notional_cannot_overdraw_cash_to_pay_minimum_commission",
    ],
)
def test_new_kernel_preserves_core_accounting(monkeypatch, name):
    monkeypatch.setattr(BASE, "ScheduledLongReplay", ScheduledLongReplayV48)
    getattr(BASE, name)()


@pytest.mark.parametrize("mode", ["open", "tail"])
def test_new_kernel_randomized_parity(monkeypatch, mode):
    monkeypatch.setattr(BASE, "ScheduledLongReplay", ScheduledLongReplayV48)
    BASE.test_randomized_partial_fills_missing_quotes_and_pnl_conservation(mode)


def test_reference_proxy_has_explicit_evidence_and_preserves_value_at_reference():
    e = ScheduledLongReplayV48(
        BASE.DAYS, BASE.settings(), capital=100000, horizon=5, mode="tail"
    )
    e.step(0, {BASE.SID: BASE.quote(0, kind="tail")})
    e.step(1, {BASE.SID: BASE.quote(1, kind="tail")}, BASE.signal(0))
    before = e.nav
    event = ReferenceAction(
        "dividend",
        BASE.SID,
        9.0,
        datetime.combine(BASE.DAYS[2].date(), time(9)),
        "independent_dividend_terms",
    )
    r = e.step(
        2,
        {BASE.SID: BASE.quote(2, opening=9, closing=9, price=9, kind="tail")},
        reference_actions=[event],
    )
    assert r["nav"] == float(before) and len(e.reference_events) == 1
    assert (
        r["receivables"] == 0
    )  # declared price-return proxy, not a fabricated actual dividend
    assert e.cohorts[0][0].timeline.exit == 6


def test_unverified_reference_event_is_blocked():
    e = ScheduledLongReplayV48(
        BASE.DAYS, BASE.settings(), capital=100000, horizon=5, mode="tail"
    )
    e.step(0, {BASE.SID: BASE.quote(0, kind="tail")})
    event = ReferenceAction(
        "bad",
        BASE.SID,
        9.0,
        datetime.combine(BASE.DAYS[1].date(), time(9)),
        "no evidence",
        False,
    )
    with pytest.raises(ValueError):
        e.step(1, {BASE.SID: BASE.quote(1, kind="tail")}, reference_actions=[event])


def test_explicit_closure_writes_off_missing_ticker_without_a_sale():
    e = ScheduledLongReplayV48(
        BASE.DAYS, BASE.settings(), capital=100000, horizon=5, mode="tail"
    )
    e.step(0, {BASE.SID: BASE.quote(0, kind="tail")})
    e.step(1, {BASE.SID: BASE.quote(1, kind="tail")}, BASE.signal(0))
    shares = e.fills[0]["filled"]
    q = replace(
        BASE.quote(2, kind="tail"),
        close=0,
        bar=None,
        delisted=True,
        no_buy=True,
        no_sell=True,
    )
    r = e.step(2, {BASE.SID: q})
    assert r["nav"] == pytest.approx(100000 - 10 * shares)
    assert len(e.fills) == 1
