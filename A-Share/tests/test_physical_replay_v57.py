from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
import sys
from collections import defaultdict
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quant_research.physical_entitlements import Distribution
from quant_research.rights_subscriptions import RightsIssue
from quant_research.listing_status import ListingRestrictions


def test_unresolved_record_gate_uses_supplementary_dates_and_only_waives_proved_zero_leg():
    from replay_physical_v57 import pending_record_codes

    row = dict(
        code="sh.600000",
        security_id="sh.600000",
        ex_date="2024-01-03",
        record_dates="2024-01-02",
        reason="restructuring_requires_actual_original_holder_allocation",
        cash_component_present=False,
    )
    zero = {(date(2024, 1, 3), "sh.600000")}
    assert not pending_record_codes(pd.DataFrame([row]), defaultdict(set), zero)
    for changes in (
        {"cash_component_present": True},
        {"cash_component_present": None},
        {"reason": "actual_terms_source_conflict"},
    ):
        result = pending_record_codes(
            pd.DataFrame([row | changes]), defaultdict(set), zero
        )
        assert result[date(2024, 1, 2)] == {"sh.600000"}


@pytest.mark.parametrize("label", ["open5d", "close5d"])
@pytest.mark.parametrize("kind", ["distribution", "rights"])
def test_full_physical_replay_independently_reconciles_cash_inventory_claims_and_pnl(
    tmp_path, monkeypatch, label, kind
):
    import replay_physical_v57 as study

    days = [d.date() for d in pd.bdate_range("2024-01-02", periods=12)]
    sid = "sz.000001"
    record, payment, ex, listing = days[2], days[3], days[4], days[5]
    distributions, rights = [], []
    cum_close = 10.25
    if kind == "distribution":
        e = Distribution(
            event_id="ordinary",
            security_id=sid,
            record_date=record,
            ex_date=ex,
            cash_per_share="0.2",
            stock_per_share="0.4",
            pay_date=days[6],
            stock_listing_date=listing,
            stock_credit_date=ex,
            evidence="issuer:test",
        )
        distributions = [e]
        ex_reference = round((10.35 - 0.2) / 1.4, 2)
    else:
        e = RightsIssue(
            event_id="rights",
            security_id=sid,
            record_date=record,
            payment_session=payment,
            payment_deadline=payment,
            ex_date=ex,
            listing_date=listing,
            quota_per_share="0.3",
            subscription_price="4",
            credit_date=ex,
            evidence="issuer:test",
        )
        rights = [e]
        ex_reference = round((cum_close + 0.3 * 4) / 1.3, 2)
    markets, opens = {}, {}
    for i, day in enumerate(days):
        halted = kind == "rights" and day == payment
        p = (
            cum_close
            if halted
            else (10 + i * 0.1 if day < ex else ex_reference + (i - 4) * 0.1)
        )
        previous_close = 9.95 if not i else markets[days[i - 1]][sid].close
        reference = ex_reference if day == ex else previous_close
        opens[day, sid] = p
        markets[day] = {
            sid: SimpleNamespace(
                security_id=sid,
                instrument_id=sid,
                trade_date=day,
                first_trade_date=date(2000, 1, 1),
                is_st=0,
                pre_close=reference,
                open=p,
                close=p if halted else p + 0.05,
                decision_quote=reference if label == "open5d" else p,
                low=p - 0.01,
                high=p + 0.01,
                shares=0 if halted else 1_000_000,
                amount=0 if halted else 1_000_000 * p,
                quote_valid=not halted,
                trades_valid=not halted,
                prefix_zero=halted and label == "close5d",
                sigma=0.02,
                adv=1e8,
                qfq_status="no_trade" if halted else "linked",
                qfq_history_multiplier=reference / previous_close if day == ex else 1,
            )
        }
    monkeypatch.setattr(study, "P", tmp_path)
    (tmp_path / "snapshot.json").write_text("{}")
    monkeypatch.setattr(
        study,
        "CTX",
        dict(
            days=days,
            markets={"open": markets, "close": markets},
            restrictions={
                d: ListingRestrictions(frozenset(), frozenset()) for d in days
            },
            official_open=opens,
            ordinals={d: i for i, d in enumerate(days)},
            previous=dict(zip(days[1:], days[:-1])),
            physical_distributions=distributions,
            physical_rights=rights,
            physical_by_ex={ex: distributions},
            physical_zero=set(),
            physical_pending_R={},
            physical_expected_dates={(ex, sid): {ex}},
            physical_proved_dates={(ex, sid)},
        ),
    )
    monkeypatch.setattr(
        study, "predictions_for", lambda spec: {d: [(sid, 1.0)] for d in days}
    )
    result = study.simulate(
        dict(
            id="toy",
            kind="fit",
            fit_id="toy",
            label=label,
            model="ridge",
            start=str(days[0]),
            weights="equal",
            direction="long",
            risk=0.0,
        )
    )
    assert result["pnl_max_error"] < 0.01
    out = tmp_path / "accounts/toy"
    n = pd.read_parquet(out / "nav.parquet").set_index("trade_date")
    p = pd.read_parquet(out / "positions.parquet")
    f = pd.read_parquet(out / "fills.parquet")
    claims = pd.read_parquet(out / "claims.parquet")
    a = pd.read_parquet(out / "actions.parquet")
    r = pd.read_parquet(out / "rights.parquet")
    ordinary = [] if a.empty else a.to_dict("records")
    subscriptions = [] if r.empty else r.to_dict("records")
    entries = ordinary + subscriptions
    prior_cash, prior_q = 1e8, 0
    for day in days:
        fills = f.loc[f.trade_date.eq(day)]
        signed = np.where(fills.side.eq("buy"), 1, -1)
        cash_flow = float((-signed * fills.notional - fills.fee).sum())
        corporate_cash = sum(
            x.get("cash_delta", 0) for x in entries if x["trade_date"] == day
        )
        assert n.loc[day, "cash"] == pytest.approx(
            prior_cash + cash_flow + corporate_cash, abs=0.02
        )
        current = p.loc[p.trade_date.eq(day)]
        corporate_q = sum(
            0 if pd.isna(x.get("inventory_delta", 0)) else x.get("inventory_delta", 0)
            for x in entries
            if x["trade_date"] == day
        )
        assert (
            current.shares.sum()
            == prior_q + int((signed * fills.shares).sum()) + corporate_q
        )
        c = claims.loc[claims.trade_date.eq(day)]
        claims_value = (
            c.cash_claim + c.stock_claim * c.mark + c.subscription_deposit
        ).sum()
        assert n.loc[day, "nav"] == pytest.approx(
            n.loc[day, "cash"] + current.value.sum() + claims_value, abs=1e-4
        )
        prior_cash, prior_q = n.loc[day, "cash"], current.shares.sum()
    assert not claims.loc[claims.trade_date.eq(ex)].empty
    assert n.loc[days[0], "nav"] == 1e8
    assert (f.signal_date < f.trade_date).all()
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    pd.DataFrame(
        [asdict(x) for x in distributions],
        columns=[
            "event_id",
            "security_id",
            "record_date",
            "ex_date",
            "pay_date",
            "stock_listing_date",
            "stock_credit_date",
            "cash_per_share",
            "stock_per_share",
            "evidence",
        ],
    ).to_parquet(inputs / "distributions_working.parquet", index=False)
    rights_rows = [
        {
            k: str(v) if isinstance(v, date) else v
            for k, v in dict(
                asdict(x), actual_quota_per_share=x.quota_per_share
            ).items()
        }
        for x in rights
    ]
    pd.DataFrame(
        rights_rows,
        columns=[
            "event_id",
            "security_id",
            "record_date",
            "payment_session",
            "payment_deadline",
            "ex_date",
            "listing_date",
            "actual_quota_per_share",
            "subscription_price",
            "evidence",
            "subscription_unit",
        ],
    ).to_parquet(inputs / "rights_working.parquet", index=False)
    from audit_physical_replay_v57 import audit

    assert audit(out)["status"] == "PASSED_WORKING_PHYSICAL_ACCOUNTING"
    ss = pd.read_parquet(out / "sleeves.parquet")
    np.testing.assert_allclose(
        ss.groupby("trade_date").nav.sum(), n.nav, atol=1e-4, rtol=0
    )
    np.testing.assert_allclose(
        ss.groupby("trade_date").return_contribution.sum(),
        n["return"],
        atol=1e-10,
        rtol=0,
    )
    if label == "open5d":
        reservations = pd.read_parquet(out / "opening_reservations.parquet")
        assert not reservations.same_auction_sale_proceeds_used.any()
        for day, group in reservations.groupby("trade_date"):
            previous_cash = (
                1e8 if day == days[0] else n.loc[days[days.index(day) - 1], "cash"]
            )
            preopen = sum(
                x.get("cash_delta", 0)
                for x in subscriptions
                if x["trade_date"] == day and x["phase"] == "rights_payment"
            )
            assert group.initial_cash.iloc[0] == pytest.approx(
                previous_cash + preopen, abs=0.02
            )


def test_preorder_valuation_does_not_read_eventual_daily_trade_status(monkeypatch):
    import replay_physical_v57 as study

    day = date(2024, 6, 19)
    sid = "sh.600000"
    e = Distribution(
        event_id="x",
        security_id=sid,
        record_date=day - timedelta(days=1),
        ex_date=day,
        cash_per_share=".2",
        stock_per_share=".4",
        pay_date=day,
        stock_listing_date=day,
        evidence="issuer:test",
    )
    monkeypatch.setattr(
        study, "CTX", dict(physical_by_ex={day: [e]}, physical_rights=[])
    )
    account = SimpleNamespace(
        clock="open", economic_positions=lambda: {sid: 100}, rights=None
    )
    # No qfq_status/close/realized-volume field is supplied at all.
    row = SimpleNamespace(decision_quote=10, prefix_zero=False)
    marks = study.suspension_action_marks(account, {sid: row}, {sid: 10}, day)
    assert marks[sid] == pytest.approx(7.0)
