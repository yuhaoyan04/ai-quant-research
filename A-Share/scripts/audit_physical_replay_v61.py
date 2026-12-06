"""Independent reconciliation of saved raw-price positions, claims and cash.

This accepts working account arithmetic only. It does not freeze the source
registry, prove historical borrow supply, or select portfolio parameters.
"""

import argparse
from bisect import bisect_left
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_entitlement_registry_v56 import load_registry
from build_rights_registry_v56 import load_rights
from quant_research.share_exchanges import load_exchanges
from quant_research.ingest import ROOT
from quant_research.research_review import digest, verify_cached_bundle
from fit_rich_factor_study import write_json


def audit(path):
    path = Path(path)
    root = path.parent.parent
    receipt = json.loads((path / "receipt.json").read_text())
    verify_cached_bundle(path, receipt)
    assert receipt["provisional"] and not receipt["holdout_accessed"]
    assert receipt["snapshot_sha256"] == digest(root / "snapshot.json")
    n = pd.read_parquet(path / "nav.parquet").set_index("trade_date")
    pos = pd.read_parquet(path / "positions.parquet")
    fills = pd.read_parquet(path / "fills.parquet")
    claims = pd.read_parquet(path / "claims.parquet")
    actions = pd.read_parquet(path / "actions.parquet")
    rights_entries = pd.read_parquet(path / "rights.parquet")
    sleeves = pd.read_parquet(path / "sleeves.parquet")
    assert n.index.is_unique and n.index.is_monotonic_increasing
    assert str(n.index.max()) < "2025-01-01" and n.nav.iloc[0] == 1e8
    assert np.isfinite(n[["nav", "cash", "return"]]).all().all()
    prior = n.nav.shift().fillna(1e8)
    np.testing.assert_allclose(n["return"], n.nav / prior - 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(pos.value, pos.shares * pos.mark, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(
        pos[[f"sleeve_{i}_shares" for i in range(5)]].sum(axis=1), pos.shares
    )
    equity = pos.groupby("trade_date").value.sum().reindex(n.index, fill_value=0)
    if claims.empty:
        claim_values = pd.Series(0.0, index=n.index)
    else:
        claims["value"] = (
            claims.cash_claim
            + claims.stock_claim * claims.mark
            + claims.subscription_deposit
        )
        claim_values = (
            claims.groupby("trade_date").value.sum().reindex(n.index, fill_value=0)
        )
    np.testing.assert_allclose(n.nav, n.cash + equity + claim_values, atol=1e-4, rtol=0)
    np.testing.assert_allclose(
        sleeves.groupby("trade_date").nav.sum().reindex(n.index),
        n.nav,
        atol=1e-4,
        rtol=0,
    )
    np.testing.assert_allclose(
        sleeves.groupby("trade_date").cash.sum().reindex(n.index),
        n.cash,
        atol=1e-4,
        rtol=0,
    )
    np.testing.assert_allclose(
        sleeves.groupby("trade_date").return_contribution.sum().reindex(n.index),
        n["return"],
        atol=1e-10,
        rtol=0,
    )
    np.testing.assert_allclose(
        n.nav - prior,
        n.overnight_pnl
        + n.intraday_pnl
        + n.corporate_action_pnl
        - n.fees
        - n.borrow_fee,
        atol=0.1,
        rtol=0,
    )
    assert (fills.signal_date < fills.trade_date).all()
    assert (
        pd.to_datetime(fills.reference_at) <= pd.to_datetime(fills.submitted_at)
    ).all()
    assert (pd.to_datetime(fills.submitted_at) <= pd.to_datetime(fills.fill_at)).all()
    expected_clock = "09:25:00" if receipt["spec"]["label"] == "open5d" else "14:55:00"
    assert (
        pd.to_datetime(fills.fill_at).dt.strftime("%H:%M:%S").eq(expected_clock).all()
    )
    np.testing.assert_allclose(
        fills.fee,
        fills.commission + fills.stamp + fills.transfer + fills.fixed_fee,
        atol=0.011,
        rtol=0,
    )
    participation = receipt["spec"].get("participation", 0.05)
    for _, z in fills.groupby(["trade_date", "security_id"]):
        assert z.shares.sum() <= int(participation * z.window_volume.iloc[0])
    frames = [f for f in (actions, rights_entries) if not f.empty]
    flows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    for column in (
        "cash_delta",
        "inventory_delta",
        "cash_claim_delta",
        "stock_claim_delta",
        "deposit_delta",
    ):
        if not flows.empty:
            if column not in flows:
                flows[column] = 0.0
            else:
                flows[column] = flows[column].fillna(0.0)
    cash_by_day = (
        {} if flows.empty else flows.groupby("trade_date").cash_delta.sum().to_dict()
    )
    delivered = (
        {}
        if flows.empty or "inventory_delta" not in flows
        else flows.groupby(["trade_date", "security_id"])
        .inventory_delta.sum()
        .to_dict()
    )
    prev_cash, inventory = 1e8, {}
    days = list(n.index)
    position_map = {
        (r.trade_date, r.security_id): int(r.shares) for r in pos.itertuples()
    }
    positions_by_day = {
        d: {r.security_id: int(r.shares) for r in g.itertuples() if r.shares}
        for d, g in pos.groupby("trade_date")
    }
    for day in days:
        today = fills.loc[fills.trade_date.eq(day)]
        signed = np.where(today.side.eq("buy"), 1, -1)
        trade_cash = float((-signed * today.notional - today.fee).sum())
        assert (
            abs(
                n.loc[day, "cash"]
                - (
                    prev_cash
                    + trade_cash
                    - n.loc[day, "borrow_fee"]
                    + cash_by_day.get(day, 0)
                )
            )
            < 0.03
        )
        for (d, sid), delta in delivered.items():
            if d == day:
                inventory[sid] = inventory.get(sid, 0) + int(delta)
        available = {s: abs(q) for s, q in inventory.items()}
        for r in today.itertuples():
            old = inventory.get(r.security_id, 0)
            assert old == r.old_shares
            if r.kind in {"long_sell", "cover"}:
                assert r.shares <= available.get(r.security_id, 0)
                available[r.security_id] -= r.shares
            new = old + (1 if r.side == "buy" else -1) * r.shares
            assert new == r.new_shares
            inventory[r.security_id] = new
        actual = positions_by_day.get(day, {})
        assert {s: q for s, q in inventory.items() if q} == actual
        prev_cash = n.loc[day, "cash"]
    # Reconstruct record-date ownership, including credited but unlisted shares.
    distributions = load_registry(root / "inputs/distributions_working.parquet")
    rights = load_rights(root / "inputs/rights_working.parquet")
    exchanges=load_exchanges(root / "inputs/share_exchanges.json")
    all_events = {e.event_id: e for e in [*distributions, *rights]}
    all_events.update({e.event_id:e.claim_event() for e in exchanges})
    claim_map = (
        {}
        if claims.empty
        else {(r.trade_date, r.event_id): r for r in claims.itertuples()}
    )
    claims_by_day = (
        {}
        if claims.empty
        else {d: list(g.itertuples()) for d, g in claims.groupby("trade_date")}
    )

    def owned(event):
        if event.record_date < days[0]:
            return 0
        q = position_map.get((event.record_date, event.security_id), 0)
        for r in claims_by_day.get(event.record_date, ()):
            parent = all_events[r.event_id]
            if parent.security_id == event.security_id and r.stock_claim:
                credit = getattr(
                    parent, "stock_credit_date", getattr(parent, "credit_date", None)
                )
                assert (
                    credit is not None
                ), "Overlapping ownership requires actual credit date"
                if credit <= event.record_date:
                    q += int(r.stock_claim)
        return q

    def first_session(day):
        i = bisect_left(days, day)
        return days[i] if i < len(days) else None

    distribution_count = 0

    def claim_at(day, eid):
        r = claim_map.get((day, eid))
        return (
            (0.0, 0, 0.0)
            if r is None
            else (
                float(r.cash_claim),
                int(r.stock_claim),
                float(r.subscription_deposit),
            )
        )

    for e in distributions:
        if not days[0] <= e.ex_date <= days[-1]:
            continue
        q = owned(e)
        rows = (
            actions.loc[actions.event_id.eq(e.event_id)]
            if not actions.empty
            else pd.DataFrame()
        )
        if not q:
            assert rows.empty
            continue
        distribution_count += 1
        accrued = rows.loc[rows.phase.eq("accrue")]
        assert len(accrued) == 1 and accrued.trade_date.iloc[0] == e.ex_date
        cash = (Decimal(q) * e.cash_per_share).quantize(
            Decimal(".01"), rounding=ROUND_HALF_UP
        )
        stock = int(
            (Decimal(q) * e.stock_per_share).to_integral_value(rounding=ROUND_DOWN)
        )
        assert abs(accrued.cash_claim_delta.iloc[0] - float(cash)) < 1e-6
        assert (
            accrued.stock_claim_delta.iloc[0] == stock
            and accrued.record_shares.iloc[0] == q
        )
        paid = rows.loc[rows.phase.eq("cash_payment")]
        if cash and first_session(e.pay_date) is not None:
            assert len(paid) == 1 and paid.trade_date.iloc[0] == first_session(
                e.pay_date
            )
            assert abs(paid.cash_delta.iloc[0] - float(cash)) < 1e-6
        else:
            assert paid.empty
        delivery = rows.loc[rows.phase.eq("stock_delivery")]
        if stock and first_session(e.stock_tradeable_date) is not None:
            assert len(delivery) == 1 and delivery.trade_date.iloc[0] == first_session(
                e.stock_tradeable_date
            )
            assert delivery.inventory_delta.iloc[0] == stock
        else:
            assert delivery.empty
        for day in days:
            actual_cash, actual_stock, actual_deposit = claim_at(day, e.event_id)
            expected_cash = (
                float(cash) if cash and e.ex_date <= day < e.pay_date else 0.0
            )
            expected_stock = (
                stock if stock and e.ex_date <= day < e.stock_tradeable_date else 0
            )
            assert abs(actual_cash - expected_cash) < 1e-6
            assert actual_stock == expected_stock and actual_deposit == 0

    rights_checked = 0
    for e in rights:
        if not days[0] <= e.payment_session <= days[-1]:
            continue
        q = owned(e)
        assert q >= 0, "Borrowed rights require a separate documented contract"
        quota = int(
            (Decimal(q) * e.quota_per_share).to_integral_value(rounding=ROUND_DOWN)
        )
        rows = (
            rights_entries.loc[rights_entries.event_id.eq(e.event_id)]
            if not rights_entries.empty
            else pd.DataFrame()
        )
        assert not rows.empty
        payment = rows.loc[rows.phase.eq("rights_payment")]
        assert len(payment) == 1 and payment.trade_date.iloc[0] == e.payment_session
        paid = payment.iloc[0]
        subscribed = int(paid.subscribed)
        assert paid.eligible_record_shares == q and paid.quota == quota
        assert 0 <= subscribed <= quota and subscribed % e.subscription_unit == 0
        assert paid.unsubscribed == quota - subscribed
        cost = (Decimal(subscribed) * e.subscription_price).quantize(
            Decimal(".01"), rounding=ROUND_HALF_UP
        )
        assert (
            abs(paid.cash_delta + float(cost)) < 0.001
            and abs(paid.deposit_delta - float(cost)) < 0.001
        )
        ex = rows.loc[rows.phase.eq("rights_ex_date")]
        delivery = rows.loc[rows.phase.eq("rights_stock_delivery")]
        if subscribed and e.ex_date <= days[-1]:
            assert len(ex) == 1 and ex.trade_date.iloc[0] == e.ex_date
            assert ex.stock_claim_delta.iloc[0] == subscribed
            assert abs(ex.deposit_delta.iloc[0] + float(cost)) < 0.001
        else:
            assert ex.empty
        if subscribed and e.tradeable_date <= days[-1]:
            assert len(delivery) == 1 and delivery.trade_date.iloc[0] == first_session(
                e.tradeable_date
            )
            assert (
                delivery.inventory_delta.iloc[0] == subscribed
                and delivery.stock_claim_delta.iloc[0] == -subscribed
            )
        else:
            assert delivery.empty
        for day in days:
            cash, stock, deposit = claim_at(day, e.event_id)
            assert cash == 0
            assert stock == (subscribed if e.ex_date <= day < e.tradeable_date else 0)
            assert (
                abs(
                    deposit
                    - (float(cost) if e.payment_session <= day < e.ex_date else 0)
                )
                < 0.001
            )
        rights_checked += 1
    if not rights_entries.empty:
        payments = rights_entries.loc[rights_entries.phase.eq("rights_payment")]
        for day, z in payments.groupby("trade_date"):
            assert z.known_cash_budget.nunique() == 1
            budget = Decimal(str(z.known_cash_budget.iloc[0]))
            demand = sum(
                (
                    Decimal(int(r.quota)) * Decimal(str(r.subscription_price))
                    for r in z.itertuples()
                ),
                Decimal(0),
            )
            fraction = min(Decimal(1), budget / demand) if demand else Decimal(0)
            # Pro-rata integer allocation may add at most one residual unit;
            # actual cash debits may never exceed the pre-order known budget.
            for r in z.itertuples():
                unit = all_events[r.event_id].subscription_unit
                base = (
                    int(
                        (Decimal(int(r.quota)) * fraction / unit).to_integral_value(
                            rounding=ROUND_DOWN
                        )
                    )
                    * unit
                )
                assert r.subscribed in {base, min(int(r.quota), base + unit)}
            assert -z.cash_delta.sum() <= float(budget) + 0.001
    merger_checks=0
    for e in exchanges:
        q=position_map.get((e.record_date,e.source_id),0) if e.record_date>=days[0] else 0
        assert q>=0, "Borrowed merger obligations are not certified"
        rows=actions.loc[actions.event_id.eq(e.event_id)] if not actions.empty else pd.DataFrame()
        if not q:
            assert rows.empty
            continue
        quantity=int((Decimal(int(q))*e.ratio).to_integral_value(rounding=ROUND_DOWN))
        cancelled=rows.loc[rows.phase.eq("exchange_cancel")]
        accrued=rows.loc[rows.phase.eq("exchange_accrue")]
        assert len(cancelled)==len(accrued)==1
        c,a=cancelled.iloc[0],accrued.iloc[0]
        assert c.trade_date==a.trade_date==e.ex_date
        assert c.security_id==e.source_id and int(c.inventory_delta)==-q and c.stock_claim_delta==0
        assert a.security_id==e.target_id and a.inventory_delta==0 and int(a.stock_claim_delta)==quantity
        assert c.cash_delta==a.cash_delta==c.cash_claim_delta==a.cash_claim_delta==0
        assert Decimal(str(a.actual_exchange_ratio))==e.ratio
        assert abs(a.fractional_stock_unallocated-float(Decimal(int(q))*e.ratio-quantity))<1e-12
        assert pos.loc[pos.security_id.eq(e.source_id)&pos.trade_date.ge(e.ex_date),"shares"].eq(0).all()
        delivered_rows=rows.loc[rows.phase.eq("stock_delivery")]
        if quantity and e.listing_date<=days[-1]:
            assert len(delivered_rows)==1 and delivered_rows.trade_date.iloc[0]==e.listing_date
            assert delivered_rows.inventory_delta.iloc[0]==quantity
        else:assert delivered_rows.empty
        raw=pd.read_parquet(ROOT/f"data/processed/a_share_audited_research_v60/daily/year={e.ex_date.year}/data.parquet",
            columns=["trade_date","close","observed_trade"],filters=[("instrument_id","=",e.target_id),
            ("trade_date",">=",pd.Timestamp(e.ex_date)),("trade_date","<",pd.Timestamp(e.listing_date))])
        marks={pd.Timestamp(r.trade_date).date():float(r.close) for r in raw.itertuples() if r.observed_trade}
        for day in days:
            cash,stock,deposit=claim_at(day,e.event_id)
            expected=quantity if e.ex_date<=day<e.listing_date else 0
            assert cash==deposit==0 and stock==expected
            if expected:
                assert day in marks, "A halted acquirer requires a separately proved merger-claim valuation"
                claim=claim_map[day,e.event_id]
                assert claim.security_id==e.target_id and abs(claim.mark-marks[day])<1e-6
        merger_checks+=1
    closures=pd.read_csv(root/"inputs/closure_notices.csv")
    terminal_checks=0
    for e in closures.itertuples():
        day=pd.to_datetime(pos.trade_date)
        chosen=pos.loc[pos.security_id.eq(e.security_id)&day.gt(pd.Timestamp(e.published_on))
            &day.ge(pd.Timestamp(e.closed_on))&pos.shares.gt(0)]
        assert chosen.mark.eq(0).all() and chosen.value.eq(0).all()
        terminal_checks+=len(chosen)
    if receipt["spec"]["label"] == "open5d":
        reservations = pd.read_parquet(path / "opening_reservations.parquet")
        assert not reservations.same_auction_sale_proceeds_used.any()
        for day, z in reservations.groupby("trade_date"):
            previous_cash = (
                1e8 if day == days[0] else n.loc[days[days.index(day) - 1], "cash"]
            )
            preopen = 0.0
            if not flows.empty:
                # Ordinary same-day dividends are EOD; past-calendar-day cash
                # payments and rights subscription debits precede the auction.
                zflow = flows.loc[flows.trade_date.eq(day)]
                for r in zflow.to_dict("records"):
                    if r["phase"] == "rights_payment" or (
                        r["phase"] == "cash_payment"
                        and pd.Timestamp(r["pay_date"]).date() < day
                    ):
                        preopen += r["cash_delta"]
            expected = previous_cash - n.loc[day, "borrow_fee"] + preopen
            assert abs(z.initial_cash.iloc[0] - expected) < 0.03
            assert z.reserved_total_cash.sum() <= expected + 0.001
        check = fills.loc[~fills.kind.eq("long_sell")].merge(
            reservations[["trade_date", "security_id", "kind", "allowed"]],
            on=["trade_date", "security_id", "kind"],
            validate="one_to_one",
        )
        assert (
            len(check) == len(fills.loc[~fills.kind.eq("long_sell")])
            and check.shares.le(check.allowed).all()
        )
    result = dict(
        status="PASSED_WORKING_PHYSICAL_ACCOUNTING",
        account=path.name,
        days=len(n),
        fills=len(fills),
        distributions_checked=distribution_count,
        rights_entries=len(rights_entries),
        rights_subscriptions_checked=rights_checked,
        share_exchanges_checked=merger_checks,
        terminal_position_rows_checked=terminal_checks,
        known_financial_delisting_values_checked=True,
        base_arithmetic_source_sha256=digest(__file__),
        prior_arithmetic_reference_sha256=digest(ROOT/"scripts/audit_physical_replay_v57.py"),
        source_sha256=digest(__file__),
        receipt_sha256=digest(path / "receipt.json"),
        holdout_accessed=False,
        primary_performance_accepted=False,
        rights_allocation_and_borrow_contract_review_complete=False,
    )
    write_json(path / "physical_accounting_acceptance.json", result)
    print(result, flush=True)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("account", type=Path)
    audit(ap.parse_args().account)
