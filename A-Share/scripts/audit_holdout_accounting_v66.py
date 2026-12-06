"""Independent reconciliation of saved raw-price positions, claims and cash.

This accepts working account arithmetic only. It does not freeze the source
registry, prove historical borrow supply, or select portfolio parameters.
"""

import argparse
from datetime import date, timedelta
from dateutil.relativedelta import relativedelta
from bisect import bisect_left
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP, ROUND_FLOOR, localcontext
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_entitlement_registry_v56 import load_registry
from build_rights_registry_v56 import load_rights
from authorized_share_exchanges_v66 import load_exchanges
from quant_research.ingest import ROOT
from quant_research.research_review import digest, verify_cached_bundle
from fit_rich_factor_study import write_json

RAW=None

def load_raw_context():
    global RAW
    if RAW is None:
        frame=pd.read_parquet(ROOT/'data/processed/a_share_final_holdout_v66/final_evaluation/market.parquet',
            columns=['trade_date','security_id','close','qfq_status'],filters=[('clock','=','close')])
        assert pd.to_datetime(frame.trade_date).max()<pd.Timestamp('2026-11-26')
        RAW={(pd.Timestamp(r.trade_date).date(),r.security_id):(r.close,r.qfq_status) for r in frame.itertuples()}


def official_rights_reference(e):
    frame=pd.read_parquet(ROOT/f'data/processed/a_share_final_holdout_v66/daily_final/year={e.ex_date.year}/data.parquet',
        columns=['pre_close'],filters=[('security_id','=',e.security_id),('trade_date','=',pd.Timestamp(e.ex_date))])
    assert len(frame)==1 and np.isfinite(frame.pre_close.iloc[0]) and frame.pre_close.iloc[0]>0
    return float(frame.pre_close.iloc[0])


def audit_financing(path,n,pos,claims,fills,actions,rights,starts,exchanges):
    """Rebuild charged quantities, ACT/360 interest and frozen proceeds separately."""
    load_raw_context()
    funding=pd.read_parquet(path/'borrow.parquet').set_index('trade_date')
    detail=pd.read_parquet(path/'borrow_positions.parquet')
    assert funding.index.equals(n.index)
    days=list(n.index);rate=float(json.loads((path/'receipt.json').read_text())['spec'].get('borrow_rate',.08))
    short_enabled=json.loads((path/'receipt.json').read_text())['spec']['direction']!='long'
    rate=rate if short_enabled else 0.
    claims_by_day={} if claims.empty else {d:g for d,g in claims.groupby('trade_date')}
    pos_by_day={d:g for d,g in pos.groupby('trade_date')}
    fills_by_day={d:g for d,g in fills.groupby('trade_date')}
    valuations=pd.read_parquet(path/'valuation_marks.parquet')
    valuation={} if valuations.empty else {(r.trade_date,r.security_id):r.mark for r in valuations.itertuples()}
    costs={} if detail.empty else {key:g for key,g in detail.groupby(['trade_date','phase'])}
    state_marks={(r.trade_date,r.security_id):r.mark for r in pos.itertuples()}
    if not claims.empty:
        state_marks.update({(r.trade_date,r.security_id):r.mark for r in claims.itertuples() if r.stock_claim<0})
    frozen={};checks=0;loan_dates={}
    for index,day in enumerate(days):
        previous=days[index-1] if index else None
        gap=0 if previous is None else max(0,(day-previous).days-1)
        prior_q={}
        if previous is not None:
            g=pos_by_day.get(previous)
            if g is not None:prior_q={r.security_id:-int(r.shares) for r in g.itertuples() if r.shares<0}
            g=claims_by_day.get(previous)
            if g is not None:
                for r in g.itertuples():
                    if r.stock_claim<0:prior_q[r.security_id]=prior_q.get(r.security_id,0)-int(r.stock_claim)
        current_q={s:-int(q) for s,q in starts[day].items() if q<0}
        g=claims_by_day.get(day)
        if g is not None:
            for r in g.itertuples():
                if r.stock_claim<0:current_q[r.security_id]=current_q.get(r.security_id,0)-int(r.stock_claim)
        today=fills_by_day.get(day,pd.DataFrame())
        if not today.empty:
            for r in today.loc[today.kind.eq('short_open')].itertuples():current_q[r.security_id]=current_q.get(r.security_id,0)+int(r.shares)
        if not actions.empty:
            for row in actions.loc[actions.trade_date.eq(day)&actions.phase.eq('stock_delivery')].to_dict('records'):
                if row.get('inventory_delta',0)<0 and row.get('old_shares',0)>0:
                    retired=min(row['old_shares'],-row['inventory_delta'])
                    assert row['implicit_borrow_repaid']==retired
                    current_q[row['security_id']]=current_q.get(row['security_id'],0)+int(retired)
        gap_loans=dict(loan_dates)
        for e in exchanges:
            if day==e.ex_date and e.source_id in loan_dates:
                old=loan_dates.pop(e.source_id)
                loan_dates[e.target_id]=min(old,loan_dates.get(e.target_id,old))
        daily_loans=dict(loan_dates)
        for sid in current_q:daily_loans.setdefault(sid,day);loan_dates.setdefault(sid,day)
        if not today.empty:
            claim_short={r.security_id for r in claims_by_day.get(day,pd.DataFrame()).itertuples() if r.stock_claim<0}
            for r in today.itertuples():
                if r.kind=='short_open':loan_dates.setdefault(r.security_id,day)
                elif r.kind=='cover' and r.new_shares>=0 and r.security_id not in claim_short:loan_dates.pop(r.security_id,None)
        end_short={r.security_id for r in pos_by_day.get(day,pd.DataFrame()).itertuples() if r.shares<0}
        end_short|={r.security_id for r in claims_by_day.get(day,pd.DataFrame()).itertuples() if r.stock_claim<0}
        loan_dates={s:d for s,d in loan_dates.items() if s in end_short}
        phase_fees={}
        for phase,quantities,dt in (('non_session_gap',prior_q,gap),('session_including_return_day',current_q,1)):
            actual=costs.get((day,phase),pd.DataFrame())
            assert set(actual.security_id if not actual.empty else ())==set(quantities),(day,phase,'borrow quantity universe')
            numerators=[];late_numerators=[]
            for r in actual.itertuples():
                sid=r.security_id
                assert r.charged_shares==quantities[sid] and r.calendar_days==dt and r.day_count_basis==360
                assert abs(r.annual_rate-rate)<1e-12 and r.fee>=0
                if phase=='non_session_gap':mark=state_marks[previous,sid]
                else:
                    raw,status=RAW.get((day,sid),(np.nan,'no_trade'))
                    mark=raw if np.isfinite(raw) and raw>0 and status!='no_trade' else valuation.get((day,sid),state_marks.get((day,sid),state_marks.get((previous,sid))))
                assert mark is not None and abs(r.raw_mark-mark)<1e-7,(day,sid,'borrow raw mark',r.raw_mark,mark)
                with localcontext() as ctx:
                    ctx.prec=64
                    numerator=Decimal(str(mark))*quantities[sid]*Decimal(str(rate))*dt
                    exact=numerator/360
                opened=(gap_loans if phase=='non_session_gap' else daily_loans)[sid]
                due=opened+relativedelta(months=6)
                charged_dates=[day-timedelta(days=k) for k in range(1,dt+1)] if phase=='non_session_gap' else [day]
                late=sum(d>due for d in charged_dates)
                assert r.loan_opened_on==opened and r.contract_due_on==due
                assert r.overdue_calendar_days==late and Decimal(str(r.late_daily_rate))==Decimal('.0005')
                with localcontext() as ctx:
                    ctx.prec=64
                    late_amount=Decimal(str(mark))*quantities[sid]*Decimal('.0005')*late
                assert abs(Decimal(str(r.normal_fee))-exact)<=Decimal('.01001')
                assert abs(Decimal(str(r.late_fee))-late_amount)<=Decimal('.01001')
                assert abs(r.fee-r.normal_fee-r.late_fee)<1e-8
                numerators.append(numerator);late_numerators.append(late_amount);checks+=1
            with localcontext() as ctx:
                ctx.prec=64
                expected=(sum(numerators,Decimal(0))/360).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)+sum(late_numerators,Decimal(0)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
            assert abs(float(expected)-(0 if actual.empty else actual.fee.sum()))<1e-7
            phase_fees[phase]=float(expected)
        assert abs(funding.loc[day,'fee_at_begin']-phase_fees['non_session_gap'])<1e-7
        assert abs(funding.loc[day,'fee_at_eod']-phase_fees['session_including_return_day'])<1e-7
        assert abs(n.loc[day,'borrow_fee']-sum(phase_fees.values()))<1e-7
        for frame in (actions,rights):
            if frame.empty:continue
            for r in frame.loc[frame.trade_date.eq(day)].to_dict('records'):
                if r.get('cash_delta',0)<0 and r['phase'] in {'cash_payment','borrowed_rights_compensation'}:
                    release=min(frozen.get(r['security_id'],0),-r['cash_delta'])
                    assert abs(float(r['restricted_release'])-release)<1e-7
                    frozen[r['security_id']]=frozen.get(r['security_id'],0)-release
                if r['phase']=='stock_delivery':
                    for e in exchanges:
                        if r['event_id']==e.event_id and r['inventory_delta']<0:
                            old_proceeds=frozen.pop(e.source_id,0)
                            repaid=min(max(0,r.get('old_shares',0)),-r['inventory_delta'])
                            release=old_proceeds*repaid/(-r['inventory_delta'])
                            assert abs(r.get('implicit_restricted_release',0)-release)<1e-7
                            frozen[e.target_id]=frozen.get(e.target_id,0)+old_proceeds-release
        if not today.empty:
            for r in today.itertuples():
                if r.kind=='short_open':frozen[r.security_id]=frozen.get(r.security_id,0)+r.notional
                elif r.kind=='cover':frozen[r.security_id]=frozen.get(r.security_id,0)*max(0,(-r.old_shares-r.shares)/(-r.old_shares))
        assert abs(sum(frozen.values())-n.loc[day,'restricted_proceeds'])<1e-5
        margin=1.2 if day>=date(2024,7,22) else 1.
        assert abs(n.loc[day,'cash_margin']-margin*n.loc[day,'short_liability'])<1e-5
        assert abs(n.loc[day,'free_cash']-(n.loc[day,'cash']-sum(frozen.values())-n.loc[day,'cash_margin']))<1e-5
    return dict(stock_day_phase_costs=checks,ACT_360=True,return_day_charged=True,
                calendar_gap_checked=True,raw_marks_checked=True,restricted_proceeds_reconciled=True,
                six_calendar_month_due_dates_checked=True,late_penalties_checked=True)


def audit(path):
    path = Path(path)
    root = path.parent.parent
    receipt = json.loads((path / "receipt.json").read_text())
    verify_cached_bundle(path, receipt)
    assert receipt["provisional"] and receipt["holdout_accessed"]
    assert receipt["snapshot_sha256"] == digest(root / "snapshot.json")
    n = pd.read_parquet(path / "nav.parquet").set_index("trade_date")
    pos = pd.read_parquet(path / "positions.parquet")
    fills = pd.read_parquet(path / "fills.parquet")
    claims = pd.read_parquet(path / "claims.parquet")
    actions = pd.read_parquet(path / "actions.parquet")
    rights_entries = pd.read_parquet(path / "rights.parquet")
    sleeves = pd.read_parquet(path / "sleeves.parquet")
    assert n.index.is_unique and n.index.is_monotonic_increasing
    assert str(n.index.max()) < "2026-11-26" and n.nav.iloc[0] == 1e8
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
    inventory_before_trades={}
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
        inventory_before_trades[day]=dict(inventory)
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
            (Decimal(q) * e.stock_per_share).to_integral_value(rounding=ROUND_FLOOR if q<0 else ROUND_DOWN)
        )
        assert abs(accrued.cash_claim_delta.iloc[0] - float(cash)) < 1e-6
        assert (
            accrued.stock_claim_delta.iloc[0] == stock
            and accrued.record_shares.iloc[0] == q
        )
        paid = rows.loc[rows.phase.eq("cash_payment")]
        settlement=e.ex_date if q<0 else e.pay_date
        if cash and first_session(settlement) is not None:
            assert len(paid) == 1 and paid.trade_date.iloc[0] == first_session(
                settlement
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
                float(cash) if cash and e.ex_date <= day < settlement else 0.0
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
        signed_q=q
        q=max(0,q)
        quota = int(
            (Decimal(q) * e.quota_per_share).to_integral_value(rounding=ROUND_DOWN)
        )
        rows = (
            rights_entries.loc[rights_entries.event_id.eq(e.event_id)]
            if not rights_entries.empty
            else pd.DataFrame()
        )
        assert not rows.empty
        compensation=rows.loc[rows.phase.eq("borrowed_rights_compensation")]
        if signed_q<0 and e.ex_date<=days[-1]:
            assert len(compensation)==1 and compensation.trade_date.iloc[0]==e.ex_date
            row=compensation.iloc[0]
            expected_ref=official_rights_reference(e)
            record=float(pos.loc[pos.trade_date.eq(e.record_date)&pos.security_id.eq(e.security_id),"mark"].iloc[0])
            expected=(Decimal(signed_q)*max(Decimal(0),Decimal(str(record))-Decimal(str(expected_ref)))).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
            assert int(row.record_shares)==signed_q and abs(float(row.record_close)-record)<1e-9
            assert abs(float(row.official_ex_reference)-expected_ref)<1e-9
            assert abs(row.cash_delta-float(expected))<1e-9
        else:assert compensation.empty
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
        # A conditional stock-loan contract transfers the successor obligation.
        rows=actions.loc[actions.event_id.eq(e.event_id)] if not actions.empty else pd.DataFrame()
        if not q:
            assert rows.empty
            continue
        quantity=int((Decimal(int(q))*e.ratio).to_integral_value(rounding=ROUND_FLOOR if q<0 else ROUND_DOWN))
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
        raw=pd.read_parquet(ROOT/f"data/processed/a_share_final_holdout_v66/daily_final/year={e.ex_date.year}/data.parquet",
            columns=["trade_date","close","observed_trade"],filters=[("instrument_id","=",e.target_id),
            ("trade_date",">=",pd.Timestamp(e.ex_date)),("trade_date","<",pd.Timestamp(e.listing_date))])
        marks={pd.Timestamp(r.trade_date).date():float(r.close) for r in raw.itertuples() if r.observed_trade}
        for day in days:
            cash,stock,deposit=claim_at(day,e.event_id)
            expected=quantity if e.ex_date<=day<e.listing_date else 0
            assert cash==deposit==0 and stock==expected
            if expected:
                if day not in marks:
                    valuation=json.loads((root/'inputs/exchange_valuation.json').read_text())['events'][e.event_id]
                    assert valuation['basis'].startswith('last_observed_source_raw_close')
                    assert date.fromisoformat(valuation['source_close_date'])<e.ex_date
                    source=pd.read_parquet(ROOT/f"data/processed/a_share_final_holdout_v66/daily_final/year={e.ex_date.year}/data.parquet",
                        columns=['trade_date','close','observed_trade'],filters=[('security_id','=',e.source_id),('trade_date','<',pd.Timestamp(e.ex_date))])
                    source=source.loc[source.observed_trade].sort_values('trade_date').iloc[-1]
                    assert source.trade_date.date()==date.fromisoformat(valuation['source_close_date'])
                    assert source.close==valuation['source_raw_close']
                    mark=float(Decimal(str(source.close))/e.ratio)
                    assert abs(mark-valuation['price'])<1e-9
                else:mark=marks[day]
                claim=claim_map[day,e.event_id]
                assert claim.security_id==e.target_id and abs(claim.mark-mark)<1e-6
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
                    if r["phase"] in {"rights_payment","borrowed_rights_compensation"} or (
                        r["phase"] == "cash_payment"
                        and (r["cash_delta"]<0 or pd.Timestamp(r["pay_date"]).date() < day)
                    ):
                        preopen += r["cash_delta"]
            funding=pd.read_parquet(path/"borrow.parquet").set_index("trade_date")
            expected = previous_cash - funding.loc[day,"fee_at_begin"] + preopen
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
    financing=audit_financing(path,n,pos,claims,fills,actions,rights_entries,inventory_before_trades,exchanges)
    result = dict(
        financing_checks=financing,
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
        prior_arithmetic_reference_sha256=digest(ROOT/"scripts/audit_strategy_account_v62.py"),
        source_sha256=digest(__file__),
        receipt_sha256=digest(path / "receipt.json"),
        holdout_accessed=True,
        primary_performance_accepted=False,
        rights_allocation_and_borrow_contract_review_complete=True,
        historical_borrow_inventory_observed=False,
        contract_scenario_only=True,
    )
    write_json(path / "physical_accounting_acceptance.json", result)
    print(result, flush=True)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("account", type=Path)
    audit(ap.parse_args().account)
