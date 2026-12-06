"""Physical replay: unchanged matching rules plus explicit cross-security consideration.

All results remain provisional until the entitlement registry and the independent
saved-ledger audit pass. Corporate cash/shares never use reference-price ratios.
"""

import argparse
from collections import defaultdict
from dataclasses import replace
from datetime import date, time
import json
import os
import re
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

if __name__ == "__main__":
    os.environ["PAIRED_RESEARCH_CONFIG"] = "config/end_to_end_v60.yaml"
from replay_end_to_end_v51 import (
    CTX,
    setup as setup_clocks,
    planning_price,
    predictions_for,
    weights_for,
    observed_bar,
    band,
    choose,
    metrics,
    reserve_opening_intents,
)
from research_end_to_end_v51 import task_id
from capacity_account_v64 import CapacityAccount as PhysicalAccount
from build_entitlement_registry_v56 import load_registry
from build_rights_registry_v56 import load_rights
from quant_research.short_entitlements import SignedExchangeSleeves as PhysicalSleeves
from quant_research.share_exchanges import cancel_exchanged_targets
from borrow_capacity_v64 import predictions_for, portfolio_weights, prepare_sleeve, eligible, expand_selection, cap_and_balance_targets
from long_leg_risk_v65 import long_ranking
from quant_research.intraday_backtest import load_settings, dec, child_size
from quant_research.research_review import digest, verify_cached_bundle
from quant_research.ingest import ROOT
from fit_rich_factor_study import write_json

BASE = ROOT / "data/processed/a_share_final_holdout_v66"
EVIDENCE = ROOT / "data/processed/a_share_entitlements_v61"
P = BASE


class NeedsEntitlementEvidence(ValueError):
    pass


def pending_record_codes(pending, record_dates, zero_keys):
    result = defaultdict(set)
    for r in pending.itertuples():
        # A primary-reviewed zero reorganisation leg is already accounted for.
        # It cannot waive a separate positive cash component on the same day.
        if (
            r.reason == "restructuring_requires_actual_original_holder_allocation"
            and (date.fromisoformat(r.ex_date), getattr(r, "security_id", None))
            in zero_keys
            and getattr(r, "cash_component_present", None) == False
        ):
            continue
        dates = set(record_dates[r.code, r.ex_date])
        dates.update(
            re.findall(r"\d{4}-\d{2}-\d{2}", str(getattr(r, "record_dates", "")))
        )
        for record in dates:
            if len(record) == 10:
                result[date.fromisoformat(record)].add(r.code)
    return result


def setup():
    raise RuntimeError("Use replay_final_holdout_v66.setup to bind the repaired data, forecasts and share exchanges")


def aggregate_targets(targets, rows, marks, day, *, short_enabled):
    if short_enabled:
        return cap_and_balance_targets(targets, rows, marks, day)
    return {sid: sum(t.get(sid, 0) for t in targets)
            for sid in set().union(*(set(t) for t in targets))}


def physical_action_proved(day, sid, row):
    if getattr(row, 'qfq_status', '') == 'unconfirmed_action_break':
        # A reference-price equation and the actual allocation are separate
        # evidence chains. An unresolved reference remains a factor/label
        # segment break, but a fully reconciled EX-date allocation can still
        # be accounted in raw shares/cash. Missing R calendars stay blocking.
        return ((day, sid) in CTX['physical_zero'] or
                (day, sid) in CTX['physical_proved_dates'])
    required=CTX['physical_expected_dates'].get((day,row.instrument_id),set())
    return bool(required) and all((ex,sid) in CTX['physical_proved_dates'] for ex in required)


def check_record_readiness(account, rows, day):
    missing = CTX["physical_pending_R"].get(day, set())
    for sid, q in account.economic_positions().items():
        row = rows.get(sid)
        if q and row is not None and row.instrument_id in missing:
            raise NeedsEntitlementEvidence(
                f"Held record-date entitlement requires review: {day} {sid}"
            )


def adjust_physical_targets(targets, book, day, rights_entries):
    # Same-day legs share an original-share base: add bonus ratios, do not
    # compound separate legs or use the exchange's virtual reference ratio.
    bonus = defaultdict(float)
    for e in CTX["physical_by_ex"].get(day, ()):
        bonus[e.security_id] += float(e.stock_per_share)
    for sid, b in bonus.items():
        if b:
            for target in targets:
                if sid in target:
                    target[sid] = int(target[sid] * (1 + b))
    for row in rights_entries:
        if row["phase"] == "rights_ex_date":
            q = book.stock_claims[row["event_id"]]
            for i, target in enumerate(targets):
                sid = row["security_id"]
                if target.get(sid, 0) > 0:
                    target[sid] += int(q[i])


def suspension_action_marks(account, rows, previous_marks, day):
    """Known-term fallback before the execution window, never a fill price.

    A stale cum-dividend quote plus new cash/shares would invent wealth. On a
    suspended ordinary distribution, carry a theoretical ex mark derived only
    from yesterday's mark and verified actual D/b. Resume at observed raw quotes.
    Rights use an issuance reference and need separate proof if still suspended.
    """
    combined = defaultdict(lambda: [0.0, 0.0])
    for e in CTX["physical_by_ex"].get(day, ()):
        if e.security_id in account.economic_positions():
            combined[e.security_id][0] += float(e.cash_per_share)
            combined[e.security_id][1] += float(e.stock_per_share)
    result = {}
    for sid, (cash, bonus) in combined.items():
        if sid not in previous_marks:
            raise NeedsEntitlementEvidence("Missing known suspended pre-action mark")
        price = (previous_marks[sid] - cash) / (1 + bonus)
        if not np.isfinite(price) or price <= 0:
            raise NeedsEntitlementEvidence(
                "Suspended action needs an explicit official valuation reference"
            )
        row = rows.get(sid)
        quote = planning_price(row)
        # Before an opening order only published preclose is known. Before a
        # tail order prefix_zero refers strictly to volume through 14:45.
        # Today's eventual trade status/close is deliberately not inspected.
        old_quote_is_stale = (
            quote is not None
            and abs(quote - previous_marks[sid]) < 0.005
            and abs(price - previous_marks[sid]) > 0.011
            and (account.clock == "open" or row is None or bool(row.prefix_zero))
        )
        if quote is None or old_quote_is_stale:
            result[sid] = price
    for e in CTX["physical_rights"]:
        if e.ex_date == day and account.rights.subscribed.get(e.event_id, 0):
            row = rows.get(e.security_id)
            quote = planning_price(row)
            old = previous_marks.get(e.security_id)
            if quote is None or (
                old is not None
                and abs(quote - old) < 0.005
                and (account.clock == "open" or bool(row.prefix_zero))
            ):
                raise NeedsEntitlementEvidence(
                    "Suspended rights ex-day requires the actual issued-ratio reference"
                )
    return result


def simulate(spec):
    out = P / "accounts" / spec["id"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "receipt.json").exists():
        receipt = json.loads((out / "receipt.json").read_text())
        verify_cached_bundle(out, receipt)
        assert (
            receipt["spec"] == spec
        ), "Cached account uses a different portfolio specification"
        assert receipt["snapshot_sha256"] == digest(
            P / "snapshot.json"
        ), "Cached account uses a different input or implementation snapshot"
        return receipt["result"]
    scores = predictions_for(spec)
    clock = "open" if spec["label"] == "open5d" else "close"
    start = spec.get("start", date(2020, 1, 1))
    if isinstance(start, str):
        start = date.fromisoformat(start)
    days = [d for d in CTX["days"] if d >= start]
    participation = spec.get("participation", 0.05)
    settings = replace(
        load_settings(path=ROOT / "config/final_holdout_fees_v66.yaml", slippage="vwap_with_impact"),
        max_participation=dec(participation),
        reuse_sell_cash=True,
        average_fill_price=True,
        split_parent_orders=True,
        fee_scope="child",
        half_spread_tick_floor=dec(0.5),
        volatility_impact_coefficient=dec(spec.get("impact_coefficient", 0.5)),
    )
    direction = spec.get("direction", "long")
    long, short = {"long": (0.99, 0), "short": (0, 0.99), "long_short": (0.495, 0.495)}[
        direction
    ]
    a = PhysicalAccount(
        settings,
        capital=1e8,
        borrow_rate=spec.get("borrow_rate",0.08) if short else 0,
        rights_ex_references=CTX["rights_ex_references"],
        margin_ratio=1,
        execution_mode="strict",
        clock=clock,
        official_open=CTX["official_open"],
        distributions=CTX["physical_distributions"],
        rights_issues=CTX["physical_rights"],
        exchanges=CTX["share_exchanges"],
        exchange_references=CTX["exchange_references"],
        opening_basis=spec.get("opening_basis", "official"),
        participation=participation,
    )
    book = PhysicalSleeves(
        1e8, CTX["physical_distributions"], rights_issues=CTX["physical_rights"], exchanges=CTX["share_exchanges"]
    )
    targets = [{} for _ in range(5)]
    members = [{1: [], -1: []} for _ in range(5)]
    origins = [None] * 5
    nav, position_rows, sleeve_rows, plans = [], [], [], []
    unconfirmed_events = []
    opening_reservations = []
    claim_rows = []
    valuation_rows = []
    carried_marks, carried_cum_quotes = {}, {}
    ordinary_cursor = rights_cursor = 0
    count = 0
    previous = {}
    for day in days:
        before = a.economic_positions()
        start_prices = dict(a.prices)
        a.begin(day)
        cancel_exchanged_targets(targets, CTX["share_exchanges"], day)
        rows = CTX["markets"][clock][day]
        status = CTX["restrictions"][day]
        ordinary_start = ordinary_cursor
        rights_start = rights_cursor
        book.apply_entitlements(a.entitlements.entries[ordinary_cursor:])
        ordinary_cursor = len(a.entitlements.entries)
        book.apply_rights(a.rights.entries[rights_cursor:])
        rights_cursor = len(a.rights.entries)
        adjust_physical_targets(targets, book, day, a.rights.entries[rights_start:])
        for sid, q in before.items():
            r = rows.get(sid)
            if r is not None and (
                getattr(r, "qfq_status", "") == "unconfirmed_action_break"
                or (
                    getattr(r, "qfq_status", "") == "linked"
                    and abs(getattr(r, "qfq_history_multiplier", 1) - 1) > 1e-10
                )
            ):
                covered=physical_action_proved(day,sid,r)
                if not covered:
                    raise NeedsEntitlementEvidence(
                        f"Held action has no physical allocation proof: {day} {sid}"
                    )
        modeled_marks = suspension_action_marks(a, rows, start_prices, day)
        for sid, price in carried_marks.items():
            row = rows.get(sid)
            quote = planning_price(row)
            no_fresh_known_quote = (
                clock == "open" or row is None or bool(row.prefix_zero)
            )
            if no_fresh_known_quote and (
                quote is None or abs(quote - carried_cum_quotes[sid]) < 0.005
            ):
                modeled_marks.setdefault(sid, price)
        marks = {
            sid: modeled_marks.get(sid, planning_price(rows.get(sid)) or p)
            for sid, p in a.prices.items()
        }
        for sid, price in modeled_marks.items():
            valuation_rows.append(
                dict(
                    trade_date=day,
                    security_id=sid,
                    mark=price,
                    basis="verified_actual_terms_suspension_ex_mark",
                    observed_trade=False,
                )
            )
        signal = CTX["previous"].get(day)
        short_allowed=set()
        ranking = scores.get(signal) if signal is not None and signal >= start else None
        if ranking is not None:
            ranked = [
                s
                for s, v in ranking
                if s not in status.no_buy
                and s in rows
                and rows[s].is_st == 0
                and planning_price(rows[s]) is not None
                and not bool(rows[s].prefix_zero)
                and (
                    not spec.get("adv_floor_cny", 0)
                    or np.isfinite(rows[s].adv)
                    and rows[s].adv >= spec["adv_floor_cny"]
                )
            ]
            low = list(reversed(ranked))
            values = dict(ranking)
            long_ranked,long_values=long_ranking(ranked,values,rows,signal,spec)
            refresh = count % 5
            count += 1
            capital = a.net_asset_value(marks)
            names_per_leg = spec.get("names_total",200) // (int(long > 0) + int(short > 0))
            expired=a.expired_loans(day)
            short_candidates=[s for s in ranked if s not in expired]
            if spec.get("short_pool","liquid")=="liquid":
                liquid=sorted([s for s in ranked if np.isfinite(rows[s].adv) and rows[s].adv>=5e7],key=lambda s:(-rows[s].adv,s))[:1000]
                liquid=set(liquid);short_candidates=[s for s in short_candidates if s in liquid]
            short_candidates=[s for s in short_candidates if eligible(s,rows[s],day)]
            short_allowed=set(short_candidates)
            low=list(reversed(short_candidates))
            new = {}
            old_target = targets[refresh]
            prepare_sleeve(targets,refresh)
            for sign, candidates, budget in [(1, long_ranked, long), (-1, low, short)]:
                old = [
                    s
                    for s in members[refresh][sign]
                    if a.positions.get(s, 0) * sign > 0
                ]
                selected = (
                    choose(candidates, old, count=names_per_leg, keep=int(spec.get("retain_multiple",2) * names_per_leg))
                    if budget
                    else []
                )
                # Opposite legs must not select the same security in a small pool.
                selected = [s for s in selected if s not in new]
                if sign<0 and budget:
                    selected=expand_selection(selected,candidates,set(new),rows,day,capital*budget/5,names_per_leg)
                members[refresh][sign] = selected
                w = portfolio_weights(
                    selected, long_values if sign>0 else values, rows, spec.get("weights", "equal"), sign,old_target,capital*budget/5
                )
                for sid, weight in zip(selected, w):
                    r = rows[sid]
                    p = planning_price(r)
                    marks[sid] = modeled_marks.get(sid, p)
                    q = child_size(
                        r.instrument_id,
                        "buy",
                        int(capital * budget / 5 * weight / p),
                        0,
                        parent=True,
                    )
                    prior = sign * old_target.get(sid, 0)
                    if prior > 0 and abs(q - prior) <= spec.get("resize_band",.1) * prior:
                        q = prior
                    if q:
                        new[sid] = sign * q
            targets[refresh] = new
            origins[refresh] = signal
        risky = status.no_buy | {
            s for s in a.economic_positions() if s in rows and rows[s].is_st != 0
        }
        for sleeve in targets:
            for sid in list(sleeve):
                if sid in risky or sid in status.closed or (sleeve[sid]<0 and (sid in a.expired_loans(day))):
                    sleeve.pop(sid)
        desired = {}
        for sleeve in targets:
            for sid, q in sleeve.items():
                desired[sid] = desired.get(sid, 0) + q
        for sid in desired:
            p = planning_price(rows.get(sid))
            if p:
                marks[sid] = modeled_marks.get(sid, p)
        desired=aggregate_targets(targets,rows,marks,day,short_enabled=bool(short))
        capital = a.net_asset_value(marks)
        funding = sum(abs(q) * marks.get(s, 0) * (a.margin_ratio if q<0 else 1.) for s, q in desired.items())
        scale = min(1, 0.99 * capital / funding) if funding > 0 else 1
        if scale < 1:
            desired = {}
            for sleeve in targets:
                for sid, q in list(sleeve.items()):
                    sleeve[sid] = int(q * scale)
                    desired[sid] = desired.get(sid, 0) + sleeve[sid]
        trades = []
        economic = a.economic_positions()
        for sid in sorted(set(desired) | set(economic)):
            old, target = economic.get(sid, 0), desired.get(sid, 0)
            p = planning_price(rows.get(sid))
            if p is None or sid in status.closed:
                continue
            marks[sid] = modeled_marks.get(sid, p)
            if old > 0 and target < old:
                trades.append((0, sid, "long_sell", old - max(0, target), p))
            if old < 0 and target > old:
                trades.append((1, sid, "cover", min(0, target) - old, p))
            if target < min(0, old):
                trades.append((2, sid, "short_open", min(0, old) - target, p))
            if target > max(0, old):
                trades.append((3, sid, "long_buy", target - max(0, old), p))
        if clock == "open":
            intents = []
            for _, sid, kind, q, p in sorted(trades):
                row = rows[sid]
                limits = band(row, previous.get(sid), CTX["ordinals"])
                intents.append(
                    dict(
                        security_id=sid,
                        instrument_id=row.instrument_id,
                        kind=kind,
                        quantity=q,
                        upper_limit=None if limits is None else limits[1],
                        reference=p,
                        signal=signal,
                    )
                )
            a.opening_quantity_caps, reservations = reserve_opening_intents(
                a, intents, marks
            )
            opening_reservations.extend(reservations)
        marks = MappingProxyType(marks)
        a.prepare_marks(marks)
        fillstart = len(a.fills)
        for _, sid, kind, q, p in sorted(trades):
            r = rows[sid]
            if kind=='short_open' and sid not in short_allowed:
                a.events.append(dict(trade_date=day,security_id=sid,kind=kind,requested=q,filled=0,reason='short_pool_or_loan_expiry'))
                continue
            if (
                signal is None
                or kind in {"long_buy", "short_open"}
                and (sid in risky or r.is_st != 0)
            ):
                continue
            # Realized bar existence/capacity is an execution outcome, never a
            # reason to replace an unavailable selected stock by another one.
            bar = observed_bar(
                r,
                previous.get(sid),
                time(9, 35) if clock == "open" else time(14, 55),
                halted=False,
                session_ordinals=CTX["ordinals"],
            )
            if bar is not None:
                bar = replace(
                    bar,
                    daily_volatility=float(r.sigma),
                    average_daily_amount=float(r.adv) if np.isfinite(r.adv) else 0,
                )
            n = len(a.fills)
            a.execute(sid, r.instrument_id, kind, q, p, bar, signal=signal, marks=marks)
            if len(a.fills) > n:
                a.fills[-1]["intent_origin_date"] = min(
                    [
                        origins[i]
                        for i, t in enumerate(targets)
                        if sid in t and origins[i] is not None
                    ]
                    or [signal]
                )
        closing = {
            s: float(rows[s].close)
            for s in set(a.economic_positions())|set(a.daily_loan_quantities)
            if s in rows and np.isfinite(rows[s].close) and rows[s].close > 0
        }
        # End-of-day nontrading status is used only after matching, for NAV.
        # Once trading resumes, its actual close replaces the carried estimate.
        for sid in a.economic_positions():
            row = rows.get(sid)
            if row is None or getattr(row, "qfq_status", "") == "no_trade":
                closing[sid] = modeled_marks.get(sid, a.prices.get(sid))
                if closing[sid] is not None:
                    carried_marks[sid] = closing[sid]
                    carried_cum_quotes.setdefault(
                        sid, start_prices.get(sid, closing[sid])
                    )
            else:
                carried_marks.pop(sid, None)
                carried_cum_quotes.pop(sid, None)
        check_record_readiness(a, rows, day)
        record = a.close(closing, status.closed)
        for sid in status.closed:
            carried_marks.pop(sid, None)
            carried_cum_quotes.pop(sid, None)
        book.apply_entitlements(a.entitlements.entries[ordinary_cursor:])
        ordinary_cursor = len(a.entitlements.entries)
        book.apply_rights(a.rights.entries[rights_cursor:])
        rights_cursor = len(a.rights.entries)
        fills = a.fills[fillstart:]
        names = (
            set(before)
            | set(a.economic_positions())
            | {f["security_id"] for f in fills}
        )
        opens = {
            s: (
                modeled_marks[s]
                if s in modeled_marks
                and (
                    rows.get(s) is None
                    or getattr(rows[s], "qfq_status", "") == "no_trade"
                )
                else CTX["official_open"].get(
                    (day, s), start_prices.get(s, a.prices.get(s, 0))
                )
            )
            for s in names
        }
        end = {
            s: a.prices.get(s, closing.get(s, start_prices.get(s, 0))) for s in names
        }
        overnight = sum(before.get(s, 0) * (opens[s] - start_prices[s]) for s in before)
        intraday = sum(before.get(s, 0) * (end[s] - opens[s]) for s in before)
        intraday += sum(
            (1 if f["side"] == "buy" else -1)
            * f["shares"]
            * (end[f["security_id"]] - f["fill_price"])
            for f in fills
        )
        fees = sum(f["fee"] for f in fills)
        pnl = record["nav"] - (nav[-1]["nav"] if nav else 1e8)
        corporate = 0.0
        for entry in [
            *a.entitlements.entries[ordinary_start:ordinary_cursor],
            *a.rights.entries[rights_start:rights_cursor],
        ]:
            sid = entry["security_id"]
            quantity = entry.get("stock_claim_delta", 0) + entry.get(
                "inventory_delta", 0
            )
            corporate += (
                entry.get("cash_delta", 0)
                + entry.get("cash_claim_delta", 0)
                + entry.get("deposit_delta", 0)
                + quantity * end.get(sid, a.prices.get(sid, 0))
            )
        residual = pnl - (overnight + intraday + corporate - fees - a.borrow_cost)
        assert abs(residual) < 0.1, (day, residual)
        transfer = {
            s: (
                opens[s]
                if clock == "open"
                else modeled_marks.get(
                    s, planning_price(rows.get(s)) or start_prices.get(s, end[s])
                )
            )
            for s in names
        }
        book.reconcile(a.positions, targets, transfer, a.cash)
        book.capture_record(day)
        ss = book.close(a.prices, record["nav"])
        assert (
            abs(sum(s["return_contribution"] for s in ss) - record["return_"]) < 1e-10
        )
        for row in ss:
            sleeve_rows.append(dict(trade_date=day, **row))
        record.update(
            turnover=sum(f["notional"] for f in fills) / max(capital, 1),
            fees=fees,
            slippage=sum(f["slippage"] for f in fills),
            orders=len(trades),
            fills=len(fills),
            planning_scale=scale,
            overnight_pnl=overnight,
            intraday_pnl=intraday,
            corporate_action_pnl=corporate,
            pnl_residual=residual,
            margin_deficit=max(0, -record["free_cash"]),
            expired_loans=len(a.expired_loans(day)&set(a.short_quantities())),
            oldest_loan_days=max(((day-first).days for first in a.loan_start.values()),default=0),
            signal_date=signal,
        )
        nav.append(record)
        for sid, q in a.positions.items():
            position_rows.append(
                dict(
                    trade_date=day,
                    security_id=sid,
                    shares=q,
                    mark=a.prices[sid],
                    value=q * a.prices[sid],
                    **{
                        f"sleeve_{i}_shares": s.get(sid, 0)
                        for i, s in enumerate(book.inventory)
                    },
                )
            )
        plans.append(
            dict(
                trade_date=day,
                signal_date=signal,
                desired_gross=sum(abs(q) * marks.get(s, 0) for s, q in desired.items()),
                scale=scale,
                **{f"sleeve_{i}_signal": s for i, s in enumerate(origins)},
            )
        )
        for eid in set(a.entitlements.cash_claims) | set(a.entitlements.stock_claims):
            event = a.entitlements.events_by_id[eid]
            claim_rows.append(
                dict(
                    trade_date=day,
                    event_id=eid,
                    security_id=event.security_id,
                    cash_claim=float(a.entitlements.cash_claims.get(eid, 0)),
                    stock_claim=a.entitlements.stock_claims.get(eid, 0),
                    subscription_deposit=0.0,
                    mark=a.prices.get(event.security_id, 0),
                    kind="distribution",
                )
            )
        for eid in set(a.rights.stock_claims) | set(a.rights.deposits):
            event = a.rights.issues[eid]
            claim_rows.append(
                dict(
                    trade_date=day,
                    event_id=eid,
                    security_id=event.security_id,
                    cash_claim=0.0,
                    stock_claim=a.rights.stock_claims.get(eid, 0),
                    subscription_deposit=float(a.rights.deposits.get(eid, 0)),
                    mark=a.prices.get(event.security_id, 0),
                    kind="rights",
                )
            )
        previous = rows
    frames = dict(
        nav=pd.DataFrame(nav).rename(columns={"return_": "return"}),
        positions=pd.DataFrame(position_rows),
        fills=pd.DataFrame(a.fills),
        events=pd.DataFrame(a.events),
        actions=pd.DataFrame(a.entitlements.entries),
        rights=pd.DataFrame(a.rights.entries),
        claims=pd.DataFrame(claim_rows),
        valuation_marks=pd.DataFrame(valuation_rows),
        borrow=pd.DataFrame(a.funding),
        borrow_positions=pd.DataFrame(a.borrow_allocations),
        sleeves=pd.DataFrame(sleeve_rows),
        plans=pd.DataFrame(plans),
        unconfirmed_events=pd.DataFrame(unconfirmed_events),
        opening_reservations=pd.DataFrame(opening_reservations),
    )
    for name, frame in frames.items():
        frame.to_parquet(out / f"{name}.parquet", index=False)
    n = frames["nav"]
    stat = metrics(
        n["return"].to_numpy(), (n.trade_date.iloc[-1] - n.trade_date.iloc[0]).days
    )
    result = dict(
        **spec,
        **stat,
        mean_gross=float(n.gross_exposure.iloc[20:].mean()),
        mean_long=float(n.long_weight.iloc[20:].mean()),
        mean_short=float(n.short_weight.iloc[20:].mean()),
        annual_turnover=float(n.turnover.mean() * 252),
        fees=float(n.fees.sum()),
        borrow=float(n.borrow_fee.sum()),
        short_dividends=float(-sum(r.get("cash_delta",0) for r in a.entitlements.entries if r["phase"]=="cash_payment" and r.get("cash_delta",0)<0)),
        short_rights=float(-sum(r.get("cash_delta",0) for r in a.rights.entries if r["phase"]=="borrowed_rights_compensation")),
        slippage=float(n.slippage.sum()),
        margin_deficit_days=int(n.margin_deficit.gt(0.02).sum()),
        max_margin_deficit=float(n.margin_deficit.max()),
        expired_loan_days=int(n.expired_loans.gt(0).sum()),
        pnl_max_error=float(n.pnl_residual.abs().max()),
        unresolved_closed_shorts=int(n.unresolved_closed_shorts.iloc[-1]),
        unconfirmed_held_events=len(unconfirmed_events),
    )
    write_json(
        out / "receipt.json",
        dict(
            result=result,
            spec=spec,
            holdout_accessed=True,
            source_sha256=digest(__file__),
            provisional=True,
            snapshot_sha256=digest(P / "snapshot.json"),
            files={f.name: digest(f) for f in out.glob("*.parquet")},
        ),
    )
    print("Replay", spec["id"], f"Sharpe {stat['sharpe']:.3f}", flush=True)
    return result


def smoke_specs():
    result = []
    for label in ("close5d", "open5d"):
        for model in ("ridge", "xgb"):
            t = (
                label,
                model,
                "rank",
                "median",
                "2010-01-01",
                "2024-01-01",
                "2025-01-01",
                "core",
            )
            result.append(
                dict(
                    id=task_id(t),
                    fit_id=task_id(t),
                    kind="fit",
                    label=label,
                    model=model,
                    x="rank",
                    y="median",
                    group="physical_smoke",
                    start="2024-01-01",
                    cut="2024-01-01",
                    weights="equal",
                    direction="long",
                    risk=0.0,
                )
            )
    return result


def attempt(spec):
    try:
        return dict(
            status="REPLAY_COMPLETE_PENDING_INDEPENDENT_AUDIT", result=simulate(spec)
        )
    except (NeedsEntitlementEvidence, ValueError) as error:
        # Keep incomplete data/contract/mark cases in a review queue. Never
        # discard the stock or present a truncated account as performance.
        out = P / "accounts" / spec["id"]
        out.mkdir(parents=True, exist_ok=True)
        record = dict(
            status="REQUIRES_REVIEW_NO_PERFORMANCE",
            spec=spec,
            error=str(error),
            holdout_accessed=True,
            provisional=True,
        )
        write_json(out / "pending_review.json", record)
        print("Physical review needed", spec["id"], str(error), flush=True)
        return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if not args.smoke:
        ap.error(
            "Only the four matched working-account smoke replays are enabled until physical-ledger acceptance"
        )
    setup()
    specs = smoke_specs()
    write_json(
        P / "smoke_plan.json",
        dict(
            specs=specs,
            holdout_accessed=True,
            provisional=True,
            source_sha256=digest(__file__),
        ),
    )
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        results = list(pool.map(attempt, specs))
    write_json(
        P / "smoke_status.json",
        dict(
            results=results,
            provisional=True,
            holdout_accessed=True,
            primary_performance_accepted=False,
        ),
    )


if __name__ == "__main__":
    main()
