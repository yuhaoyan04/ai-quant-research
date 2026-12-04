"""Versioned v48 accounting kernel; v47 source and receipts stay immutable.

Identical order economics; daily execution PnL attribution is indexed once,
then explicit evidence-approved reference-return events normalize inventory.
"""

from datetime import datetime, time
from math import isfinite
from decimal import Decimal
from dataclasses import dataclass, replace
import pandas as pd
import numpy as np
from quant_research.intraday_backtest import (
    Replay,
    Order,
    Bar,
    child_size,
    dec,
    money,
    bar_reference,
    ZERO,
)
from quant_research.execution_timeline import HoldingTimeline
from quant_research.scheduled_long_replay import Cohort, Signal, SessionQuote


class ScheduledLongReplayV48:
    def __init__(
        self,
        calendar,
        settings,
        *,
        capital=1e8,
        horizon=5,
        mode="tail",
        entry_retry_sessions=1,
        reuse_auction_sell_cash=False,
    ):
        if (
            not isinstance(horizon, int)
            or not isfinite(capital)
            or capital <= 0
            or mode not in {"tail", "open", "open_proxy"}
            or horizon < 1
            or not 1 <= entry_retry_sessions <= horizon
        ):
            raise ValueError("Invalid execution clock or retry horizon")
        self.days = pd.DatetimeIndex(pd.to_datetime(calendar))
        if (
            not len(self.days)
            or self.days.has_duplicates
            or not self.days.is_monotonic_increasing
            or self.days.max() >= pd.Timestamp("2025-01-01")
        ):
            raise ValueError("Ordered research-only calendar required")
        self.mode, self.horizon, self.retry = mode, horizon, entry_retry_sessions
        self.reuse_auction_sell_cash = reuse_auction_sell_cash
        self.pricer = Replay(settings)
        self.cash = [money(dec(capital) / horizon) for _ in range(horizon)]
        self.cash[-1] = money(dec(capital)) - sum(self.cash[:-1])
        self.initial = sum(self.cash)
        self.nav = self.initial
        self.cohorts = [[] for _ in range(horizon)]
        self.receivables = []
        self.prices = {}
        self.actions_seen = set()
        self.fills, self.orders, self.positions, self.bridges, self.sleeves = (
            [],
            [],
            [],
            [],
            [],
        )
        self.next_session = 0
        self.intents = []

    def _value(self, sleeve, marks):
        value = self.cash[sleeve] + sum(
            r["amount"] for r in self.receivables if r["sleeve"] == sleeve
        )
        for c in self.cohorts[sleeve]:
            for sid, q in c.positions.items():
                if sid not in marks:
                    raise ValueError(f"Missing mark for held security {sid}")
                value += dec(marks[sid]) * q
        return value

    def _all_value(self, marks):
        return sum(self._value(s, marks) for s in range(self.horizon))

    def _execute(
        self, index, sleeve, cohort, sid, side, requested, quote, used, budget
    ):
        day = self.days[index].date()
        submitted = datetime.combine(
            day, time(14, 49) if self.mode == "tail" else time(9, 20)
        )
        record = dict(
            trade_date=day,
            sleeve=sleeve,
            signal_session=cohort.timeline.signal,
            entry_session=cohort.timeline.entry,
            expiry_session=cohort.timeline.exit,
            security_id=sid,
            side=side,
            requested=int(requested),
            filled=0,
            submitted_at=submitted,
            reason="",
            remaining=int(requested),
        )

        def reject(reason):
            record["reason"] = reason
            self.orders.append(record)
            return

        if quote is None:
            return reject("missing_quote")
        if self.mode != "tail" and (not isfinite(quote.open) or quote.open <= 0):
            return reject("missing_open")
        if quote.state_asof > submitted:
            return reject("future_state")
        if quote.delisted:
            return reject("delisted")
        if side == "buy" and quote.no_buy or side == "sell" and quote.no_sell:
            return reject("state_block")
        bar = quote.bar
        expected = "tail" if self.mode == "tail" else "auction"
        if quote.kind != expected and not (
            self.mode == "open_proxy" and quote.kind == "open_proxy"
        ):
            return reject("missing_auction" if self.mode != "tail" else "wrong_window")
        if bar is None:
            return reject("missing_bar")
        end = time(14, 55) if self.mode == "tail" else time(9, 25)
        if bar.end != datetime.combine(day, end) or bar.security_id != sid:
            return reject("wrong_execution_clock")
        why, base = bar_reference(bar)
        if why:
            return reject(why)
        if self.mode != "tail" and abs(float(base) - quote.open) > 0.010001:
            return reject("auction_price_disagrees")
        if (
            side == "buy"
            and bar.upper_limit is not None
            and bar.low >= bar.upper_limit
            or side == "sell"
            and bar.lower_limit is not None
            and bar.high <= bar.lower_limit
        ):
            return reject("locked_limit")
        if self.pricer.settings.volatility_impact_coefficient and (
            bar.daily_volatility is None
            or bar.average_daily_amount is None
            or bar.average_daily_amount <= 0
        ):
            return reject("missing_impact_inputs")
        old = cohort.positions.get(sid, 0)
        cap = max(
            0,
            int(float(self.pricer.settings.participation) * bar.shares)
            - used.get(sid, 0),
        )
        amount = min(int(requested), cap)
        if side == "sell":
            amount = min(amount, old)
            if cohort.entered.get(sid, index) >= index:
                return reject("t_plus_one")

        def lot(q):
            return child_size(
                bar.instrument_id,
                side,
                int(q),
                old if side == "sell" else 0,
                parent=True,
            )

        amount = lot(amount)
        if not amount:
            return reject("volume_or_lot")
        refprice = (
            cohort.reference_prices[sid]
            if sid in cohort.reference_prices
            else float(base)
        )
        order = Order(
            f"{day}:{sleeve}:{sid}:{len(self.orders)}",
            sid,
            bar.instrument_id,
            side,
            max(1, amount),
            self.days[cohort.timeline.signal].date(),
            submitted,
            self.days[cohort.timeline.signal].to_pydatetime().replace(hour=15),
            refprice,
        )
        self.pricer.day = day

        def economics(q):
            price, impact, _ = self.pricer._price(
                side,
                q,
                max(1, int(float(self.pricer.settings.participation) * bar.shares)),
                used.get(sid, 0),
                base,
                (
                    self.pricer.settings.st_exit_discount_bps
                    if side == "sell" and bar.is_st
                    else ZERO
                ),
                max(1, bar.shares),
                bar.daily_volatility,
                bar.average_daily_amount,
            )
            if (
                price <= 0
                or bar.lower_limit is not None
                and price < dec(bar.lower_limit)
                or bar.upper_limit is not None
                and price > dec(bar.upper_limit)
            ):
                return None
            fees, children = self.pricer._fees(order, q, price, old)
            notional = money(price * q)
            return price, fees, notional, children

        def feasible(q):
            row = economics(q)
            return row is not None and (
                (side == "sell" and self.cash[sleeve] + row[2] - row[1].total >= 0)
                or side == "buy"
                and row[2] + row[1].total <= min(self.cash[sleeve], budget[sleeve])
            )

        if not feasible(amount):
            lo, hi = 0, amount
            while lo < hi:
                mid = (lo + hi + 1) // 2
                q = lot(mid)
                if not q or feasible(q):
                    lo = mid
                else:
                    hi = mid - 1
            amount = lot(lo)
        if not amount:
            return reject("cash_or_price_band")
        price, fees, notional, children = economics(amount)
        delta = (-notional if side == "buy" else notional) - fees.total
        self.cash[sleeve] += delta
        if side == "buy":
            budget[sleeve] += delta
        elif self.mode == "tail" or self.reuse_auction_sell_cash:
            budget[sleeve] += delta
        new = old + (amount if side == "buy" else -amount)
        if new:
            cohort.positions[sid] = new
        else:
            cohort.positions.pop(sid, None)
        if side == "buy":
            cohort.entered[sid] = index
        used[sid] = used.get(sid, 0) + amount
        assert self.cash[sleeve] >= 0
        record.update(
            filled=amount,
            reason="filled" if amount == requested else "partial",
            price=float(price),
            base=float(base),
            notional=float(notional),
            fee=float(fees.total),
            stamp=float(fees.stamp),
            shares_after=new,
            cash_after=float(self.cash[sleeve]),
            fill_at=bar.end,
            execution_kind=quote.kind,
            fee_children=children,
            remaining=int(requested) - amount,
        )
        self.fills.append(record.copy())
        self.orders.append(record)

    def _step(self, index, quotes, signal=None, actions=()):
        if index != self.next_session:
            raise ValueError("Replay every market session exactly once")
        if signal is not None and signal.session != index - 1:
            raise ValueError("Only the preceding close signal may create a new cohort")
        prev_sleeve = [self._value(s, self.prices) for s in range(self.horizon)]
        prev_nav = sum(prev_sleeve)
        start_positions = {
            (s, c.timeline.signal, sid): q
            for s, cs in enumerate(self.cohorts)
            for c in cs
            for sid, q in c.positions.items()
        }
        entitlement_by_stock = {}
        planning_marks = dict(self.prices)
        signal_references = {} if signal is None else dict(signal.references)
        # Validate the entire action batch before mutating cash, lots or receipts.
        seen = set(self.actions_seen)
        pending_shares = dict(start_positions)
        known_cutoff = datetime.combine(self.days[index].date(), time(9, 20))
        for action in actions:
            if (
                not action.verified
                or action.action_id in seen
                or action.share_ratio <= 0
                or action.cash_per_share < 0
            ):
                raise ValueError("Verified unique nonnegative entitlements required")
            if action.known_at is None or action.known_at > known_cutoff:
                raise ValueError(
                    "Entitlement provenance must be known before execution"
                )
            if action.cash_per_share and (
                action.payment_session is None or action.payment_session < index
            ):
                raise ValueError("Cash entitlement requires a verified payment session")
            seen.add(action.action_id)
            for key, q in list(pending_shares.items()):
                if key[2] == action.security_id:
                    revised = dec(q) * action.share_ratio
                    if revised != revised.to_integral_value():
                        raise ValueError(
                            "Fractional entitlement requires explicit settlement"
                        )
                    pending_shares[key] = int(revised)
        for action in actions:
            if (
                not action.verified
                or action.action_id in self.actions_seen
                or action.share_ratio <= 0
                or action.cash_per_share < 0
            ):
                raise ValueError("Verified unique nonnegative entitlements required")
            self.actions_seen.add(action.action_id)
            sid = action.security_id
            for marks in [planning_marks, signal_references]:
                if sid in marks:
                    marks[sid] = float(
                        (dec(marks[sid]) - action.cash_per_share) / action.share_ratio
                    )
            if action.payment_session is not None and action.payment_session < index:
                raise ValueError("Past payment date")
            for s, cohorts in enumerate(self.cohorts):
                for c in cohorts:
                    q = c.positions.get(action.security_id, 0)
                    if not q:
                        continue
                    entitlement = money(q * action.cash_per_share)
                    self.receivables.append(
                        dict(
                            sleeve=s,
                            security_id=action.security_id,
                            amount=entitlement,
                            due=action.payment_session,
                        )
                    )
                    action_key = (s, c.timeline.signal, action.security_id)
                    entitlement_by_stock[action_key] = (
                        entitlement_by_stock.get(action_key, ZERO) + entitlement
                    )
                    revised = dec(q) * action.share_ratio
                    if revised != revised.to_integral_value():
                        raise ValueError(
                            "Fractional entitlement requires explicit settlement"
                        )
                    c.positions[action.security_id] = int(revised)
                    if action.security_id in c.targets:
                        c.targets[action.security_id] = int(
                            dec(c.targets[action.security_id]) * action.share_ratio
                        )
        for r in list(self.receivables):
            if r["due"] is not None and r["due"] <= index:
                self.cash[r["sleeve"]] += r["amount"]
                self.receivables.remove(r)
        # Missing marks are carried and counted; delisting is an explicit event,
        # never inferred from the absence of a quote or a missing file.
        opening = dict(self.prices)
        for sid, q in quotes.items():
            if isfinite(q.open) and q.open > 0:
                opening[sid] = q.open
        nav_open = self._all_value(opening)
        before = {}
        for s, cohorts in enumerate(self.cohorts):
            for c in cohorts:
                for sid, q in c.positions.items():
                    before[(s, c.timeline.signal, sid)] = q
        before_names = {}
        for s, source, sid in before:
            before_names.setdefault((s, source), set()).add(sid)
        if signal is not None:
            s = signal.session % self.horizon
            # Budget uses signal-known marks, not today's future open/VWAP.
            known_marks = {**planning_marks, **signal_references}
            capital = self._value(s, known_marks)
            targets = {
                sid: child_size(
                    sid, "buy", int(float(capital) * w / ref), 0, parent=True
                )
                for sid, w in signal.weights.items()
                if w > 0
                for ref in [signal_references[sid]]
            }
            c = Cohort(HoldingTimeline(signal.session, self.horizon), targets)
            c.reference_prices = dict(signal_references)
            self.cohorts[s].append(c)
        execution = dict(opening)
        if self.mode == "tail":
            for sid, q in quotes.items():
                if q.bar is not None and q.bar.shares > 0 and q.bar.amount > 0:
                    execution[sid] = q.bar.amount / q.bar.shares
        nav_before = self._all_value(execution)
        used = {}
        budget = self.cash.copy()
        fill_start = len(self.fills)
        # Shared physical market capacity across every sleeve. Exit attempts first.
        for side in ["sell", "buy"]:
            for s, cohorts in enumerate(self.cohorts):
                for c in cohorts:
                    if side == "sell":
                        for sid, q in list(c.positions.items()):
                            state = quotes.get(sid)
                            forced = (
                                state is not None
                                and state.no_buy
                                and state.state_asof
                                <= datetime.combine(
                                    self.days[index].date(),
                                    (
                                        time(14, 49)
                                        if self.mode == "tail"
                                        else time(9, 20)
                                    ),
                                )
                            )
                            if index >= c.timeline.exit or forced:
                                self._execute(
                                    index, s, c, sid, side, q, state, used, budget
                                )
                    elif (
                        c.timeline.entry
                        <= index
                        < min(c.timeline.entry + self.retry, c.timeline.exit)
                    ):
                        for sid, target in c.targets.items():
                            need = target - c.positions.get(sid, 0)
                            if need > 0:
                                self._execute(
                                    index,
                                    s,
                                    c,
                                    sid,
                                    side,
                                    need,
                                    quotes.get(sid),
                                    used,
                                    budget,
                                )
        nav_after = self._all_value(execution)
        day_execution = {}
        for fill in self.fills[fill_start:]:
            key = (fill["sleeve"], fill["signal_session"], fill["security_id"])
            value = (1 if fill["side"] == "buy" else -1) * (
                fill["filled"] * execution[fill["security_id"]] - fill["notional"]
            ) - fill["fee"]
            day_execution[key] = day_execution.get(key, 0.0) + value
        for s, cohorts in enumerate(self.cohorts):
            for c in cohorts:
                for sid, target in c.targets.items():
                    remaining = max(0, target - c.positions.get(sid, 0))
                    if index >= c.timeline.exit:
                        state = "overdue_exit" if c.positions.get(sid, 0) else "closed"
                    elif remaining and index + 1 >= c.timeline.entry + self.retry:
                        state = "cancelled_entry_window"
                    elif remaining:
                        state = "pending_entry"
                    else:
                        state = "holding"
                    self.intents.append(
                        dict(
                            trade_date=self.days[index],
                            sleeve=s,
                            signal_session=c.timeline.signal,
                            expiry_session=c.timeline.exit,
                            security_id=sid,
                            target_shares=target,
                            actual_shares=c.positions.get(sid, 0),
                            remaining_entry=remaining,
                            state=state,
                        )
                    )
        closing = dict(self.prices)
        stale = 0
        position_start = len(self.positions)
        for sid, q in quotes.items():
            if q.delisted:
                closing[sid] = 0.0
            elif isfinite(q.close) and q.close > 0:
                closing[sid] = q.close
        for s, cohorts in enumerate(self.cohorts):
            for c in list(cohorts):
                names = set(c.positions) | before_names.get(
                    (s, c.timeline.signal), set()
                )
                for sid in names:
                    q = c.positions.get(sid, 0)
                    if sid not in closing and sid in execution:
                        closing[sid] = execution[sid]
                    if sid not in closing:
                        raise ValueError("An actual holding needs a closing/stale mark")
                    missing_mark = (
                        sid not in quotes
                        or not isfinite(quotes[sid].close)
                        or quotes[sid].close <= 0
                    )
                    if missing_mark and q:
                        stale += 1
                    old = before.get((s, c.timeline.signal, sid), 0)
                    self.positions.append(
                        dict(
                            trade_date=self.days[index],
                            sleeve=s,
                            signal_session=c.timeline.signal,
                            entry_session=c.timeline.entry,
                            expiry_session=c.timeline.exit,
                            security_id=sid,
                            shares_before=old,
                            shares_previous_close=start_positions.get(
                                (s, c.timeline.signal, sid), 0
                            ),
                            cash_entitlement=float(
                                entitlement_by_stock.get(
                                    (s, c.timeline.signal, sid), ZERO
                                )
                            ),
                            shares_close=q,
                            close=closing[sid],
                            value=q * closing[sid],
                            overdue=index >= c.timeline.exit,
                            stale=missing_mark,
                            intraday_pnl_after_execution=q
                            * (closing[sid] - execution[sid]),
                            stock_overnight_pnl=old * opening[sid]
                            - start_positions.get((s, c.timeline.signal, sid), 0)
                            * self.prices.get(sid, opening[sid])
                            + float(
                                entitlement_by_stock.get(
                                    (s, c.timeline.signal, sid), ZERO
                                )
                            ),
                            stock_before_execution_pnl=old
                            * (execution[sid] - opening[sid]),
                            stock_execution_pnl=day_execution.get(
                                (s, c.timeline.signal, sid), 0.0
                            ),
                        )
                    )
                if index >= c.timeline.exit and not c.positions:
                    cohorts.remove(c)
        end_values = [self._value(s, closing) for s in range(self.horizon)]
        nav = sum(end_values)
        for position in self.positions[position_start:]:
            position["pnl"] = sum(
                position[name]
                for name in [
                    "stock_overnight_pnl",
                    "stock_before_execution_pnl",
                    "stock_execution_pnl",
                    "intraday_pnl_after_execution",
                ]
            )
            position["previous_total_nav"] = float(prev_nav)
            position["return_contribution"] = position["pnl"] / float(prev_nav)
        bridge = dict(
            trade_date=self.days[index],
            nav=float(nav),
            previous_nav=float(prev_nav),
            overnight_pnl=float(nav_open - prev_nav),
            before_execution_pnl=float(nav_before - nav_open),
            execution_pnl=float(nav_after - nav_before),
            after_execution_pnl=float(nav - nav_after),
            return_=float(nav / prev_nav - 1),
            cash=float(sum(self.cash)),
            receivables=float(sum(r["amount"] for r in self.receivables)),
            stale_positions=stale,
            fees=sum(f["fee"] for f in self.fills[fill_start:]),
            overdue_positions=sum(
                index >= c.timeline.exit
                for cs in self.cohorts
                for c in cs
                for q in c.positions.values()
                if q
            ),
        )
        total = sum(
            bridge[k]
            for k in [
                "overnight_pnl",
                "before_execution_pnl",
                "execution_pnl",
                "after_execution_pnl",
            ]
        )
        if abs(total - float(nav - prev_nav)) > 0.00001:
            raise ValueError("Event PnL bridge does not reconcile")
        for s, value in enumerate(end_values):
            self.sleeves.append(
                dict(
                    trade_date=self.days[index],
                    sleeve=s,
                    previous_nav=float(prev_sleeve[s]),
                    nav=float(value),
                    cash=float(self.cash[s]),
                    return_=(
                        float(value / prev_sleeve[s] - 1) if prev_sleeve[s] else 0.0
                    ),
                )
            )
        self.bridges.append(bridge)
        self.prices = closing
        self.nav = nav
        self.next_session += 1
        return bridge

    def step(self, index, quotes, signal=None, actions=(), reference_actions=()):
        if index != self.next_session:
            raise ValueError("Nonsequential market session")
        if not hasattr(self, "reference_events"):
            self.reference_events = []
        references = {} if signal is None else dict(signal.references)
        for event in reference_actions:
            if not event.verified or event.known_at > datetime.combine(
                self.days[index].date(), time(9, 20)
            ):
                raise ValueError("Reference event lacks pretrade evidence")
            sid = event.security_id
            if sid not in self.prices:
                continue
            old_price = dec(self.prices[sid])
            reference = dec(event.reference_price)
            if reference <= 0:
                raise ValueError("Positive verified reference required")
            if abs(old_price - reference) <= Decimal(".005"):
                continue
            if event.action_id in self.actions_seen:
                raise ValueError("Repeated action")
            self.actions_seen.add(event.action_id)
            factor = old_price / reference
            for sleeve, cohorts in enumerate(self.cohorts):
                for c in cohorts:
                    old = c.positions.get(sid, 0)
                    if not old:
                        continue
                    revised = int(dec(old) * factor)
                    residual = money(dec(old) * old_price - dec(revised) * reference)
                    self.cash[sleeve] += residual
                    if revised:
                        c.positions[sid] = revised
                    else:
                        c.positions.pop(sid, None)
                    if sid in c.targets:
                        c.targets[sid] = int(dec(c.targets[sid]) * factor)
                    self.reference_events.append(
                        dict(
                            trade_date=self.days[index],
                            security_id=sid,
                            sleeve=sleeve,
                            signal_session=c.timeline.signal,
                            old_shares=old,
                            new_shares=revised,
                            old_price=float(old_price),
                            reference_price=float(reference),
                            residual_cash=float(residual),
                            evidence=event.evidence,
                            action_id=event.action_id,
                        )
                    )
            self.prices[sid] = float(reference)
            if sid in references:
                references[sid] = float(dec(references[sid]) / factor)
        if signal is not None:
            signal = Signal(signal.session, signal.weights, references)
        return self._step(index, quotes, signal, actions)


@dataclass(frozen=True)
class ReferenceAction:
    action_id: str
    security_id: str
    reference_price: float
    known_at: datetime
    evidence: str
    verified: bool = True
