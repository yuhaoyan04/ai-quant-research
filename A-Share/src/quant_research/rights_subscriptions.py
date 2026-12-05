"""Cash-funded A-share rights subscriptions, never free bonus shares.

Primary policy: reserve funds before the opening auction on the documented last
payment session, using cash available then; submit during the payment session.
09:15 is a modelling decision clock, not a claim about broker submission hours.
Simultaneous subscriptions share that cash proportionally.
A-share payment-before-ex schedules are supported; other schedules require a
separate entitlement valuation, and are not silently mapped onto this policy.
"""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_DOWN
from math import isfinite

from .physical_entitlements import amount


@dataclass(frozen=True)
class RightsIssue:
    event_id: str
    security_id: str
    record_date: date
    payment_session: date
    payment_deadline: date
    ex_date: date
    listing_date: date
    quota_per_share: Decimal
    subscription_price: Decimal
    evidence: str
    credit_date: date | None = None
    subscription_unit: int = 1

    def __post_init__(self):
        for key in ("quota_per_share", "subscription_price"):
            value = Decimal(str(getattr(self, key)))
            if not value.is_finite() or value <= 0:
                raise ValueError("Invalid actual rights entitlement")
            object.__setattr__(self, key, value)
        if not self.event_id or not self.security_id or not self.evidence:
            raise ValueError("Rights issue requires dated evidence")
        if (
            not self.record_date
            < self.payment_session
            <= self.payment_deadline
            < self.ex_date
            <= self.listing_date
        ):
            raise ValueError(
                "Unsupported rights schedule; verify record/payment/ex/listing dates"
            )
        if self.credit_date and self.credit_date < self.record_date:
            raise ValueError("Share credit precedes rights ownership")
        if not isinstance(self.subscription_unit, int) or self.subscription_unit <= 0:
            raise ValueError("Subscription unit must be a documented positive integer")

    @property
    def tradeable_date(self):
        return max(self.listing_date, self.credit_date or self.listing_date)


def proportional_subscriptions(quotas, budget):
    """Return integer subscriptions from (id, quota, price, unit), no future marks.

    Floor proportional quantities, then allocate at most one rounding unit per
    issue by descending fractional remainder, stable id as tie-breaker. Some
    cash can remain when no admissible unit fits; no issue exceeds its quota.
    """
    budget = max(Decimal(0), amount(budget))
    quotas = sorted(quotas, key=lambda x: x[0])
    demand = sum((amount(q * price) for _, q, price, _ in quotas), Decimal(0))
    fraction = min(Decimal(1), budget / demand) if demand else Decimal(0)
    result, candidates = {}, []
    spent = Decimal(0)
    for eid, quota, price, unit in quotas:
        exact_units = Decimal(quota) * fraction / unit
        units = int(exact_units.to_integral_value(rounding=ROUND_DOWN))
        q = min(quota, units * unit)
        result[eid] = q
        spent += amount(q * price)
        if q + unit <= quota:
            candidates.append((-(exact_units - units), eid, unit, price))
    for _, eid, unit, price in sorted(candidates):
        cost = amount(unit * price)
        if spent + cost <= budget:
            result[eid] += unit
            spent += cost
    if spent > budget:
        raise ValueError("Rounded subscriptions exceed available cash")
    return result


class RightsSubscriptions:
    def __init__(self, issues):
        self.issues = {e.event_id: e for e in issues}
        if len(self.issues) != len(issues):
            raise ValueError("Duplicate rights event id")
        self.snapshots, self.subscribed = {}, {}
        self.deposits, self.stock_claims = {}, {}
        self.entries = []
        self.day = None
        self.first_day = None
        self.record_captured = set()
        self.by_record, self.by_payment, self.by_ex = {}, {}, {}
        for e in issues:
            self.by_record.setdefault(e.record_date, []).append(e)
            self.by_payment.setdefault(e.payment_session, []).append(e)
            self.by_ex.setdefault(e.ex_date, []).append(e)

    def capture_record(self, eligible_inventory):
        if self.day is None or self.day in self.record_captured:
            raise ValueError("Capture rights ownership once after a session")
        for e in self.by_record.get(self.day, ()):
            q = eligible_inventory.get(e.security_id, 0)
            if q < 0:
                raise ValueError(
                    "Borrowed rights require explicit loan-compensation terms"
                )
            self.snapshots[e.event_id] = int(q)
        self.record_captured.add(self.day)

    def begin(self, day, positions, available_cash):
        if self.day is not None and (
            day <= self.day or self.day not in self.record_captured
        ):
            raise ValueError("Rights sessions must advance after record capture")
        if not isfinite(float(available_cash)):
            raise ValueError("Invalid known available cash")
        previous = self.day
        if previous is not None:
            if any(previous < d < day for d in self.by_payment):
                raise ValueError("Missed rights payment session")
            if any(previous < d < day for d in self.by_ex):
                raise ValueError("Missed rights ex-date session")
        self.day = day
        if self.first_day is None:
            self.first_day = day
        before = len(self.entries)
        quotas = []
        for e in self.by_payment.get(day, ()):
            if e.record_date < self.first_day:
                q = 0
            elif e.event_id not in self.snapshots:
                raise ValueError("Missing record-date rights ownership")
            else:
                q = self.snapshots[e.event_id]
            exact = q * e.quota_per_share
            quota = int(exact.to_integral_value(rounding=ROUND_DOWN))
            quotas.append(
                (e.event_id, quota, e.subscription_price, e.subscription_unit)
            )
        allocations = proportional_subscriptions(quotas, available_cash)
        cash_delta = Decimal(0)
        for eid, quota, price, unit in quotas:
            e = self.issues[eid]
            subscribed = allocations[eid]
            paid = amount(price * subscribed)
            self.subscribed[eid] = subscribed
            if paid:
                self.deposits[eid] = paid
            cash_delta -= paid
            self.entries.append(
                dict(
                    trade_date=day,
                    event_id=eid,
                    security_id=e.security_id,
                    phase="rights_payment",
                    eligible_record_shares=self.snapshots.get(eid, 0),
                    quota=quota,
                    subscribed=subscribed,
                    unsubscribed=quota - subscribed,
                    subscription_price=str(price),
                    cash_delta=-float(paid),
                    deposit_delta=float(paid),
                    evidence=e.evidence,
                    decision_clock="09:15_last_payment_session",
                    known_cash_budget=max(0.0, float(available_cash)),
                )
            )
        for e in self.by_ex.get(day, ()):
            if e.event_id not in self.subscribed:
                if e.record_date < self.first_day:
                    continue
                raise ValueError(
                    "Rights ex-date reached before a recorded subscription decision"
                )
            q = self.subscribed[e.event_id]
            paid = self.deposits.pop(e.event_id, Decimal(0))
            if q:
                self.stock_claims[e.event_id] = q
                self.entries.append(
                    dict(
                        trade_date=day,
                        event_id=e.event_id,
                        security_id=e.security_id,
                        phase="rights_ex_date",
                        stock_claim_delta=q,
                        deposit_delta=-float(paid),
                        cash_delta=0.0,
                        evidence=e.evidence,
                    )
                )
        for eid, q in list(self.stock_claims.items()):
            e = self.issues[eid]
            if e.tradeable_date <= day:
                old = positions.get(e.security_id, 0)
                positions[e.security_id] = old + q
                del self.stock_claims[eid]
                self.entries.append(
                    dict(
                        trade_date=day,
                        event_id=eid,
                        security_id=e.security_id,
                        phase="rights_stock_delivery",
                        inventory_delta=q,
                        stock_claim_delta=-q,
                        cash_delta=0.0,
                        old_shares=old,
                        new_shares=old + q,
                        evidence=e.evidence,
                    )
                )
        return float(cash_delta), self.entries[before:]

    def value(self, raw_marks):
        return self.deposit_value() + self.stock_value(raw_marks)

    def deposit_value(self):
        return float(sum(self.deposits.values(), Decimal(0)))

    def stock_value(self, raw_marks):
        value = 0.0
        for eid, q in self.stock_claims.items():
            sid = self.issues[eid].security_id
            p = raw_marks.get(sid)
            if p is None or not isfinite(p) or p < 0:
                raise ValueError("Missing raw mark for subscribed shares")
            value += q * p
        return value

    def required_marks(self):
        return {self.issues[eid].security_id for eid in self.stock_claims}
