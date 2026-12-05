"""Actual shareholder distributions, separate from reference-price adjustment.

Prices and inventory are UNADJUSTED. A recorded shareholder keeps a cash/stock
claim after selling the original shares. Cash becomes spendable only at EOD on
the documented payment date; stock becomes tradeable on its documented listing
date. No date or quantity is inferred from a price gap.
"""

from dataclasses import dataclass
from bisect import bisect_right, bisect_left
from datetime import date
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
from math import isfinite
from typing import MutableMapping


def amount(value):
    return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class Distribution:
    event_id: str
    security_id: str
    record_date: date
    ex_date: date
    cash_per_share: Decimal = Decimal(0)
    stock_per_share: Decimal = Decimal(0)
    pay_date: date | None = None
    stock_listing_date: date | None = None
    stock_credit_date: date | None = None
    evidence: str = ""
    terms_basis: str = "actual_per_eligible_share"

    def __post_init__(self):
        if not self.event_id or not self.security_id or not self.evidence:
            raise ValueError("Distribution requires stable identity and evidence")
        if self.terms_basis != "actual_per_eligible_share":
            raise ValueError(
                "Reference-price virtual terms cannot credit shareholder inventory"
            )
        for name in ("cash_per_share", "stock_per_share"):
            value = Decimal(str(getattr(self, name)))
            if not value.is_finite() or value < 0:
                raise ValueError("Invalid actual shareholder entitlement")
            object.__setattr__(self, name, value)
        if self.record_date >= self.ex_date:
            raise ValueError("Record date must precede ex-date")
        if self.cash_per_share and (
            self.pay_date is None or self.pay_date < self.ex_date
        ):
            raise ValueError(
                "Positive cash entitlement requires a documented payment date"
            )
        if self.stock_per_share and (
            self.stock_listing_date is None or self.stock_listing_date < self.ex_date
        ):
            raise ValueError(
                "Positive stock entitlement requires a documented listing date"
            )
        if self.stock_credit_date and self.stock_credit_date < self.record_date:
            raise ValueError("Share credit precedes ownership record")

    @property
    def stock_tradeable_date(self):
        if self.stock_listing_date is None:
            return None
        return max(
            self.stock_listing_date, self.stock_credit_date or self.stock_listing_date
        )


class PhysicalEntitlements:
    """Cash and locked-stock subledger for a shared signed securities account.

    Tax profile is explicitly gross/pre-investor-tax. No claim of investor-specific
    after-tax returns is made. Fractional stock allocation is not observable in the
    public issuer schedule: whole shares are rounded towards zero, and the exact
    fractional difference is logged (a conservative long-account sensitivity).
    Short distributions are conditional manufactured-payment obligations, not
    evidence of historical borrow availability.
    """

    def __init__(self, distributions):
        self.events_by_id = {e.event_id: e for e in distributions}
        if len(self.events_by_id) != len(distributions):
            raise ValueError("Duplicate corporate-action event id")
        self.snapshots = {}
        self.cash_claims = {}
        self.stock_claims = {}
        self.accrued = set()
        self.delivered = set()
        self.paid = set()
        self.entries = []
        self.day = None
        self.first_day = None
        self.record_captured = set()
        self.by_record, self.by_ex = {}, {}
        for e in distributions:
            self.by_record.setdefault(e.record_date, []).append(e)
            self.by_ex.setdefault(e.ex_date, []).append(e)
        self.ex_dates = sorted(self.by_ex)

    def _entry(self, event, phase, **fields):
        row = dict(
            trade_date=self.day,
            event_id=event.event_id,
            security_id=event.security_id,
            phase=phase,
            record_date=event.record_date,
            ex_date=event.ex_date,
            pay_date=event.pay_date,
            stock_listing_date=event.stock_listing_date,
            stock_credit_date=event.stock_credit_date,
            evidence=event.evidence,
            **fields,
        )
        self.entries.append(row)
        return row

    def begin(self, day: date, positions: MutableMapping[str, int]):
        if self.day is not None and day <= self.day:
            raise ValueError("Entitlement dates must increase")
        if self.day is not None and self.day not in self.record_captured:
            raise ValueError("Previous end-of-day record capture missing")
        previous = self.day
        self.day = day
        if self.first_day is None:
            self.first_day = day
        before = len(self.entries)
        # All exchange sessions must be advanced. A missed ex-date cannot be
        # silently shifted to a later trading day.
        if previous is not None:
            missed = self.ex_dates[
                bisect_right(self.ex_dates, previous) : bisect_left(self.ex_dates, day)
            ]
            if missed:
                raise ValueError(f"Missed ex-date session: {missed[0]}")
        for e in self.by_ex.get(day, ()):
            if e.record_date < self.first_day:
                q = 0  # The simulation started in cash after this record date.
            elif e.event_id not in self.snapshots:
                raise ValueError(f"Missing record-date ownership: {e.event_id}")
            else:
                q = self.snapshots[e.event_id]
            self.accrued.add(e.event_id)
            if not q:
                continue
            cash = amount(e.cash_per_share * q)
            exact_stock = e.stock_per_share * q
            stock = int(exact_stock.to_integral_value(rounding=ROUND_DOWN))
            if cash:
                self.cash_claims[e.event_id] = cash
            if stock:
                self.stock_claims[e.event_id] = stock
            self._entry(
                e,
                "accrue",
                record_shares=q,
                cash_claim_delta=float(cash),
                stock_claim_delta=stock,
                fractional_stock_unallocated=float(exact_stock - stock),
                actual_cash_per_share=str(e.cash_per_share),
                actual_stock_per_share=str(e.stock_per_share),
                cash_delta=0.0,
                inventory_delta=0,
            )
        for eid, q in list(self.stock_claims.items()):
            e = self.events_by_id[eid]
            if e.stock_tradeable_date <= day:
                old = positions.get(e.security_id, 0)
                new = old + q
                if new:
                    positions[e.security_id] = new
                else:
                    positions.pop(e.security_id, None)
                del self.stock_claims[eid]
                self.delivered.add(eid)
                self._entry(
                    e,
                    "stock_delivery",
                    inventory_delta=q,
                    old_shares=old,
                    new_shares=new,
                    stock_claim_delta=-q,
                    cash_claim_delta=0.0,
                    cash_delta=0.0,
                )
        # Payments on a non-session date become available at the next session.
        # Same-day payments remain receivable until settle_eod().
        cash = self._settle_cash(include_today=False)
        return float(cash), self.entries[before:]

    def _settle_cash(self, *, include_today):
        cash = Decimal(0)
        for eid, claim in list(self.cash_claims.items()):
            e = self.events_by_id[eid]
            if e.pay_date < self.day or (include_today and e.pay_date == self.day):
                cash += claim
                del self.cash_claims[eid]
                self.paid.add(eid)
                self._entry(
                    e,
                    "cash_payment",
                    cash_delta=float(claim),
                    cash_claim_delta=-float(claim),
                    inventory_delta=0,
                    stock_claim_delta=0,
                )
        return cash

    def settle_eod(self):
        if self.day is None:
            raise ValueError("Begin session before posting payments")
        return float(self._settle_cash(include_today=True))

    def capture_record(self, positions):
        if self.day is None or self.day in self.record_captured:
            raise ValueError("Record capture requires one open, uncaptured session")
        for e in self.by_record.get(self.day, ()):
            q = positions.get(e.security_id, 0)
            for eid, locked in self.stock_claims.items():
                prior = self.events_by_id[eid]
                if prior.security_id != e.security_id:
                    continue
                if prior.stock_credit_date is None:
                    raise ValueError(
                        "Overlapping record date requires the locked shares' credit date"
                    )
                if prior.stock_credit_date <= self.day:
                    q += locked
            if not isinstance(q, int):
                raise ValueError("Record inventory must be integral")
            self.snapshots[e.event_id] = q
        self.record_captured.add(self.day)

    def cash_value(self):
        return float(sum(self.cash_claims.values(), Decimal(0)))

    def cash_obligations(self):
        return float(-sum((v for v in self.cash_claims.values() if v < 0), Decimal(0)))

    def stock_values(self, marks):
        long = short = 0.0
        for eid, q in self.stock_claims.items():
            sid = self.events_by_id[eid].security_id
            p = marks.get(sid)
            if p is None or not isfinite(p) or p < 0 or (q < 0 and p == 0):
                raise ValueError("Missing raw mark for stock receivable/liability")
            if q > 0:
                long += q * p
            else:
                short -= q * p
        return long, short

    def required_marks(self):
        return {self.events_by_id[eid].security_id for eid in self.stock_claims}
