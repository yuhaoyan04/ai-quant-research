"""Five-sleeve ownership of cash/stock claims in a shared physical account."""

import numpy as np

from .sleeve_attribution import SleeveAttribution, allocate_integer


class PhysicalSleeves(SleeveAttribution):
    def __init__(self, capital, distributions, count=5, rights_issues=()):
        super().__init__(capital, count)
        all_events = list(distributions) + list(rights_issues)
        self.events = {e.event_id: e for e in all_events}
        if len(self.events) != len(all_events):
            raise ValueError("Duplicate physical event identity")
        self.by_record = {}
        for e in all_events:
            self.by_record.setdefault(e.record_date, []).append(e)
        self.record_owners = {}
        self.cash_claims = {}
        self.stock_claims = {}
        self.rights_deposits = {}
        self.rights_allocated = {}

    def capture_record(self, day):
        for e in self.by_record.get(day, ()):
            if e.event_id in self.record_owners:
                raise ValueError("Sleeve record date captured twice")
            owner = np.array(
                [s.get(e.security_id, 0) for s in self.inventory], dtype=np.int64
            )
            for eid, locked in self.stock_claims.items():
                prior = self.events[eid]
                if prior.security_id == e.security_id:
                    credit = getattr(
                        prior, "stock_credit_date", getattr(prior, "credit_date", None)
                    )
                    if credit is None:
                        raise ValueError(
                            "Overlapping sleeve record date needs share credit evidence"
                        )
                    if credit <= day:
                        owner += locked
            self.record_owners[e.event_id] = owner

    def apply_entitlements(self, entries):
        for row in entries:
            eid, sid = row["event_id"], row["security_id"]
            if row["phase"] == "accrue":
                owner = self.record_owners.get(eid)
                if owner is None or owner.sum() != row["record_shares"]:
                    raise ValueError(
                        "Record-date sleeve ownership does not match the real account"
                    )
                if eid in self.cash_claims or eid in self.stock_claims:
                    raise ValueError("Duplicate sleeve entitlement accrual")
                weights = np.abs(owner).astype(float)
                if row["cash_claim_delta"]:
                    self.cash_claims[eid] = (
                        row["cash_claim_delta"] * weights / weights.sum()
                    )
                if row["stock_claim_delta"]:
                    self.stock_claims[eid] = allocate_integer(
                        row["stock_claim_delta"], weights
                    )
            elif row["phase"] == "stock_delivery":
                q = self.stock_claims.pop(eid)
                if q.sum() != row["inventory_delta"]:
                    raise ValueError(
                        "Sleeve stock credit does not match account delivery"
                    )
                for i, inventory in enumerate(self.inventory):
                    new = inventory.get(sid, 0) + int(q[i])
                    if new:
                        inventory[sid] = new
                    else:
                        inventory.pop(sid, None)
            elif row["phase"] == "cash_payment":
                claim = self.cash_claims.pop(eid)
                if abs(claim.sum() - row["cash_delta"]) > 1e-7:
                    raise ValueError("Sleeve cash claim does not match payment")
                self.cash += claim
            else:
                raise ValueError("Unknown physical entitlement phase")

    def apply_rights(self, entries):
        for row in entries:
            eid, sid = row["event_id"], row["security_id"]
            if row["phase"] == "rights_payment":
                q = row["subscribed"]
                owner = self.record_owners.get(eid)
                if q:
                    if owner is None or owner.sum() != row["eligible_record_shares"]:
                        raise ValueError(
                            "Rights subscription has no matched sleeve ownership"
                        )
                    allocation = allocate_integer(q, np.abs(owner))
                    paid = allocation.astype(float) * float(row["subscription_price"])
                    if abs(paid.sum() + row["cash_delta"]) > 1e-6:
                        raise ValueError("Rights cash allocation mismatch")
                    self.cash -= paid
                    self.rights_deposits[eid] = paid
                    self.rights_allocated[eid] = allocation
            elif row["phase"] == "rights_ex_date":
                self.rights_deposits.pop(eid)
                self.stock_claims[eid] = self.rights_allocated.pop(eid)
            elif row["phase"] == "rights_stock_delivery":
                q = self.stock_claims.pop(eid)
                if q.sum() != row["inventory_delta"]:
                    raise ValueError("Rights delivery allocation mismatch")
                for i, inventory in enumerate(self.inventory):
                    inventory[sid] = inventory.get(sid, 0) + int(q[i])
                    if not inventory[sid]:
                        inventory.pop(sid)
            else:
                raise ValueError("Unknown rights accounting phase")

    def close(self, marks, actual_nav):
        value = np.array(
            [sum(q * marks[sid] for sid, q in s.items()) for s in self.inventory]
        )
        cash_claim = sum(self.cash_claims.values(), np.zeros(self.count))
        stock_claim = sum(
            (
                q * marks[self.events[eid].security_id]
                for eid, q in self.stock_claims.items()
            ),
            np.zeros(self.count),
        )
        deposit = sum(self.rights_deposits.values(), np.zeros(self.count))
        nav = self.cash + value + cash_claim + stock_claim + deposit
        if abs(nav.sum() - actual_nav) > 1e-4:
            raise ValueError("Physical sleeve NAV does not sum to the real account")
        pnl = nav - self.previous_nav
        contribution = pnl / self.previous_nav.sum()
        self.previous_nav = nav
        return [
            dict(
                sleeve=i,
                cash=self.cash[i],
                stock_value=value[i],
                cash_receivable=cash_claim[i],
                stock_receivable=stock_claim[i],
                rights_subscription_deposit=deposit[i],
                nav=nav[i],
                pnl=pnl[i],
                return_contribution=contribution[i],
            )
            for i in range(self.count)
        ]
