"""Dated cross-security exchanges; never model a merger as a worthless exit."""
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_DOWN
import json
from pathlib import Path
import numpy as np
from .physical_entitlements import Distribution
from .physical_sleeves import PhysicalSleeves
from .sleeve_attribution import allocate_integer


@dataclass(frozen=True)
class ShareExchange:
    event_id: str
    source_id: str
    target_id: str
    record_date: date
    ex_date: date
    ratio: Decimal
    credit_date: date
    listing_date: date
    terms_notice_date: date
    listing_notice_date: date
    evidence: str

    def __post_init__(self):
        object.__setattr__(self,"ratio",Decimal(str(self.ratio)))
        if (not self.event_id or not self.evidence or self.source_id==self.target_id
            or not self.ratio.is_finite() or self.ratio<=0
            or not self.record_date<self.ex_date<=self.credit_date<=self.listing_date
            or self.terms_notice_date>=self.ex_date or self.listing_notice_date>=self.listing_date):
            raise ValueError("Share exchange requires dated primary terms, ownership and listing")

    def whole_shares(self, quantity):
        if quantity<0:
            raise ValueError("Borrowed merger consideration requires a separate contract")
        return int((Decimal(quantity)*self.ratio).to_integral_value(rounding=ROUND_DOWN))

    def claim_event(self):
        # Only insert into events_by_id, not ordinary accrual/record schedules.
        return Distribution(self.event_id,self.target_id,self.record_date,self.ex_date,
            stock_per_share=self.ratio,stock_credit_date=self.credit_date,
            stock_listing_date=self.listing_date,evidence=self.evidence)


def load_exchanges(path):
    obj=json.loads(Path(path).read_text())
    if obj.get("holdout_accessed",True): raise ValueError("Expected research-only exchange registry")
    rows=[]
    for row in obj["events"]:
        fields={k:row[k] for k in ShareExchange.__dataclass_fields__}
        for k in ("record_date","ex_date","credit_date","listing_date","terms_notice_date","listing_notice_date"):
            fields[k]=date.fromisoformat(fields[k])
        rows.append(ShareExchange(**fields))
    if len({e.event_id for e in rows})!=len(rows):raise ValueError("Duplicate share exchange identity")
    return tuple(rows)


class ExchangeSleeves(PhysicalSleeves):
    def __init__(self,*args,exchanges=(),**kwargs):
        super().__init__(*args,**kwargs)
        self.exchanges=tuple(exchanges)
        for e in self.exchanges:
            if e.event_id in self.events:raise ValueError("Exchange duplicates an ordinary distribution")
            self.events[e.event_id]=e.claim_event()

    def capture_record(self,day):
        super().capture_record(day)
        for e in self.exchanges:
            if e.record_date==day:
                self.record_owners[e.event_id]=np.array([s.get(e.source_id,0) for s in self.inventory],dtype=np.int64)

    def apply_entitlements(self,entries):
        for row in entries:
            phase=row["phase"];eid=row["event_id"]
            if phase=="exchange_cancel":
                owners=self.record_owners[eid]
                sid=row["security_id"]
                actual=np.array([s.get(sid,0) for s in self.inventory],dtype=np.int64)
                np.testing.assert_array_equal(actual,owners)
                if owners.sum()!=-row["inventory_delta"]:raise ValueError("Merger source ownership mismatch")
                for inventory in self.inventory:inventory.pop(sid,None)
            elif phase=="exchange_accrue":
                owners=self.record_owners[eid]
                if row["stock_claim_delta"]:
                    self.stock_claims[eid]=allocate_integer(row["stock_claim_delta"],np.abs(owners))
            else:super().apply_entitlements([row])


def cancel_exchanged_targets(targets,exchanges,day):
    # An obsolete source ticker cannot remain a pending order. Consideration
    # enters actual holdings; the existing target book decides whether to retain
    # the acquirer, otherwise it is sold once listed and actually fillable.
    for e in exchanges:
        if day>=e.ex_date:
            for sleeve in targets:sleeve.pop(e.source_id,None)
