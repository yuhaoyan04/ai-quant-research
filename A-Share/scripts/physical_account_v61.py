"""Physical account with explicit source cancellation and locked merger stock."""
from decimal import Decimal
from math import isfinite
from replay_physical_v58 import KnownTerminalAccount


class ExchangeAccount(KnownTerminalAccount):
    def __init__(self,*args,exchanges=(),exchange_references=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.exchanges=tuple(exchanges)
        self.exchange_references=exchange_references or {}
        self.exchange_owners={}
        self.exchanged=set()
        self.exchange_previous=None
        for e in self.exchanges:
            if e.event_id in self.entitlements.events_by_id:raise ValueError("Duplicate exchange/distribution identity")
            self.entitlements.events_by_id[e.event_id]=e.claim_event()

    def begin(self,day):
        previous=self.exchange_previous
        if previous is not None and any(previous<e.ex_date<day for e in self.exchanges):
            raise ValueError("Missed share-exchange effective session")
        super().begin(day)
        self.exchange_previous=day
        for e in self.exchanges:
            if day!=e.ex_date:continue
            if e.event_id in self.exchanged:raise ValueError("Exchange consideration credited twice")
            q=0 if e.record_date<self.entitlements.first_day else self.exchange_owners.get(e.event_id)
            if q is None:raise ValueError("Missing merger record-date source ownership")
            self.exchanged.add(e.event_id)
            if self.positions.get(e.source_id,0)!=q:
                raise ValueError("Source inventory differs from merger record ownership")
            if any(self.entitlements.events_by_id[k].security_id==e.source_id for k in self.entitlements.stock_claims):
                raise ValueError("Exchange of locked source bonus stock needs explicit allocation evidence")
            if any(self.rights.issues[k].security_id==e.source_id for k in self.rights.stock_claims):
                raise ValueError("Exchange of pending source rights stock needs explicit allocation evidence")
            if not q:continue
            new=e.whole_shares(q)
            reference=self.exchange_references.get((day,e.target_id),self.prices.get(e.target_id))
            if new and (reference is None or not isfinite(reference) or reference<=0):
                raise ValueError("A merger requires a known prior reference for target valuation")
            if new:self.prices.setdefault(e.target_id,float(reference))
            self.positions.pop(e.source_id,None);self.available.pop(e.source_id,None)
            event=self.entitlements.events_by_id[e.event_id]
            common=dict(record_shares=q,source_security_id=e.source_id,target_security_id=e.target_id,
                actual_exchange_ratio=str(e.ratio),cash_delta=0.,cash_claim_delta=0.,
                fractional_stock_unallocated=float(Decimal(q)*e.ratio-new))
            row=self.entitlements._entry(event,"exchange_cancel",inventory_delta=-q,stock_claim_delta=0,**common)
            row["security_id"]=e.source_id
            if new:self.entitlements.stock_claims[e.event_id]=new
            self.entitlements._entry(event,"exchange_accrue",inventory_delta=0,stock_claim_delta=new,**common)

    def close(self,marks,closed=()):
        result=super().close(marks,closed)
        for e in self.exchanges:
            if e.record_date==self.day:
                # Passive ownership accounting. No retrospective election of a
                # cash option, no use of a later listing result to size an order.
                self.exchange_owners[e.event_id]=self.positions.get(e.source_id,0)
        return result
