"""No new short may exceed the declared past-market-scale ceiling."""
from contract_short_account_v63 import ContractShortAccount
import borrow_capacity_v64 as capacity


class CapacityAccount(ContractShortAccount):
    def execute(self,sid,code,kind,requested,reference,bar,*,signal,marks):
        maximum=source=market_q=unit_scale=prior=None
        original=requested
        if kind=='short_open':
            maximum,source,market_q,unit_scale=capacity.cap(sid,code,self.day)
            prior=self.short_quantities().get(sid,0)
            requested=min(requested,max(0,maximum-prior))
            if requested<=0:
                self.events.append(dict(trade_date=self.day,security_id=sid,kind=kind,requested=original,
                    filled=0,reason='lagged_exchange_borrow_scale_ceiling'))
                return 0
        before=len(self.fills)
        q=super().execute(sid,code,kind,requested,reference,bar,signal=signal,marks=marks)
        if kind=='short_open' and len(self.fills)>before:
            self.fills[-1].update(borrow_market_date=source,observed_market_borrow_shares=market_q,
                borrow_fraction=capacity.SPEC.get('borrow_fraction',.05),borrow_lag=capacity.SPEC.get('borrow_lag',1),
                borrow_known_cap=maximum,borrow_prior_quantity=prior,borrow_unit_scale=unit_scale,
                borrow_scale_enabled=capacity.SPEC.get('capacity_enabled',True),
                broker_inventory_verified=False)
        return q
