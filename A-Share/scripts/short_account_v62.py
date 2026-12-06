"""Physical short research contract: collateral, interest and gross distributions."""
from datetime import date
from decimal import Decimal, ROUND_DOWN, localcontext
from physical_account_v61 import ExchangeAccount
from quant_research.short_entitlements import ShortEntitlements, BorrowedRights, BorrowableExchange
from quant_research.physical_entitlements import amount


class ShortAccount(ExchangeAccount):
    def __init__(self,*args,distributions,rights_issues=(),exchanges=(),
                 rights_ex_references=None,private_fund_margin=True,max_loan_days=180,**kwargs):
        exchanges=tuple(BorrowableExchange(**e.__dict__) for e in exchanges)
        super().__init__(*args,distributions=distributions,rights_issues=rights_issues,exchanges=exchanges,**kwargs)
        self.entitlements=ShortEntitlements(distributions,self.release_compensation_proceeds)
        for e in exchanges:self.entitlements.events_by_id[e.event_id]=e.claim_event()
        self.rights=BorrowedRights(rights_issues,lambda:self.prices,rights_ex_references or {},self.release_compensation_proceeds)
        self.private_fund_margin=private_fund_margin
        self.max_loan_days=max_loan_days
        self.loan_start={};self.borrow_allocations=[]
        self.daily_loan_quantities={}

    def release_compensation_proceeds(self,sid,cost):
        released=min(self.restricted.get(sid,0.),cost)
        remaining=self.restricted.get(sid,0.)-released
        if remaining>1e-9:self.restricted[sid]=remaining
        else:self.restricted.pop(sid,None)
        return released

    def short_quantities(self):
        result={s:-q for s,q in self.positions.items() if q<0}
        for eid,q in self.entitlements.stock_claims.items():
            if q<0:
                sid=self.entitlements.events_by_id[eid].security_id
                result[sid]=result.get(sid,0)-q
        return result

    def expired_loans(self,day):
        return {s for s,first in self.loan_start.items() if (day-first).days>=self.max_loan_days}

    def begin(self,day):
        prior=self.short_quantities()
        gap=0 if self.previous_day is None else max(0,(day-self.previous_day).days-1)
        self._gap_fee=self.accrue_borrow(day,prior,self.prices,gap,'non_session_gap')
        self.cash=float(amount(self.cash-self._gap_fee))
        if self.private_fund_margin:
            # 100% throughout is conservative before the July 2024 private-fund minimum of 120%.
            self.margin_ratio=1.2 if day>=date(2024,7,22) else 1.0
        annual=self.borrow_rate
        self.borrow_rate=0.
        try:super().begin(day)
        finally:self.borrow_rate=annual
        self.borrow_cost=self._gap_fee
        self.funding[-1].update(annual_borrow_rate=annual,day_count_basis=360,
            gap_days=gap,fee_at_begin=self._gap_fee,fee_at_eod=0.,borrow_fee=self._gap_fee,
            contract='current_close_times_quantity_calendar_days_including_return_day')
        for e in self.exchanges:
            if day==e.ex_date and self.exchange_owners.get(e.event_id,0)<0:
                first=self.loan_start.pop(e.source_id,day)
                self.loan_start[e.target_id]=min(first,self.loan_start.get(e.target_id,first))
            if day>=e.listing_date and e.source_id in self.restricted and e.event_id in self.entitlements.delivered:
                self.restricted[e.target_id]=self.restricted.get(e.target_id,0)+self.restricted.pop(e.source_id)
        for sid in self.short_quantities():self.loan_start.setdefault(sid,day)
        self.daily_loan_quantities=dict(self.short_quantities())

    def accrue_borrow(self,day,quantities,marks,days,phase):
        with localcontext() as ctx:
            ctx.prec=64
            numerators={s:Decimal(str(marks[s]))*q*Decimal(str(self.borrow_rate))*days for s,q in quantities.items()}
            exact={s:v/360 for s,v in numerators.items()}
            # Divide the finite aggregate once. Summing rounded recurring thirds
            # can move an exact half-cent across the HALF_UP threshold.
            total=amount(sum(numerators.values(),Decimal(0))/360)
        allocation={s:v.quantize(Decimal('.01'),rounding=ROUND_DOWN) for s,v in exact.items()}
        left=int((total-sum(allocation.values(),Decimal(0)))*100)
        if left<0 or left>len(allocation):raise ValueError('Borrow allocation differs from accrued account interest')
        for sid in sorted(exact,key=lambda s:(-(exact[s]-allocation[s]),s))[:left]:allocation[sid]+=Decimal('.01')
        for sid in sorted(quantities):
            self.borrow_allocations.append(dict(trade_date=day,security_id=sid,charged_shares=quantities[sid],
                raw_mark=marks[sid],annual_rate=self.borrow_rate,calendar_days=days,phase=phase,day_count_basis=360,
                fee=float(allocation[sid]),rate_basis='declared_sensitivity_not_historical_broker_quote'))
        return float(total)

    def close(self,marks,closed=()):
        marks={**self.prices,**marks}
        for sid in closed:
            if sid in self.daily_loan_quantities:marks[sid]=self.prices.get(sid,marks.get(sid))
        fee=self.accrue_borrow(self.day,self.daily_loan_quantities,marks,1,'session_including_return_day')
        self.cash=float(amount(self.cash-fee))
        self.borrow_cost=self._gap_fee+fee
        self.funding[-1].update(fee_at_eod=fee,borrow_fee=self.borrow_cost,cash_before_eod_distributions=self.cash)
        return super().close(marks,closed)

    def execute(self,sid,*args,**kwargs):
        before=len(self.fills)
        quantity=super().execute(sid,*args,**kwargs)
        if len(self.fills)>before:
            f=self.fills[-1]
            if f['kind']=='short_open':
                self.loan_start.setdefault(sid,self.day)
                self.daily_loan_quantities[sid]=self.daily_loan_quantities.get(sid,0)+f['shares']
            elif f['kind']=='cover' and sid not in self.short_quantities():self.loan_start.pop(sid,None)
        return quantity
