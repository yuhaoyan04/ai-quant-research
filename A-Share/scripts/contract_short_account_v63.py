"""No free automatic loan extension: surcharge after six calendar months."""
from datetime import timedelta
from decimal import Decimal,ROUND_DOWN,localcontext
from dateutil.relativedelta import relativedelta
from short_account_v62 import ShortAccount
from quant_research.physical_entitlements import amount


class ContractShortAccount(ShortAccount):
    late_daily_rate=Decimal('.0005')

    def begin(self,day):
        cursor=len(self.entitlements.entries)
        implicit=[]
        for e in self.exchanges:
            claim=self.entitlements.stock_claims.get(e.event_id,0)
            if claim<0 and day>=e.listing_date:
                owned=max(0,self.positions.get(e.target_id,0))
                release=self.restricted.get(e.source_id,0)*min(owned,-claim)/(-claim)
                implicit.append((e,release))
        super().begin(day)
        for e,release in implicit:
            if e.event_id not in self.entitlements.delivered:raise ValueError('Expected merger loan delivery missing')
            remaining=max(0,self.restricted.get(e.target_id,0)-release)
            if remaining:self.restricted[e.target_id]=remaining
            else:self.restricted.pop(e.target_id,None)
            for row in reversed(self.entitlements.entries):
                if row['event_id']==e.event_id and row['phase']=='stock_delivery':
                    row['implicit_restricted_release']=release;break
        self.charge_loan_dates={s:self.loan_start[s] for s in self.daily_loan_quantities}
        # Returning a delivered stock obligation using already-owned shares is
        # a real repayment too; the return day still incurs the loan fee.
        for row in self.entitlements.entries[cursor:]:
            if row['phase']=='stock_delivery' and row['inventory_delta']<0 and row.get('old_shares',0)>0:
                sid=row['security_id'];retired=min(row['old_shares'],-row['inventory_delta'])
                self.daily_loan_quantities[sid]=self.daily_loan_quantities.get(sid,0)+retired
                self.charge_loan_dates.setdefault(sid,self.loan_start.get(sid,day))
                row['implicit_borrow_repaid']=retired
        owed=self.short_quantities()
        self.loan_start={s:d for s,d in self.loan_start.items() if s in owed}

    def close(self,marks,closed=()):
        # A gross long/borrowed split cannot silently use the net dividend date.
        for e in self.entitlements.by_record.get(self.day,()):
            actual=self.positions.get(e.security_id,0)
            for eid,q in self.entitlements.stock_claims.items():
                parent=self.entitlements.events_by_id[eid]
                if parent.security_id==e.security_id and actual*q<0 and parent.stock_credit_date is not None and parent.stock_credit_date<=self.day:
                    raise ValueError('Mixed owned and borrowed credited stock needs gross-sided distribution terms')
        return super().close(marks,closed)

    def execute(self,sid,*args,**kwargs):
        before=len(self.fills);q=super().execute(sid,*args,**kwargs)
        if len(self.fills)>before and self.fills[-1]['kind']=='short_open':
            self.charge_loan_dates.setdefault(sid,self.loan_start[sid])
        return q

    def accrue_borrow(self,day,quantities,marks,days,phase):
        before=len(self.borrow_allocations)
        normal=super().accrue_borrow(day,quantities,marks,days,phase)
        loan_dates=self.loan_start if phase=='non_session_gap' else self.charge_loan_dates
        counts={};exact={};due_dates={}
        with localcontext() as ctx:
            ctx.prec=64
            for sid,q in quantities.items():
                opened=loan_dates.get(sid,day)
                due=opened+relativedelta(months=6);due_dates[sid]=due
                dates=[day-timedelta(days=k) for k in range(1,days+1)] if phase=='non_session_gap' else ([day] if days else [])
                late=sum(d>due for d in dates);counts[sid]=late
                exact[sid]=Decimal(str(marks[sid]))*q*self.late_daily_rate*late
            total=amount(sum(exact.values(),Decimal(0)))
        allocation={s:v.quantize(Decimal('.01'),rounding=ROUND_DOWN) for s,v in exact.items()}
        left=int((total-sum(allocation.values(),Decimal(0)))*100)
        assert 0<=left<=len(allocation)
        for sid in sorted(exact,key=lambda s:(-(exact[s]-allocation[s]),s))[:left]:allocation[sid]+=Decimal('.01')
        for row in self.borrow_allocations[before:]:
            sid=row['security_id'];row.update(normal_fee=row['fee'],late_fee=float(allocation[sid]),
                overdue_calendar_days=counts[sid],loan_opened_on=loan_dates.get(sid,day),contract_due_on=due_dates[sid],
                late_daily_rate=str(self.late_daily_rate))
            row['fee']+=float(allocation[sid])
        return normal+float(total)
