"""Conditional stock-loan obligations on RAW prices, never adjusted-price shorts.

The broker contract is an explicit research assumption. Borrow inventory/rates
are not historical broker observations. Cash compensation is debited on EX;
negative bonus fractions round away from zero to avoid a short-side free gain.
"""
from decimal import Decimal, ROUND_FLOOR
from .physical_entitlements import PhysicalEntitlements, amount
from .rights_subscriptions import RightsSubscriptions
from .share_exchanges import ShareExchange, ExchangeSleeves


class BorrowableExchange(ShareExchange):
    def whole_shares(self, quantity):
        return int((Decimal(int(quantity))*self.ratio).to_integral_value(rounding=ROUND_FLOOR))


class ShortEntitlements(PhysicalEntitlements):
    def __init__(self,distributions,payment_hook=None):
        super().__init__(distributions)
        self.payment_hook=payment_hook

    def begin(self, day, positions):
        before=len(self.entries)
        cash, _ = super().begin(day, positions)
        for e in self.by_ex.get(day, ()):
            q = self.snapshots.get(e.event_id, 0)
            if q >= 0:
                continue
            accrued = next(r for r in reversed(self.entries) if r['event_id']==e.event_id and r['phase']=='accrue')
            exact = Decimal(q)*e.stock_per_share
            required = int(exact.to_integral_value(rounding=ROUND_FLOOR))
            delta = required-int(accrued['stock_claim_delta'])
            if delta:
                accrued['stock_claim_delta'] = required
                accrued['fractional_stock_unallocated'] = float(exact-required)
                delivery = [r for r in self.entries if r['event_id']==e.event_id and r['phase']=='stock_delivery']
                if delivery:
                    row=delivery[-1]
                    positions[e.security_id]=positions.get(e.security_id,0)+delta
                    row['inventory_delta']=required;row['stock_claim_delta']=-required
                    row['new_shares']=positions[e.security_id]
                else:
                    self.stock_claims[e.event_id]=required
            claim = self.cash_claims.get(e.event_id, Decimal(0))
            if claim < 0:
                released=0. if self.payment_hook is None else self.payment_hook(e.security_id,-float(claim))
                cash += float(self.cash_claims.pop(e.event_id))
                self.paid.add(e.event_id)
                self._entry(e,'cash_payment',cash_delta=float(claim),cash_claim_delta=-float(claim),
                    inventory_delta=0,stock_claim_delta=0,restricted_release=released,
                    settlement_policy='borrower_EX_preopen_gross')
        return cash, self.entries[before:]


class BorrowedRights(RightsSubscriptions):
    """Longs subscribe; shorts compensate the reference-price dilution in cash.

Contract scenario: max(record close - official EX reference, 0) * record short
quantity. Both prices must be observed/proved; no future trading price is used.
"""
    def __init__(self, issues, record_marks, ex_references,payment_hook=None):
        super().__init__(issues)
        self.record_marks=record_marks;self.ex_references=ex_references
        self.short_records={}
        self.payment_hook=payment_hook

    def capture_record(self, eligible_inventory):
        for e in self.by_record.get(self.day, ()):
            q=int(eligible_inventory.get(e.security_id,0))
            if q<0:
                mark=self.record_marks().get(e.security_id)
                if mark is None or not Decimal(str(mark)).is_finite() or mark<=0:
                    raise ValueError('Borrowed rights need the actual record-date raw close')
                self.short_records[e.event_id]=(q,Decimal(str(mark)))
        super().capture_record({s:max(0,q) for s,q in eligible_inventory.items()})

    def begin(self, day, positions, available_cash):
        cash,rows=super().begin(day,positions,available_cash)
        for e in self.by_ex.get(day, ()):
            if e.event_id not in self.short_records:continue
            q,record=self.short_records[e.event_id]
            ref=self.ex_references.get((day,e.security_id))
            if ref is None or not Decimal(str(ref)).is_finite() or ref<=0:
                raise ValueError('Borrowed rights need a proved official EX reference')
            per_share=max(Decimal(0),record-Decimal(str(ref)))
            debit=amount(Decimal(q)*per_share)
            released=0. if self.payment_hook is None else self.payment_hook(e.security_id,-float(debit))
            row=dict(trade_date=day,event_id=e.event_id,security_id=e.security_id,
                phase='borrowed_rights_compensation',record_shares=q,record_close=str(record),
                official_ex_reference=str(ref),cash_delta=float(debit),deposit_delta=0.,
                inventory_delta=0,stock_claim_delta=0,evidence=e.evidence,
                restricted_release=released,contract='positive_record_close_less_official_EX_reference')
            self.entries.append(row);rows.append(row);cash+=float(debit)
        return cash,rows


class SignedExchangeSleeves(ExchangeSleeves):
    def apply_rights(self, entries):
        for row in entries:
            if row['phase']=='borrowed_rights_compensation':
                owners=self.record_owners[row['event_id']]
                if owners.sum()!=row['record_shares'] or owners.sum()>=0:
                    raise ValueError('Missing negative rights ownership')
                self.cash += row['cash_delta']*abs(owners)/abs(owners).sum()
            else:
                super().apply_rights([row])
