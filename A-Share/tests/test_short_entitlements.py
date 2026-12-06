from datetime import date,timedelta
from decimal import Decimal
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from short_account_v62 import ShortAccount
from quant_research.physical_entitlements import Distribution
from quant_research.rights_subscriptions import RightsIssue
from quant_research.short_entitlements import ShortEntitlements,BorrowedRights,BorrowableExchange,SignedExchangeSleeves
from quant_research.intraday_backtest import load_settings

R=date(2024,6,18);X=R+timedelta(days=1);P=R+timedelta(days=3);SID='sh.600519'

def event(**changes):
    fields=dict(event_id='d',security_id=SID,record_date=R,ex_date=X,
        cash_per_share=Decimal('1'),pay_date=P,evidence='primary-test')
    return Distribution(**(fields|changes))

def acc(events=(),**kwargs):
    return ShortAccount(load_settings(),distributions=events,capital=100000,execution_mode='ideal',**kwargs)

def seed(a,q=-100,mark=50):
    a.begin(R);a.positions[SID]=q;a.prices[SID]=mark;a.cash-=q*mark
    if q<0:a.restricted[SID]=-q*mark
    a.daily_loan_quantities=a.short_quantities()
    return a.close({SID:mark})

def test_ex_dividend_short_cannot_earn_the_price_gap_and_pays_gross_once_preopen():
    a=acc((event(),));seed(a)
    a.begin(X)
    assert a.cash==104900 and a.restricted[SID]==4900
    assert not a.entitlements.cash_claims
    assert a.close({SID:49})['nav']==100000
    a.begin(P);n=a.close({SID:49})
    assert a.cash==104900 and n['nav']==100000
    assert len([r for r in a.entitlements.entries if r['phase']=='cash_payment'])==1

def test_cover_after_record_does_not_cancel_dividend_obligation():
    d=event(ex_date=R+timedelta(days=2));a=acc((d,));seed(a)
    a.begin(R+timedelta(days=1));a.positions.clear();a.restricted.clear();a.cash-=5000
    a.close({SID:50});a.begin(d.ex_date)
    assert a.cash==99900 and a.close({})['nav']==99900

def test_long_dividend_is_still_paid_only_on_actual_pay_date():
    a=acc((event(),));seed(a,100)
    a.begin(X);assert a.cash==95000
    assert a.close({SID:49})['nav']==100000
    a.begin(P);assert a.cash==95000
    assert a.close({SID:49})['cash']==95100

@pytest.mark.parametrize('listing_same_day',[False,True])
def test_negative_bonus_fraction_rounds_away_from_zero_and_delivery_conserves(listing_same_day):
    listing=X if listing_same_day else P
    d=event(cash_per_share=0,stock_per_share=Decimal('.3058'),stock_listing_date=listing,stock_credit_date=listing)
    b=ShortEntitlements((d,));pos={SID:-100}
    b.begin(R,pos);b.capture_record(pos);b.begin(X,pos)
    row=next(r for r in b.entries if r['phase']=='accrue')
    assert row['stock_claim_delta']==-31
    if listing_same_day:assert pos[SID]==-131
    else:
        assert b.stock_claims['d']==-31 and pos[SID]==-100
        b.capture_record(pos);b.begin(P,pos);assert pos[SID]==-131

def rights():
    return RightsIssue('r',SID,R,R+timedelta(days=1),R+timedelta(days=1),X+timedelta(days=1),P+timedelta(days=1),Decimal('.3'),Decimal('10'),'primary-rights')

def test_borrowed_rights_pay_actual_reference_dilution_no_free_new_shares():
    e=rights();b=BorrowedRights((e,),lambda:{SID:50},{(e.ex_date,SID):40})
    pos={SID:-100};b.begin(R,pos,10000);b.capture_record(pos)
    b.begin(e.payment_session,pos,10000);b.capture_record(pos)
    cash,rows=b.begin(e.ex_date,pos,10000)
    assert cash==-1000 and not b.stock_claims and not b.deposits
    r=rows[-1];assert r['phase']=='borrowed_rights_compensation' and r['record_shares']==-100
    assert pos[SID]==-100

def test_borrowed_rights_missing_reference_fails_closed():
    e=rights();b=BorrowedRights((e,),lambda:{SID:50},{})
    b.begin(R,{SID:-100},10000);b.capture_record({SID:-100})
    b.begin(e.payment_session,{SID:-100},10000);b.capture_record({SID:-100})
    with pytest.raises(ValueError,match='proved official'):b.begin(e.ex_date,{SID:-100},10000)

def test_day_count_360_includes_weekends_entry_and_return_day_at_current_close():
    a=acc(borrow_rate=.12);seed(a) # 5,000 * 12% / 360 = 1.67 on entry day.
    assert a.borrow_cost==1.67
    a.begin(R+timedelta(days=3))
    assert a.borrow_cost==3.33 # Two intervening non-session days.
    a.positions.clear();a.restricted.clear();a.cash-=5000 # Return does not erase today's fee.
    n=a.close({SID:60})
    assert n['borrow_fee']==5.33 # 6,000 * 12% / 360 = 2.00, plus 3.33.
    assert sum(r['fee'] for r in a.borrow_allocations)==pytest.approx(7.)

def test_margin_private_fund_history_and_no_proceeds_reuse():
    a=acc();seed(a)
    assert a.margin_ratio==1 and a.free_cash()==95000
    a.begin(date(2024,7,22))
    assert a.margin_ratio==1.2 and a.free_cash()==94000

def test_signed_exchange_rounding_is_conservative_for_short():
    from quant_research.share_exchanges import ShareExchange
    e=BorrowableExchange('m','sh.600723','sh.600859',date(2021,10,21),date(2021,10,22),Decimal('.3058'),
        date(2021,10,28),date(2021,11,2),date(2021,10,15),date(2021,10,29),'primary')
    assert e.whole_shares(-1000)==-306 and e.whole_shares(1000)==305

def test_loan_age_not_reset_when_adding_to_an_existing_loan():
    a=acc();a.loan_start[SID]=date(2020,1,1)
    assert SID not in a.expired_loans(date(2020,6,28))
    assert SID in a.expired_loans(date(2020,6,29))


def test_invoice_half_cent_uses_one_final_rounding_independent_of_security_order():
    from itertools import permutations
    for prices in permutations([.1,4.7,17.7]):
        a=acc(borrow_rate=.08)
        names=['A','B','C'];marks=dict(zip(names,prices))
        # Total raw value22.5 * .08 /360 = .005 exactly; HALF_UP must be .01.
        fee=a.accrue_borrow(R,dict.fromkeys(names,1),marks,1,'regression')
        assert fee==.01 and sum(r['fee'] for r in a.borrow_allocations)==.01
