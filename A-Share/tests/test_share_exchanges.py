from datetime import date, datetime, time
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from quant_research.share_exchanges import ShareExchange, ExchangeSleeves, cancel_exchanged_targets
from quant_research.intraday_backtest import load_settings, Bar
from quant_research.physical_entitlements import Distribution
from physical_account_v61 import ExchangeAccount


def event(**changes):
    e=ShareExchange("merge","sh.600723","sh.600859",date(2021,10,21),date(2021,10,22),Decimal("0.3058"),
        date(2021,10,28),date(2021,11,2),date(2021,10,15),date(2021,10,29),"issuer-primary-test")
    return replace(e,**changes)


def account(e,quantity=1000,distributions=()):
    a=ExchangeAccount(load_settings(),distributions=distributions,exchanges=(e,),capital=10000,
        exchange_references={(e.ex_date,e.target_id):31.})
    a.positions={e.source_id:quantity};a.prices={e.source_id:10.};a.cash=0.
    if quantity<0:
        a.cash=10000+abs(quantity)*10
        a.restricted[e.source_id]=abs(quantity)*10
    return a


def test_source_cancelled_once_new_shares_locked_and_valued_without_cash_or_phantom_sale():
    e=event();a=account(e)
    a.begin(e.record_date);a.close({e.source_id:10.})
    a.begin(e.ex_date)
    assert e.source_id not in a.positions
    assert a.positions.get(e.target_id,0)==0 and a.available.get(e.target_id,0)==0
    assert a.economic_positions()=={e.target_id:305} and a.cash==0
    assert a.net_asset_value()==305*31
    n=a.close({e.target_id:32.})
    assert n['nav']==305*32 and not a.fills
    assert a.entitlements.entries[-1]['fractional_stock_unallocated']==pytest.approx(.8)
    a.begin(e.credit_date);a.close({e.target_id:33.})
    assert a.positions.get(e.target_id,0)==0 and a.available.get(e.target_id,0)==0
    a.begin(e.listing_date)
    assert a.positions[e.target_id]==a.available[e.target_id]==305
    assert not a.entitlements.stock_claims
    n=a.close({e.target_id:33.})
    assert n['nav']==305*33 and a.cash==0
    assert [r['phase'] for r in a.entitlements.entries]==['exchange_cancel','exchange_accrue','stock_delivery']


def test_global_rounding_and_five_sleeve_ownership_do_not_round_each_sleeve_separately():
    e=event(ratio=Decimal('.7'));a=account(e,quantity=2)
    b=ExchangeSleeves(10000,(),exchanges=(e,));b.cash[:]=0
    b.inventory[0][e.source_id]=1;b.inventory[1][e.source_id]=1
    a.begin(e.record_date);n=a.close({e.source_id:10.});b.capture_record(e.record_date);b.close(a.prices,n['nav'])
    a.begin(e.ex_date);b.apply_entitlements(a.entitlements.entries)
    assert a.entitlements.stock_claims['merge']==1
    assert b.stock_claims['merge'].sum()==1
    assert not any(e.source_id in s for s in b.inventory)
    n=a.close({e.target_id:32.});out=b.close(a.prices,n['nav'])
    assert sum(s['nav'] for s in out)==32.
    a.begin(e.listing_date);b.apply_entitlements(a.entitlements.entries[2:])
    assert sum(s.get(e.target_id,0) for s in b.inventory)==1


def test_existing_acquirer_inventory_is_not_replaced_or_duplicated():
    e=event();a=account(e);a.positions[e.target_id]=7;a.prices[e.target_id]=30.
    a.begin(e.record_date);a.close({e.source_id:10.,e.target_id:30.})
    a.begin(e.ex_date);a.close({e.target_id:32.})
    assert a.positions[e.target_id]==7 and a.economic_positions()[e.target_id]==312
    a.begin(e.listing_date)
    assert a.positions[e.target_id]==312


def test_source_cash_dividend_claim_survives_security_conversion():
    e=event();d=Distribution('div',e.source_id,date(2021,10,20),date(2021,10,21),Decimal('.1'),
        pay_date=date(2021,10,29),evidence='primary-dividend-test')
    a=account(e,distributions=(d,))
    a.begin(d.record_date);a.close({e.source_id:10.})
    a.begin(e.record_date);a.close({e.source_id:10.})
    a.begin(e.ex_date);a.close({e.target_id:32.})
    assert a.entitlements.cash_value()==100. and a.cash==0
    a.begin(d.pay_date);n=a.close({e.target_id:32.})
    assert a.cash==100 and a.entitlements.cash_value()==0 and n['nav']==9860


def test_starting_in_cash_after_record_date_cannot_receive_exchange_consideration():
    e=event();a=ExchangeAccount(load_settings(),distributions=(),exchanges=(e,),capital=10000)
    a.begin(e.ex_date);n=a.close({})
    assert not a.economic_positions() and n['nav']==10000


@pytest.mark.parametrize('mode',['missing_record','missing_reference','short','missed_ex'])
def test_incomplete_or_unsupported_exchange_state_fails_closed(mode):
    e=event();a=account(e,quantity=-100 if mode=='short' else 1000)
    a.begin(e.record_date);a.close({e.source_id:10.})
    if mode=='missing_record':a.exchange_owners.clear()
    if mode=='missing_reference':a.exchange_references.clear()
    with pytest.raises(ValueError):a.begin(e.credit_date if mode=='missed_ex' else e.ex_date)


def test_obsolete_targets_cancelled_without_fabricating_a_cash_sale_or_new_target():
    e=event();targets=[{e.source_id:100,e.target_id:5},{}]
    cancel_exchanged_targets(targets,(e,),e.record_date)
    assert targets[0][e.source_id]==100
    cancel_exchanged_targets(targets,(e,),e.ex_date)
    assert targets==[{e.target_id:5},{}]


@pytest.mark.parametrize('clock',['open','close'])
def test_received_stock_cannot_sell_before_listing_then_fills_with_historical_fees(clock):
    e=event();a=account(e);a.clock=clock;a.strict=True;a.execution_mode='strict'
    a.begin(e.record_date);a.close({e.source_id:10.})
    a.begin(e.ex_date);a.close({e.target_id:32.})
    def execute(day):
        a.opening_quantity_caps={(e.target_id,'long_sell'):305}
        a.official_open[day,e.target_id]=32.
        end=datetime.combine(day,time(9,35) if clock=='open' else time(14,55))
        bar=Bar(e.target_id,e.target_id,end,100000,3200000.,31.,33.,True,True,
            28.,35.,daily_volatility=.02,average_daily_amount=1e8)
        return a.execute(e.target_id,e.target_id,'long_sell',305,31.,bar,
            signal=e.record_date,marks={e.target_id:32.})
    a.begin(e.credit_date)
    assert execute(e.credit_date)==0 and not a.fills and a.cash==0
    a.close({e.target_id:32.})
    a.begin(e.listing_date)
    assert execute(e.listing_date)==305
    assert a.positions.get(e.target_id,0)==0 and a.cash>0
    assert len(a.fills)==1 and a.fills[0]['stamp']>0 and a.fills[0]['commission']>=5
    assert a.fills[0]['fill_at'].time()==(time(9,25) if clock=='open' else time(14,55))


@pytest.mark.parametrize('changes',[{'ratio':Decimal('-1')},{'target_id':'sh.600723'},
    {'terms_notice_date':date(2021,10,23)},{'listing_notice_date':date(2021,11,3)}])
def test_primary_timing_and_economic_identity_are_required(changes):
    with pytest.raises(ValueError):event(**changes)
