from datetime import date,timedelta
import numpy as np
import pandas as pd
import pytest
from quant_research.leg_attribution import attribute


def frame(rows):return pd.DataFrame(rows)


def setup(values,fees,borrow):
    days=[date(2025,1,2)+timedelta(days=i) for i in range(len(values))]
    nav=frame([dict(trade_date=d,nav=v,fees=f,borrow_fee=b,slippage=0.) for d,v,f,b in zip(days,values,fees,borrow)])
    nav['return']=nav.nav/nav.nav.shift().fillna(1000)-1
    return days,nav


def fill(d,kind,q,notional,fee):
    return dict(trade_date=d,security_id='a',kind=kind,side='sell' if kind in ['long_sell','short_open'] else 'buy',shares=q,notional=notional,fee=fee,slippage=0.)


def test_buy_then_sell_uses_actual_cash_and_separates_fees():
    d,n=setup([1000,999,1018],[0,1,1],[0,0,0])
    p=frame([dict(trade_date=d[1],security_id='a',value=100)])
    f=frame([fill(d[1],'long_buy',10,100,1),fill(d[2],'long_sell',10,120,1)])
    out,_=attribute(n,p,f,frame([]),frame([]),frame([]),frame([]),initial_capital=1000)
    np.testing.assert_allclose(out.long_net_pnl,[0,-1,19]);assert out.short_net_pnl.eq(0).all()


def test_short_ex_dividend_price_gain_is_cancelled_by_compensation():
    d,n=setup([1000,998,997,1005],[0,1,0,1],[0,1,1,1])
    p=frame([dict(trade_date=d[1],security_id='a',value=-100),dict(trade_date=d[2],security_id='a',value=-90)])
    f=frame([fill(d[1],'short_open',10,100,1),fill(d[3],'cover',10,80,1)])
    a=frame([dict(trade_date=d[2],security_id='a',cash_delta=-10,record_shares=-10,inventory_delta=0,old_shares=-10)])
    b=frame([dict(trade_date=day,security_id='a',fee=1) for day in d[1:]])
    out,_=attribute(n,p,f,a,frame([]),frame([]),b,initial_capital=1000)
    np.testing.assert_allclose(out.short_security_pnl,[0,0,0,10]);np.testing.assert_allclose(out.short_net_pnl,[0,-2,-1,8])


def test_dividend_claim_and_later_payment_are_not_counted_twice():
    d,n=setup([1000,999,999,999],[0,1,0,0],[0,0,0,0])
    p=frame([dict(trade_date=day,security_id='a',value=v) for day,v in zip(d[1:],[100,90,90])])
    f=frame([fill(d[1],'long_buy',10,100,1)])
    a=frame([dict(trade_date=d[2],security_id='a',event_id='div',cash_delta=0,record_shares=10,inventory_delta=0,old_shares=10),
             dict(trade_date=d[3],security_id='a',event_id='div',cash_delta=10,record_shares=np.nan,inventory_delta=0,old_shares=10)])
    c=frame([dict(trade_date=d[2],security_id='a',cash_claim=10,stock_claim=0,mark=9,subscription_deposit=0)])
    out,_=attribute(n,p,f,a,frame([]),c,frame([]),initial_capital=1000)
    np.testing.assert_allclose(out.long_net_pnl,[0,-1,0,0])


def test_crossing_from_short_to_long_does_not_move_short_profit_to_long():
    d,n=setup([1000,999,1017],[0,1,2],[0,0,0])
    p=frame([dict(trade_date=d[1],security_id='a',value=-100),dict(trade_date=d[2],security_id='a',value=80)])
    f=frame([fill(d[1],'short_open',10,100,1),fill(d[2],'cover',10,80,1),fill(d[2],'long_buy',10,80,1)])
    out,_=attribute(n,p,f,frame([]),frame([]),frame([]),frame([]),initial_capital=1000)
    np.testing.assert_allclose(out.long_net_pnl,[0,0,-1]);np.testing.assert_allclose(out.short_net_pnl,[0,-1,19])
