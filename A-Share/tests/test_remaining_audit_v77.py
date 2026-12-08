from datetime import date,timedelta,datetime,time
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
import os,subprocess,sys
import numpy as np,pandas as pd,pytest
from quant_research.convex_risk_weights import risk_weights
from quant_research.account_audit_v77 import metrics,reconcile


@pytest.mark.parametrize('key',['market_sigma','risk_aversion','alpha_scale','turnover_cost','beta_cap','name_cap'])
@pytest.mark.parametrize('value',[np.nan,np.inf,-np.inf])
def test_optimizer_rejects_each_nonfinite_control(key,value):
    args=dict(score=np.arange(40),beta=np.full(40,.5),residual_sigma=np.full(40,.02),market_sigma=.01,previous=np.full(40,.025));args[key]=value
    with pytest.raises(ValueError,match='controls'):risk_weights(**args)


def test_drawdown_includes_initial_capital_and_inception_cost():
    d=pd.to_datetime(['2020-01-02','2020-01-03']);r=metrics([99e6,99e6],d)
    assert r['max_drawdown']==pytest.approx(.01) and r['cagr']<0


def test_zero_volatility_and_calendar_metric_validation():
    d=pd.to_datetime(['2020-01-02','2020-01-03']);r=metrics([1e8,1e8],d)
    assert r['sharpe']==0 and r['calmar'] is None
    with pytest.raises(ValueError):metrics([1e8,1e8],d[::-1])
    with pytest.raises(ValueError):metrics([1e8,np.nan],d)


def test_partial_fill_target_persists_and_t1_prevents_same_day_sale():
    from short_account_v62 import ShortAccount
    from quant_research.intraday_backtest import load_settings,Bar
    sid='sh.600000';d=date(2024,1,2)
    settings=replace(load_settings(slippage='vwap_with_impact'),max_participation=Decimal('.05'),average_fill_price=True,volatility_impact_coefficient=Decimal('.5'))
    a=ShortAccount(settings,distributions=(),capital=100000,execution_mode='strict',clock='close')
    def bar(day):return Bar(security_id=sid,instrument_id=sid,end=datetime.combine(day,time(14,55)),shares=10000,amount=100000,low=10,high=10,data_valid=True,limits_known=True,lower_limit=9,upper_limit=11,daily_volatility=.02,average_daily_amount=1e8)
    a.begin(d);marks={sid:10};first=a.execute(sid,sid,'long_buy',1000,10,bar(d),signal=d-timedelta(days=1),marks=marks)
    assert a.positions[sid]==500
    a.execute(sid,sid,'long_sell',500,10,bar(d),signal=d-timedelta(days=1),marks=marks)
    assert a.positions[sid]==500
    a.close(marks);d+=timedelta(days=1);a.begin(d)
    target=1000;remaining=target-a.positions[sid];assert remaining==500
    a.execute(sid,sid,'long_buy',remaining,10,bar(d),signal=d-timedelta(days=1),marks=marks)
    assert a.positions[sid]==1000


def test_explicit_entitlement_assertion_transform_survives_optimization(tmp_path):
    from audit_detail_v77 import ExplicitAssertions
    import ast
    tree=ExplicitAssertions().visit(ast.parse('assert False, "bad distribution"'));ast.fix_missing_locations(tree)
    with pytest.raises(ValueError,match='bad distribution'):exec(compile(tree,'test','exec',optimize=2),{})


def test_optimizer_guard_survives_python_optimization():
    env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1]/'src'))
    code='import numpy as np;from quant_research.convex_risk_weights import risk_weights;risk_weights(np.arange(40),np.full(40,.5),np.full(40,.02),np.nan,np.full(40,.025))'
    r=subprocess.run([sys.executable,'-O','-c',code],env=env,capture_output=True,text=True)
    assert r.returncode!=0 and 'portfolio controls' in r.stderr


def ledger_case():
    days=[date(2024,1,2)+timedelta(days=i) for i in range(3)]
    n=pd.DataFrame(dict(trade_date=days,nav=[1e8,99999999,100000099],cash=[1e8,99998999,99998999],fees=[0,1,0],borrow_fee=[0,0,0],overnight_pnl=[0,0,0],intraday_pnl=[0,0,100],corporate_action_pnl=[0,0,0]))
    n['return']=n.nav/np.r_[1e8,n.nav.to_numpy()[:-1]]-1
    p=pd.DataFrame(dict(trade_date=days[1:],security_id=['sh.600000']*2,shares=[100,100],mark=[10,11],value=[1000,1100],**{f'sleeve_{i}_shares':[100,100] if i==0 else [0,0] for i in range(5)}))
    f=pd.DataFrame([dict(trade_date=days[1],signal_date=days[0],security_id='sh.600000',reference_at=datetime.combine(days[1],time(14,45)),submitted_at=datetime.combine(days[1],time(14,49)),fill_at=datetime.combine(days[1],time(14,55)),shares=100,side='buy',old_shares=0,new_shares=100,fill_price=10,notional=1000,fee=1,commission=1,stamp=0,transfer=0,fixed_fee=0,cash_before=1e8,cash_after=99998999)])
    sleeves=[]
    for j,day in enumerate(days):
        for i in range(5):sleeves.append(dict(trade_date=day,sleeve=i,nav=(n.nav.iloc[j]-8e7) if i==0 else 2e7,cash=(n.cash.iloc[j]-8e7) if i==0 else 2e7,return_contribution=n['return'].iloc[j] if i==0 else 0))
    return n,p,f,pd.DataFrame(),pd.DataFrame(),pd.DataFrame(sleeves)


def test_saved_ledger_oracle_detects_cash_inventory_and_attribution_corruption():
    case=ledger_case();assert reconcile(*case)['cash']==0
    for field,column in [(0,'cash'),(1,'shares'),(5,'return_contribution')]:
        changed=[x.copy() for x in case];changed[field].loc[changed[field].index[-1],column]+=1
        with pytest.raises(ValueError):reconcile(*changed)


