import numpy as np
import pandas as pd
import pytest

from development_v2_execution import Account, Decision, attribution, development_day, read_alpha, run_account, target


def sample():
    ids=pd.Index([f's{i:03}' for i in range(128)])
    b=pd.Series(1/128.,index=ids)
    risk=dict(ids=ids,h=np.ones((128,1)),beta_style=np.ones(128),root=np.zeros((1,128)),
              d=np.full(128,.0004),stale=np.zeros(128,bool),risk_date='2020-01-03')
    ctx=Decision(b,risk,np.full(128,1e9),np.full(128,.02),np.full(128,5e7),np.zeros(128,bool),1.)
    return ids,b,ctx


def test_zero_signal_has_feasible_hold_and_risk_scaling():
    ids,b,ctx=sample()
    ac=Account('test',b.to_numpy()*1e9,0.)
    for mechanism in ('A','B','C'):
        w,status,proof,alpha,k=target(ac,ids,ctx,'2020-01-06',b*0,mechanism)
        assert 'retain' not in status and abs(w-b).max()<1e-6 and proof['expected_cost']<1e-8
        assert np.isclose(proof['predicted_te'],np.sqrt(252*.0004*sum((w-b)**2)),atol=1e-10)


def test_alpha_clock_and_units(tmp_path):
    ids,b,_=sample();day='2020-01-06';prior='2020-01-03'
    rows=pd.DataFrame(dict(candidate='synthetic',security_id=ids,trade_date=day,signal_date=prior,
        available_date=day,units='expected_simple_return_5_sessions',alpha=0.))
    path=tmp_path/'signals.parquet'
    rows.to_parquet(path)
    read_alpha(path,'synthetic',{day:b},{day:prior},'B')
    with pytest.raises(ValueError):
        read_alpha(path,'synthetic',{day:b},{day:prior},'A')
    rows.loc[0,'available_date']='2020-01-07';rows.to_parquet(path)
    with pytest.raises(ValueError):
        read_alpha(path,'synthetic',{day:b},{day:prior},'B')
    with pytest.raises(ValueError):
        development_day('2025-01-02')


def test_funded_open_and_daily_active_bridge():
    ids,b,ctx=sample();days=['2020-01-06','2020-01-07'];day=days[0]
    n=len(ids)
    def market(stamp):
        gain=np.linspace(.995,1.005,n)
        return np.ones(n),gain,np.ones(n,bool),np.ones(n,bool),ctx.capacity,np.zeros(n,bool)
    def run(signal):
        return run_account('synthetic','B',ids,days,{day:b},{day:ctx},{day:signal},market,{day:'2020-01-03'})
    s,dec,plan=run(pd.Series(np.linspace(-.03,.03,n),index=ids))
    control=run(b*0)[0]
    out=attribution(s,control)
    assert len(s)==2 and len(plan)==128 and dec.guarded_expected_cost.iloc[0]>0
    assert dec.filled_cost_fraction.iloc[0]>0 and np.isfinite(out).all().all()
    bad=s.copy();bad.loc[1,'net_return']+=.001
    with pytest.raises(ValueError):
        attribution(bad,control)


def test_robust_floor_and_horizon_preserve_original_te_budget():
    from dataclasses import replace
    ids,b,ctx=sample()
    ctx=replace(ctx,k=.25)
    ac=Account('test',b.to_numpy()*1e9,0.)
    alpha=pd.Series(np.linspace(-.03,.03,len(ids)),index=ids)
    for mechanism,expected_k in [('A',.25),('B',.25),('C',1.)]:
        w,status,proof,_,k=target(ac,ids,ctx,'2020-01-06',alpha,mechanism)
        assert 'retain' not in status and k==expected_k
        actual=np.sqrt(252*k*.0004*sum((w-b)**2))
        assert actual<=.0064+2e-6 and abs(actual-proof['predicted_te'])<1e-10


def test_heuristic_horizon_changes_soft_risk_only_and_accepts_old_units(tmp_path):
    from dataclasses import replace
    ids,b,ctx=sample()
    # Low friction interior optimum: five-times soft variance shrinks active risk.
    ctx=replace(ctx,volatility=np.zeros(len(ids)))
    account=Account('synthetic',b.to_numpy()*1e9,0.)
    alpha=pd.Series(np.linspace(-.0015,.0015,len(ids)),index=ids)
    outputs={}
    for method in ('A','D'):
        w,status,proof,_,_=target(account,ids,ctx,'2020-01-06',alpha,method)
        assert 'retain' not in status and proof['predicted_te']<=.0064+2e-6
        outputs[method]=np.sum((w-b)**2)
    assert outputs['D']<outputs['A']
    path=tmp_path/'old.parquet'
    pd.DataFrame(dict(candidate='C1',trade_date='2020-01-06',signal_date='2020-01-03',available_date='2020-01-06',
                      units='legacy_scaled_score',security_id=ids,alpha=alpha.values)).to_parquet(path)
    read_alpha(path,'C1',{'2020-01-06':b},{'2020-01-06':'2020-01-03'},'D')
