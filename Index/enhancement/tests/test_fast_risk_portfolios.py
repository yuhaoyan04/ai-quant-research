import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import study_fast_risk_portfolios as engine


def test_shared_numeric_inputs_are_recursively_readonly():
    a=np.array([1.,2.]);b=np.array([[3.]])
    engine.seal_arrays({'risk':{'root':b},'execution':(a,)})
    with pytest.raises(ValueError):a[0]=4
    with pytest.raises(ValueError):b[0,0]=4


def test_streamed_control_retains_sold_outside_support_and_prior_close_order_units(tmp_path):
    ids=pd.Index(['old','new']);days=['2020-12-31','2021-01-04'];risks={};contexts={};market={}
    for i,day in enumerate(days):
        stamp='2020-12-30' if i==0 else '2020-12-31';member=ids[i:i+1]
        risks[day]=dict(ids=ids,root=np.zeros((1,2)),d=np.ones(2)*.0001,h=np.ones((2,1)),beta_style=np.ones(2),stale=np.zeros(2,bool),risk_date=stamp)
        contexts[day]=dict(ids=member,b=np.ones(1),stamp=stamp,fit_date='',coverage=1.,metadata=pd.DataFrame({'x_eligible':[True],'fallback_reason':['none']},index=member),
            execution=(np.ones(2)*1e12,np.ones(2)*.02,np.ones(2,bool),np.ones(2,bool),np.ones(2)*1e11,np.zeros(2,bool)))
        market[day]=(np.array([1.,1.]) if i==0 else np.array([1.1,1.]),np.ones(2),np.zeros(2,bool))
    target={(day,'passive_weekly'):pd.Series([1.],index=ids[i:i+1]) for i,day in enumerate(days)}
    index=pd.MultiIndex.from_tuples([(d,'passive_weekly') for d in days],names=['trade_date','strategy'])
    engine.STATE=dict(base_risk_payload_sha256='synthetic-risk',ids=ids,risks=risks,contexts=contexts,market=market,calendar=days,targets=target,source_decisions=pd.DataFrame({'status':['passive']*2},index=index))
    public=tmp_path/'public';private=tmp_path/'private';public.mkdir();private.mkdir()
    engine.account('passive_weekly',public,private)
    # Plain arm/year partitions remain readable together, including a wholly sold exited constituent.
    plans=pd.read_parquet(private/'plans');later=plans.loc[plans.trade_date.eq(days[1])].set_index('security_id')
    assert len(list((private/'plans').rglob('*.parquet')))==2 and set(later.index)=={'old','new'}
    assert later.loc['old','current_weight']>0 and later.loc['old','outside'] and later.loc['old','target_weight']==0
    assert later.loc['old','postfill_weight']==0 and later.loc['old','sell_cny']>0
    # The overnight 10% gain stays in cash: the new target quantity was fixed from prior NAV.
    assert later.loc['new','buy_cny']==pytest.approx(later.prior_nav_cny.iat[0],abs=.001)
    assert later.postfill_cash_cny.iat[0]>later.prior_nav_cny.iat[0]*.09
    daily=pd.read_csv(public/'workers/passive_weekly_daily.csv')
    assert len(daily.columns)==20
    np.testing.assert_allclose(daily.prior_cash_cny+daily.sell_cny-daily.buy_cny-daily.fees_cny,daily.post_trade_cash_cny,atol=.001)


def test_k_one_keeps_original_arrays_and_other_scales_preserve_variance_identity():
    root=np.array([[.02,.03],[-.01,.01]]);d=np.array([.0001,.0002]);a=np.array([.03,-.02])
    x,y=engine.scale_risk(root,d,1.)
    assert x is root and y is d
    oldroot=root.copy();oldd=d.copy();x,y=engine.scale_risk(root,d,3.7)
    np.testing.assert_allclose((x@a)@(x@a)+y@(a*a),3.7*((root@a)@(root@a)+d@(a*a)),rtol=1e-14)
    assert np.array_equal(root,oldroot) and np.array_equal(d,oldd)



def fast_fixture():
    day='2020-06-08';risk='2020-06-05';slow=pd.DataFrame([dict(trade_date=day,source_arm=a,k=1.5) for a in engine.SHAPES])
    rows=[dict(trade_date=day,source_arm=engine.SOURCE[a],variant=a,half_life=engine.HALF_LIFE[a],risk_date=risk,n=60,n_eff=30.,slow_k=1.5,fast_ratio=3.,effective_k=3.,last_label_day='2020-06-04',last_known_date=risk,fast_available=True) for a in engine.NEW]
    return pd.DataFrame(rows),[day],{day:{'risk_date':risk}},slow


def test_fast_floor_and_unavailable_warmup_preserve_original_slow():
    f,days,r,slow=fast_fixture();f.loc[0,['n','effective_k','fast_available']]=[59,1.5,False]
    f.loc[1,['fast_ratio','effective_k']]=[.5,1.5]
    c=engine.scale_contexts_from_frame(f,days,r,slow)
    assert c[days[0]][engine.NEW[0]]['effective_k']==1.5
    assert c[days[0]][engine.NEW[1]]['effective_k']==1.5


def test_fast_cannot_weaken_slow_or_apply_before_sixty_labels():
    f,days,r,slow=fast_fixture();f.loc[0,'effective_k']=1.4
    with pytest.raises(AssertionError):engine.scale_contexts_from_frame(f,days,r,slow)
    f,days,r,slow=fast_fixture();f.loc[0,['n','fast_available']]=[59,False]
    with pytest.raises(AssertionError):engine.scale_contexts_from_frame(f,days,r,slow)
    f,days,r,slow=fast_fixture();f.loc[0,['fast_ratio','effective_k','fast_available']]=[np.nan,1.5,False]
    engine.scale_contexts_from_frame(f,days,r,slow)


def test_fast_clock_known_at_prior_session_allowed_current_label_rejected():
    f,days,r,slow=fast_fixture();engine.scale_contexts_from_frame(f,days,r,slow)
    f.loc[0,'last_known_date']=days[0]
    with pytest.raises(AssertionError):engine.scale_contexts_from_frame(f,days,r,slow)
    f,days,r,slow=fast_fixture();f.loc[0,'last_label_day']=r[days[0]]['risk_date']
    with pytest.raises(AssertionError):engine.scale_contexts_from_frame(f,days,r,slow)


def test_slow_floor_requires_exact_parent_float_value():
    f,days,r,slow=fast_fixture();f.loc[0,'slow_k']=np.nextafter(1.5,2.)
    with pytest.raises(AssertionError):engine.scale_contexts_from_frame(f,days,r,slow)
