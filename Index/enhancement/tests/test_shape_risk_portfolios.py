import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import study_shape_risk_portfolios as engine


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


def test_old_cubic_has_no_model_fit_dependency():
    frame=pd.DataFrame({'source_model_fit_date_old_cubic':[None,None],'source_model_fit_date':['2026-01-01']*2})
    assert engine.lane_fit_date(frame,'old_cubic','2020-01-02')==''
    frame['source_model_fit_date_old_cubic']='2020-01-01'
    with pytest.raises(AssertionError):engine.lane_fit_date(frame,'old_cubic','2020-01-02')


def test_model_shape_requires_original_annual_fit_before_execution():
    frame=pd.DataFrame({'source_model_fit_date_hgb_cardinal':['2020-01-01']*2})
    assert engine.lane_fit_date(frame,'hgb_cardinal','2020-01-02')=='2020-01-01'
    frame['source_model_fit_date_hgb_cardinal']='2021-01-01'
    with pytest.raises(AssertionError):engine.lane_fit_date(frame,'hgb_cardinal','2020-01-02')


def test_k_one_keeps_original_arrays_and_other_scales_preserve_variance_identity():
    root=np.array([[.02,.03],[-.01,.01]]);d=np.array([.0001,.0002]);a=np.array([.03,-.02])
    x,y=engine.scale_risk(root,d,1.)
    assert x is root and y is d
    oldroot=root.copy();oldd=d.copy();x,y=engine.scale_risk(root,d,3.7)
    np.testing.assert_allclose((x@a)@(x@a)+y@(a*a),3.7*((root@a)@(root@a)+d@(a*a)),rtol=1e-14)
    assert np.array_equal(root,oldroot) and np.array_equal(d,oldd)


def scale_fixture():
    day='2020-06-08';risk='2020-06-05'
    rows=[dict(trade_date=day,source_arm=a,risk_date=risk,n=13,k=(26+13*3)/(26+13),sumVr=3.,sumVf=1.,last_label_end='2020-06-04',last_available_date=risk) for a in engine.SHAPES]
    return pd.DataFrame(rows),[day],{day:{'risk_date':risk}}


def test_mature_clock_allows_known_on_risk_date_but_rejects_current_execution():
    f,days,risks=scale_fixture();c=engine.scale_contexts_from_frame(f,days,risks)
    assert len(c[days[0]])==4
    f.loc[0,'last_available_date']=days[0]
    with pytest.raises(AssertionError):engine.scale_contexts_from_frame(f,days,risks)


def test_mature_clock_rejects_end_at_risk_date_and_unmature_scale():
    f,days,risks=scale_fixture();f.loc[0,'last_label_end']=risks[days[0]]['risk_date']
    with pytest.raises(AssertionError):engine.scale_contexts_from_frame(f,days,risks)
    f,days,risks=scale_fixture();f.loc[0,'n']=12
    with pytest.raises(AssertionError):engine.scale_contexts_from_frame(f,days,risks)
    f,days,risks=scale_fixture();f.loc[0,['n','k','last_available_date']]=[0,1.,days[0]]
    with pytest.raises(AssertionError):engine.scale_contexts_from_frame(f,days,risks)
