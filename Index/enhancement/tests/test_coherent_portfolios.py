import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import study_coherent_portfolios as engine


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




def test_single_source_selectors_keep_original_alpha_and_zero_delta():
    a=np.array([.003,-.004,.001]);b=np.array([-.001,-.002,.005])
    for arm,expected in [('hgb_cardinal_common20',a),('hgb_blend_common60',b)]:
        center,delta,mean,difference=engine.coherent_alpha(a,b,arm)
        assert np.array_equal(center,expected) and not delta.any()
        assert np.array_equal(mean,(a+b)*.5) and np.array_equal(difference,(a-b)*.5)
    center,delta,_,_=engine.coherent_alpha(a,b,'hgb_coherent_fast20')
    assert np.array_equal(center,(a+b)*.5) and np.array_equal(delta,(a-b)*.5)
    assert (delta<0).any() and (delta>0).any()


def test_global_worst_reward_is_whole_head_minimum_and_preserves_cancellation():
    a=np.array([.003,.001,0.]);b=np.array([.001,.003,0.]);active=np.array([.02,.02,-.04])
    mean,delta,_,_=engine.coherent_alpha(a,b,'hgb_coherent_fast60')
    global_penalty=abs(delta@active);coordinate_penalty=np.abs(delta)@np.abs(active)
    assert global_penalty==pytest.approx(0.,abs=1e-18) and coordinate_penalty>0
    assert mean@active-global_penalty==pytest.approx(min(a@active,b@active),abs=1e-18)


def test_all_six_accounts_and_frozen_mean_box_keep_identical_common_covariance():
    rows={}
    for base,ks in [('hgb_cardinal',(2.,4.)),('hgb_blend_cubic',(3.,2.5))]:
        for half,k in zip((20,60),ks):
            rows[base+'_fast'+str(half)]=dict(effective_k=k,slow_k=1.5,n=100,n_eff=50.,half_life=half,last_label_day='2020-06-04',last_known_date='2020-06-05')
    out=engine.common_scales({'2020-06-08':rows})['2020-06-08']
    assert len(rows)==4
    for arm in engine.NEW:
        assert out[arm]['effective_k']==(3. if arm.endswith('20') else 4.)
        assert out[arm]['slow_k']==1.5 and out[arm]['effective_k']==out['hgb_mean_fast'+arm[-2:]]['effective_k']
