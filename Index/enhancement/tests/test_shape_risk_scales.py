import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from build_shape_risk_scales import window_clock,proxy_variance,mature_scale,scale_arrays,forward_diagnostics
from check_shape_risk_scales import arithmetic


def calendar():return pd.Index(pd.bdate_range('2019-01-01','2024-12-31').strftime('%Y-%m-%d'))


def sample_windows():
    cal=calendar();starts=pd.bdate_range('2020-01-06',periods=500)[::5].strftime('%Y-%m-%d')
    rows=[]
    for arm in ['ridge_cardinal','hgb_cardinal']:
        for d in starts:
            i=cal.get_loc(d);rows.append(dict(source_decision_date=d,source_arm=arm,source_risk_date=cal[i-1],label_start=cal[i+1],label_end=cal[i+20],label_available_date=cal[i+21],proxy_available=True,strict_available=True,forecast_variance=1.,realized_variance_proxy=4.,unknown_leg_days=0,unknown_abs_weight_day_sum=0.))
    return pd.DataFrame(rows)


def test_window_starts_strictly_after_decision_and_known_after_last_session():
    cal=calendar();future,known=window_clock(cal,'2020-01-06');i=cal.get_loc('2020-01-06')
    assert len(future)==20 and future[0]==cal[i+1] and future[-1]==cal[i+20] and known==cal[i+21]


def test_only_absent_rows_receive_explicit_zero_proxy_and_missing_is_flagged():
    ret=np.column_stack([np.arange(20)*.001,np.full(20,np.nan)]);present=np.column_stack([np.ones(20,dtype=bool),np.zeros(20,dtype=bool)])
    available=np.full((20,2),'2020-02-03');available[:,1]='';a=np.array([.03,-.02])
    before=ret.copy();r=proxy_variance(ret,present,available,a,'2020-02-04')
    np.testing.assert_array_equal(ret,before)
    np.testing.assert_allclose(r['realized_variance_proxy'],np.var(ret[:,0]*a[0],ddof=1),rtol=1e-14)
    assert r['proxy_available'] and not r['strict_available'] and r['unknown_leg_days']==20
    np.testing.assert_allclose(r['unknown_abs_weight_day_sum'],20*.02)
    np.testing.assert_allclose(r['unknown_signed_weight_day_sum'],-20*.02)
    assert 'unknown_economic_return' in r['missing_reason']


def test_existing_invalid_row_is_unavailable_not_absent_zero():
    ret=np.arange(40,dtype=float).reshape(20,2)*.001;ret[0,0]=np.nan
    r=proxy_variance(ret,np.ones((20,2),dtype=bool),np.full((20,2),'2020-02-03'),[.03,-.02],'2020-02-04')
    assert not r['proxy_available'] and np.isnan(r['realized_variance_proxy']) and r['invalid_existing_row_leg_days']==1 and r['unknown_leg_days']==0


def test_actual_late_availability_delays_known_and_beyond_boundary_is_censored():
    ret=np.arange(40,dtype=float).reshape(20,2)*.001;p=np.ones((20,2),dtype=bool);a=np.full((20,2),'2020-02-03')
    a[0,0]='2020-02-20';r=proxy_variance(ret,p,a,[.03,-.02],'2020-02-04')
    assert r['label_available_date']=='2020-02-20' and r['proxy_available']
    a[0,0]='2025-01-02';r=proxy_variance(ret,p,a,[.03,-.02],'2020-02-04')
    assert not r['proxy_available'] and 'known_after_development' in r['missing_reason']


def test_missing_quote_availability_is_unavailable_and_terminal_window_is_retained():
    ret=np.arange(40,dtype=float).reshape(20,2)*.001;p=np.ones((20,2),dtype=bool);a=np.full((20,2),'2020-02-03');a[0,0]=''
    r=proxy_variance(ret,p,a,[.03,-.02],'2020-02-04');assert not r['proxy_available'] and r['missing_availability_leg_days']==1
    cal=calendar();f,k=window_clock(cal,'2024-12-30');assert len(f)==1 and not k
    r=proxy_variance(ret[:1],p[:1],a[:1],[.03,-.02],k);assert not r['proxy_available'] and np.isnan(r['realized_variance_proxy'])


def test_future_label_perturbation_and_other_arm_do_not_change_past_scale():
    q=sample_windows();cal=calendar();boundary='2020-12-07';risk=cal[cal.get_loc(boundary)-1]
    original=mature_scale(q,boundary,risk,'ridge_cardinal')
    q.loc[q.label_available_date.ge(boundary),'realized_variance_proxy']=1e12
    q.loc[q.source_arm.eq('hgb_cardinal'),'realized_variance_proxy']=1e30
    assert mature_scale(q,boundary,risk,'ridge_cardinal')==original


def test_strict_known_before_trade_end_before_risk_and_available_equal_risk_allowed():
    q=sample_windows();cal=calendar();available=q.label_available_date.iloc[20];day=cal[cal.get_loc(available)+1]
    r=mature_scale(q,day,available,'ridge_cardinal');assert r['last_available_date']==available and r['last_label_end']<available
    earlier=mature_scale(q,available,cal[cal.get_loc(available)-1],'ridge_cardinal')
    q.loc[q.label_available_date.eq(available),'realized_variance_proxy']=1e20
    assert mature_scale(q,available,cal[cal.get_loc(available)-1],'ridge_cardinal')==earlier


def test_minimum13_shrinkage_no_clipping_and_source_start_364_day_filter():
    q=sample_windows();q.realized_variance_proxy=.25;cal=calendar();available=q.label_available_date.iloc[12];day=cal[cal.get_loc(available)+1]
    r=mature_scale(q,day,available,'ridge_cardinal');assert r['n']==13 and r['k']==.75
    available=q.label_available_date.iloc[11];day=cal[cal.get_loc(available)+1];r=mature_scale(q,day,available,'ridge_cardinal');assert r['n']==12 and r['k']==1
    day='2021-12-31';risk=cal[cal.get_loc(day)-1];before=mature_scale(q,day,risk,'ridge_cardinal');cutoff=str((pd.Timestamp(day)-pd.Timedelta(days=364)).date())
    q.loc[q.source_decision_date.lt(cutoff),'realized_variance_proxy']=1e30
    assert mature_scale(q,day,risk,'ridge_cardinal')==before


def test_prefix_and_independent_scalar_arithmetic_agree():
    q=sample_windows();day='2021-03-01';cal=calendar();risk=cal[cal.get_loc(day)-1]
    full=mature_scale(q,day,risk,'ridge_cardinal');prefix=q.loc[q.label_available_date.lt(day)]
    assert mature_scale(prefix,day,risk,'ridge_cardinal')==full
    e=arithmetic(q,day,risk,'ridge_cardinal')
    assert e['n']==full['n'];np.testing.assert_allclose([e['k'],e['sumVr'],e['sumVf']],[full['k'],full['sumVr'],full['sumVf']],rtol=1e-14)


def test_root_d_level_scaling_and_identity_for_k1():
    root=np.array([[.01,.02],[.005,-.01]]);d=np.array([.0002,.0004]);r0,d0=scale_arrays(root,d,1.)
    assert r0 is root and d0 is d
    r1,d1=scale_arrays(root,d,3.);np.testing.assert_allclose(r1.T@r1+np.diag(d1),3*(root.T@root+np.diag(d)))


def test_forward_diagnostics_use_source_t_k_and_never_fit_to_that_label():
    q=sample_windows().iloc[:20].copy();sc=[]
    for r in q.itertuples():sc.append(mature_scale(q,r.source_decision_date,r.source_risk_date,r.source_arm))
    f,s=forward_diagnostics(q,pd.DataFrame(sc))
    np.testing.assert_array_equal(f.scaled_forecast_variance,f.forecast_variance*f.k_at_source_decision)
    q.loc[q.index[-1],'realized_variance_proxy']=1e9
    after=mature_scale(q,q.source_decision_date.iloc[-1],q.source_risk_date.iloc[-1],'ridge_cardinal')
    assert after==sc[-1]
