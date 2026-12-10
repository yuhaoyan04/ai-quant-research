import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from build_mature_oldsignal_risk_scale import prepare_reference,strict_scale,build_scales,scale_risk_arrays


def calendar():return pd.bdate_range('2019-01-01','2024-12-31').strftime('%Y-%m-%d').tolist()


def reference():
    dates=pd.bdate_range('2020-01-06',periods=500)[::5]
    end=pd.bdate_range('2019-01-01','2024-12-31')
    return pd.DataFrame(dict(trade_date=dates.strftime('%Y-%m-%d'),label_end=[end[end.get_loc(d)+19].strftime('%Y-%m-%d') for d in dates],book='active',model='fresh',forecast_variance=1.,realized_variance=4.))


def test_label_available_on_current_decision_is_not_mature():
    cal=calendar();q=prepare_reference(reference(),cal);day=q.label_available_date.iloc[20];risk=cal[cal.index(day)-1]
    before=strict_scale(q,day,risk)
    q.loc[q.label_available_date.eq(day),'realized_variance']=1e12
    assert strict_scale(q,day,risk)==before


def test_available_on_risk_date_is_allowed_but_label_end_must_precede_risk_date():
    cal=calendar();q=prepare_reference(reference(),cal);available=q.label_available_date.iloc[20]
    decision=cal[cal.index(available)+1]
    row=strict_scale(q,decision,available)
    assert row['last_available_date']==available and row['last_label_end']<available


def test_future_label_perturbation_leaves_all_earlier_scales_unchanged():
    cal=calendar();q=prepare_reference(reference(),cal);days=cal[cal.index('2020-02-03'):cal.index('2021-12-31'):5]
    decisions=pd.DataFrame({'trade_date':days,'risk_date':[cal[cal.index(d)-1] for d in days]})
    boundary=days[40];old=build_scales(q,decisions)
    q.loc[q.label_available_date.ge(boundary),['forecast_variance','realized_variance']]*=[.01,1e6]
    new=build_scales(q,decisions)
    pd.testing.assert_frame_equal(old.loc[old.trade_date.le(boundary)],new.loc[new.trade_date.le(boundary)],check_exact=True)


def test_prefix_replay_uses_no_later_reference_or_calendar_session():
    cal=calendar();q=prepare_reference(reference(),cal);days=cal[cal.index('2020-02-03'):cal.index('2021-12-31'):5]
    decisions=pd.DataFrame({'trade_date':days,'risk_date':[cal[cal.index(d)-1] for d in days]});full=build_scales(q,decisions)
    cutoff=days[40];prefix=decisions.loc[decisions.trade_date.le(cutoff)]
    shorter=prepare_reference(reference().loc[reference().label_end.lt(prefix.risk_date.iloc[-1])],cal[:cal.index(cutoff)])
    actual=build_scales(shorter,prefix)
    pd.testing.assert_frame_equal(full.iloc[:len(prefix)].reset_index(drop=True),actual,check_exact=True)


def test_thirteen_window_warmup_no_clipping_and_trailing_364_days():
    cal=calendar();q=prepare_reference(reference(),cal)
    earliest=q.label_available_date.iloc[11];day=cal[cal.index(earliest)+1];r=cal[cal.index(day)-1]
    row=strict_scale(q,day,r);assert row['n']==12 and row['k']==1 and row['warmup']
    available=q.label_available_date.iloc[12];day=cal[cal.index(available)+1];r=cal[cal.index(day)-1]
    q.realized_variance=.25;row=strict_scale(q,day,r)
    assert row['n']==13 and row['k']==.75 and not row['warmup']
    day='2021-12-31';risk=cal[cal.index(day)-1];old=strict_scale(q,day,risk)
    cutoff=str((pd.Timestamp(day)-pd.Timedelta(days=364)).date());q.loc[q.trade_date.lt(cutoff),'realized_variance']=1e12
    assert strict_scale(q,day,risk)==old


def test_scaling_is_covariance_level_only_and_one_returns_original_arrays():
    root=np.array([[.01,.02],[.005,-.01]]);d=np.array([.0002,.0004]);a=np.array([.03,-.03])
    rawroot=root.copy();rawd=d.copy();r0,d0=scale_risk_arrays(root,d,1.)
    assert r0 is root and d0 is d
    r1,d1=scale_risk_arrays(root,d,4.)
    np.testing.assert_array_equal(root,rawroot);np.testing.assert_array_equal(d,rawd)
    sigma=root.T@root+np.diag(d);scaled=r1.T@r1+np.diag(d1)
    np.testing.assert_allclose(scaled,4*sigma)
    np.testing.assert_allclose(scaled/np.sqrt(np.outer(np.diag(scaled),np.diag(scaled))),sigma/np.sqrt(np.outer(np.diag(sigma),np.diag(sigma))))
    assert np.isclose(a@scaled@a,4*(a@sigma@a))
