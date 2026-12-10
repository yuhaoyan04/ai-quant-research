import numpy as np
import pandas as pd
from audit_mature_risk_calibration import mature_scale, transform


def history():
    dates=pd.date_range('2020-01-01',periods=80,freq='7D')
    return pd.DataFrame(dict(trade_date=dates.strftime('%Y-%m-%d'),label_end=(dates+pd.Timedelta(days=27)).strftime('%Y-%m-%d'),forecast_variance=1.,realized_variance=4.,book='active',model='fresh'))


def test_future_labels_cannot_change_prior_scale():
    f=history();day=f.trade_date.iloc[40]
    a=mature_scale(f,day)
    f.loc[f.label_end.ge(day),'realized_variance']=1e9
    assert mature_scale(f,day)==a


def test_label_ending_on_decision_is_not_mature():
    f=history();day=f.label_end.iloc[30]
    a=mature_scale(f,day)
    f.loc[f.label_end.eq(day),'realized_variance']=1e12
    assert mature_scale(f,day)==a


def test_warmup_prior_and_trailing_52_week_history():
    f=history();scale,n,warmup,_=mature_scale(f,f.trade_date.iloc[10])
    assert n<13 and scale==1 and warmup
    day=f.trade_date.iloc[-1];scale,n,warmup,last=mature_scale(f,day)
    assert n>=13 and not warmup and scale==(26+n*4)/(26+n)
    f.loc[pd.to_datetime(f.trade_date).lt(pd.Timestamp(day)-pd.Timedelta(days=364)),'realized_variance']=1e9
    assert mature_scale(f,day)[0]==scale


def test_prefix_replay_is_unchanged_by_future_label_perturbation():
    f=history();out=transform(f);boundary=f.trade_date.iloc[50]
    f.loc[f.label_end.ge(boundary),'realized_variance']*=100
    changed=transform(f)
    a=out.loc[out.trade_date.le(boundary),['trade_date','calibration','variance_scale']].reset_index(drop=True)
    b=changed.loc[changed.trade_date.le(boundary),['trade_date','calibration','variance_scale']].reset_index(drop=True)
    pd.testing.assert_frame_equal(a,b)
