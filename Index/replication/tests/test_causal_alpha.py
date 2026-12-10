from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'enhancement/scripts'))
from study_causal_alpha import LEGS, forecast, label, profile, rank


def test_forecast_excludes_unavailable_label_and_shrinks_small_sample():
    stamp = pd.Timestamp('2022-03-01')
    history = [dict(known_date=stamp-pd.Timedelta(days=30-i),
                    **{leg: (.03 + .001*i, .01) for leg in LEGS}) for i in range(13)]
    future = dict(known_date=stamp+pd.Timedelta(days=1),**{leg:(1.,1.) for leg in LEGS})
    w,b,n,end = forecast(history+[future],stamp)
    assert n==13 and end<stamp
    np.testing.assert_allclose(w,[1/3]*3)
    np.testing.assert_allclose(b,[.01/3]*3)
    np.testing.assert_allclose(forecast(history[:12],stamp)[1],np.zeros(3))


def test_labels_use_observed_endpoint_on_same_segment_and_later_availability():
    idx = list('abcd')
    entry = pd.Series([10.,10.,np.nan,12.],idx)
    exit_ = pd.Series([11.,5.,12.,np.nan],idx)
    pre = pd.Series(pd.Timestamp('2024-01-02'),idx)
    post = pd.Series(pd.Timestamp('2024-01-10'),idx)
    y,known = label(entry,exit_,pd.Series([True,False,True,True],idx),pre,post)
    assert y['a']==pytest.approx(.1) and y.dropna().index.tolist()==['a']
    assert known==post['a']


def test_industry_ranking_and_quintiles_respect_declared_direction():
    industry = pd.Series(['one']*10+['two']*10)
    r = pd.Series(np.r_[np.arange(10),np.arange(100,110)],dtype=float)
    signal = r.groupby(industry).transform(rank)
    assert np.allclose(signal.groupby(industry).mean(),0.)
    stats = profile(signal,signal*.02)
    assert stats['rank_ic']==pytest.approx(1.)
    assert stats['q5']>stats['q1'] and stats['slope']>0


def test_adversarial_future_label_changes_leave_every_earlier_prediction_unchanged():
    dates = pd.date_range('2021-01-01',periods=26,freq='W-FRI')
    cutoff = dates[18]
    rng = np.random.default_rng(18)
    history = [dict(known_date=t,**{k:(rng.normal(.03,.04),rng.normal(.004,.002)) for k in LEGS})
               for t in dates]
    altered = [dict(h) for h in history]
    for h in altered:
        if h['known_date']>cutoff:
            h.update({k:(.99, 1e4) for k in LEGS})
    scores = np.array([-.72,.41,.95])
    for prior_close in dates[:19]:
        w,slopes,n,last = forecast(history,prior_close)
        w2,slopes2,n2,last2 = forecast(altered,prior_close)
        assert scores@(w*slopes) == scores@(w2*slopes2)
        assert n==n2 and last==last2 and last<=prior_close
