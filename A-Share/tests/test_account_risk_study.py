from datetime import date
from types import SimpleNamespace
import numpy as np
import pytest
from quant_research.account_risk_study import known_background


def test_background_uses_other_actual_ownership_not_unfilled_targets_or_future_prices():
    f=dict(names=['market_beta_60d'],index={'a':0},raw=np.array([[.5]]))
    d=dict(signal_date=date(2024,1,2),trade_date=date(2024,1,3),
           actual={'a':1000,'b':200},sleeve_actual={'a':200},
           known_marks={'b':30.},other_targets={'a':9999999})
    rows={'a':SimpleNamespace(decision_quote=10.,close=9999.,volume=0)}
    h,beta,info=known_background(['a'],rows,f,d,2000.)
    np.testing.assert_allclose(h,[.8]); assert beta == 1.
    assert info['fallback_beta_weight']==.6 and info['fallback_beta_names']==1
    rows['a'].close=1.; rows['a'].volume=1e20; d['other_targets']['a']=0
    h2,b2,_=known_background(['a'],rows,f,d,2000.)
    np.testing.assert_array_equal(h,h2); assert beta==b2


def test_background_rejects_negative_ownership_and_missing_mark():
    f=dict(names=['market_beta_60d'],index={},raw=np.empty((0,1)))
    d=dict(signal_date=date(2024,1,2),trade_date=date(2024,1,3),
           actual={'a':1},sleeve_actual={'a':2},known_marks={})
    with pytest.raises(ValueError,match='negative'): known_background([],{},f,d,1.)
    d['sleeve_actual']={}
    with pytest.raises(ValueError,match='valuation'): known_background([],{},f,d,1.)


def test_verified_action_mark_precedes_stale_suspended_row_quote():
    f=dict(names=['market_beta_60d'],index={'a':0},raw=np.array([[.5]]))
    d=dict(signal_date=date(2024,1,2),trade_date=date(2024,1,3),
           actual={'a':100},sleeve_actual={},known_marks={'a':8.})
    rows={'a':SimpleNamespace(decision_quote=10.)}
    h,beta,_=known_background(['a'],rows,f,d,200.)
    np.testing.assert_allclose(h,[.8]); assert beta==.4
