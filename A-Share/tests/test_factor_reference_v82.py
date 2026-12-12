import numpy as np,pandas as pd
from quant_research.factor_reference_v82 import point

def test_scalar_reference_independent_regression_and_monotone_price_boundaries():
    n=160;gap=.01*np.sin(np.arange(n));inside=.2*gap+.001
    c=np.empty(n);o=np.empty(n);previous=10.
    for i in range(n):o[i]=previous*np.exp(gap[i]);c[i]=o[i]*np.exp(inside[i]);previous=c[i]
    frame=pd.DataFrame(dict(close=c,open=o,high=np.maximum(o,c)*1.01,low=np.minimum(o,c)*.99,amount=np.arange(n)+100,qfq_log_scale=np.zeros(n)))
    result=point(frame,n-1)
    for window in [20,60,120]:np.testing.assert_allclose(result[f"gap_intraday_regression_beta_{window}d"],.2,atol=1e-12)
    frame[["close","open","high","low"]]=np.exp(np.arange(n)[:,None]*.01)*np.ones((n,4))
    result=point(frame,n-1)
    assert result["ts_price_percentile_120d"]==1 and result["high_recency_120d"]==1
    assert result["low_recency_120d"]==0
    assert abs(result["trend_endpoint_residual_120d"])<1e-12

def test_flat_windows_leave_undefined_factors_missing():
    f=pd.DataFrame(dict(close=np.ones(150)*10,open=np.ones(150)*10,high=np.ones(150)*10,low=np.ones(150)*10,amount=np.ones(150)*100,qfq_log_scale=np.zeros(150)))
    r=point(f,149)
    assert r["ts_price_percentile_20d"]==.5 and r["high_recency_20d"]==1
    assert np.isnan(r["gap_intraday_regression_beta_20d"]) and np.isnan(r["liquidity_conditional_return_20d"])
    assert np.isnan(r["trend_endpoint_residual_20d"])
