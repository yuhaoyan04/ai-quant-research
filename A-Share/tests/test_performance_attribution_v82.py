import numpy as np
import pandas as pd
import pytest
from quant_research.performance_attribution_v82 import align_total_return,hac_regression

def test_holiday_index_change_is_preserved_between_real_trading_closes():
    dates=pd.to_datetime(["2018-06-15","2018-06-18","2018-06-19"])
    levels=pd.Series([100.,101.,95.],index=dates)
    aligned=align_total_return(levels,dates[[0,2]],start="2018-06-19",end_exclusive="2018-06-20")
    assert aligned.total_return.iloc[0]==pytest.approx(-.05)
    with pytest.raises(ValueError,match="missing an actual trading close"):
        align_total_return(levels.iloc[:2],dates[[0,2]],start="2018-06-19",end_exclusive="2018-06-20")

def test_hac_matches_independent_dense_bartlett_covariance():
    rng=np.random.default_rng(31);z=rng.normal(size=(80,2));y=.001+z@np.array([.6,-.2])+rng.normal(size=80)*.05
    r=hac_regression(y,z,lags=7);x=np.column_stack([np.ones(80),z])
    b=np.linalg.lstsq(x,y,rcond=1e-12)[0];e=y-x@b
    distance=abs(np.arange(80)[:,None]-np.arange(80)[None,:])
    kernel=np.maximum(1-distance/8,0);omega=kernel*e[:,None]*e[None,:]
    inv=np.linalg.inv(x.T@x);expected=inv@x.T@omega@x@inv*80/77
    np.testing.assert_allclose(r["covariance"],expected,atol=1e-14)
    assert r["alpha_daily"]==pytest.approx(b[0])

def test_attribution_refuses_missing_returns_and_collinearity():
    with pytest.raises(ValueError):hac_regression(np.ones(50),np.ones(50))
    with pytest.raises(ValueError):hac_regression(np.r_[np.nan,np.ones(49)],np.arange(50))
