import numpy as np,pandas as pd
from quant_research.data_audit_v75 import imputed_transforms,target_transforms,calendar_return


def test_fill_preserves_inf_and_uses_finite_median_or_zero():
    x=np.array([[np.nan,np.inf,np.nan],[1,2,np.nan],[3,-np.inf,np.nan]])
    filled,rank,z,stats=imputed_transforms(x)
    np.testing.assert_array_equal(filled[:,0],[2,1,3]);np.testing.assert_array_equal(filled[:,2],0)
    assert np.isposinf(filled[0,1]) and np.isneginf(filled[2,1])
    assert rank[0,1]==1 and rank[2,1]==-1 and np.isfinite(z).all()
    assert stats['zero_fallback_cells']==3


def test_targets_do_not_fill_missing_or_infinite_returns():
    y=target_transforms([.1,np.nan,.3,np.inf])
    assert np.isnan(y[[1,3]]).all();np.testing.assert_allclose(y[[0,2],1],[-.1,.1])


def test_calendar_label_cannot_skip_a_missing_security_day_or_wrap_security():
    keys=np.array([0,1,2,4,5,6,7,8,9]);price=np.arange(1,10,dtype=float)
    q=np.array([0,1,2,9]);sessions=np.array([0,1,2,9]);segments=np.ones(len(keys));observed=np.ones(len(keys),bool)
    y=calendar_return(keys,q,sessions,10,1,price,segments,observed,np.ones(4,bool))
    assert y[0]==price[2]/price[1]-1
    assert np.isnan(y[1]) and np.isnan(y[2]) and np.isnan(y[3])


def test_segment_break_blocks_label_even_when_both_prices_exist():
    keys=np.arange(10);p=np.arange(1,11,dtype=float);seg=np.r_[np.zeros(2),np.ones(8)]
    y=calendar_return(keys,np.array([0]),np.array([0]),10,1,p,seg,np.ones(10,bool),np.array([True]))
    assert np.isnan(y[0])
