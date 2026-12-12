"""Future days and model predictions cannot select the historical training pool."""
import numpy as np,pandas as pd
from train_conditional_domain_v91 import domain
from prepare_development_v89 import QUALITY,RISK


def test_domain_is_date_local_stable_and_respects_native_eligibility():
    names=QUALITY+RISK+['market_beta_60d'];n=800
    keys=pd.DataFrame(dict(security_id=[f's{x:04}' for x in range(n)]*2,
        trade_date=pd.to_datetime(['2020-01-02']*n+['2020-01-03']*n)))
    rank=np.zeros((2*n,len(names)));eligible=np.ones(2*n,bool);eligible[:10]=False
    a,counts=domain(rank,names,keys,eligible)
    assert a[:10].sum()==0 and a[:n].sum()==600 and a[n:].sum()==600
    # Exact ties use stable security IDs, not the order of future observations.
    assert np.flatnonzero(a[:n]).tolist()==list(range(10,610))
    rank[n:]=np.random.default_rng(8).normal(size=(n,len(names)));eligible[n:]=False
    b,_=domain(rank,names,keys,eligible)
    np.testing.assert_array_equal(a[:n],b[:n]);assert not b[n:].any()


def test_small_known_pool_does_not_fill_with_ineligible_names():
    names=QUALITY+RISK+['market_beta_60d'];keys=pd.DataFrame(dict(security_id=['a','b','c'],trade_date=pd.to_datetime(['2020-01-02']*3)))
    selected,_=domain(np.zeros((3,len(names))),names,keys,np.array([True,False,True]))
    np.testing.assert_array_equal(selected,[True,False,True])
