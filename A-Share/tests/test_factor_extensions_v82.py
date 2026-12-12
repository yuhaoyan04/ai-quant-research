import numpy as np
import pandas as pd
from quant_research.factor_extensions_v82 import calculate

def test_prefix_anchor_invariance_and_window_reference():
    rng=np.random.default_rng(45);c=10*np.exp(np.cumsum(rng.normal(0,.02,400)))
    o=c*np.exp(rng.normal(0,.01,400));h=np.maximum(o,c)*1.02;l=np.minimum(o,c)*.98
    f=pd.DataFrame(dict(close=c,open=o,high=h,low=l,amount=rng.uniform(1e6,1e8,400),qfq_log_scale=np.zeros(400)))
    x=calculate(f)
    np.testing.assert_allclose(x,calculate(f,reference=True),rtol=1e-6,atol=1e-8,equal_nan=True)
    np.testing.assert_allclose(calculate(f.iloc[:230]),x.iloc[:230],rtol=1e-8,atol=1e-10,equal_nan=True)
    f["qfq_log_scale"]+=7
    np.testing.assert_allclose(calculate(f),x,rtol=1e-8,atol=1e-10,equal_nan=True)
    assert not np.isinf(x.to_numpy()).any()

def test_ties_and_no_trade_direction_do_not_invent_flow():
    f=pd.DataFrame(dict(close=np.ones(150)*10,open=np.ones(150)*10,high=np.ones(150)*10,low=np.ones(150)*10,
                        amount=np.ones(150)*100,qfq_log_scale=np.zeros(150)))
    x=calculate(f)
    assert x.ts_price_percentile_20d.iloc[-1]==.5
    assert x.high_recency_20d.iloc[-1]==1
    assert np.isnan(x.liquidity_conditional_return_20d.iloc[-1])
