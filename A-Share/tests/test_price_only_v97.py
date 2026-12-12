import numpy as np
from replay_price_only_v97 import price_score


def test_price_only_signal_does_not_depend_on_financial_values_or_models():
    names=['volatility_60d','downside_volatility_60d','market_residual_vol_60d','market_beta_60d','roe_proxy','earnings_yield_ttm']
    x=np.random.default_rng(12).uniform(-1,1,(50,len(names)));a=price_score(x,names)
    x[:,4:]=np.nan;b=price_score(x,names,model=np.full(50,np.inf),model_weight=0)
    np.testing.assert_array_equal(a,b)
    # The live rule interface can omit financial columns entirely.
    np.testing.assert_array_equal(a,price_score(x[:,:4],names[:4]))
