"""Change the long leg only; the forest short signal and loan limits stay fixed."""
import numpy as np
from strategy_signals_v63 import features,portfolio_weights as original_weights


def long_ranking(ranked,values,rows,signal,spec):
    if spec['long_signal']=='forest_rank':return ranked,values
    assert spec['long_signal']=='defensive_lowbeta'
    f=features(signal)
    def col(name):return f['rank'][:,f['names'].index(name)]
    quality=np.mean([col(n) for n in ('earnings_yield_ttm','book_to_price_mrq','sales_yield_ttm','roe_proxy','net_cashflow_to_earnings_proxy')],axis=0)
    risk=np.mean([col(n) for n in ('volatility_60d','downside_volatility_60d','market_residual_vol_60d')],axis=0)
    beta=col('market_beta_60d')
    score={s:.2*values[s]+.25*quality[f['index'][s]]-.25*risk[f['index'][s]]-.30*beta[f['index'][s]] for s in ranked}
    assert np.isfinite(list(score.values())).all()
    return sorted(ranked,key=lambda s:(-score[s],s)),score


def portfolio_weights(selected,scores,rows,kind,direction,old_target,budget):
    if kind=='hybrid_minvar':kind='minvar_turnover' if direction>0 else 'proximal'
    return original_weights(selected,scores,rows,kind,direction,old_target,budget)
