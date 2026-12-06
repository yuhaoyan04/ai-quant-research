"""Positive economic priors and fully invested market-risk constrained weights."""
import numpy as np
import pandas as pd
from research_end_to_end_v51 import context
from replay_end_to_end_v51 import CTX
from strategy_signals_v62 import predictions_for as previous_predictions,portfolio_weights as previous_weights
from quant_research.convex_risk_weights import risk_weights
from quant_research.ingest import ROOT

EXTRA={'defensive_prior','defensive_lowvol','defensive_lowbeta','quality_lowrisk'}
DIAGNOSTICS=[]
DAY_CACHE={};MARKET_SIGMA=None


def features(day):
    if DAY_CACHE.get('day')!=day:
        c=context();s=CTX['slices'][day]
        DAY_CACHE.clear();DAY_CACHE.update(day=day,names=c['names'],raw=np.asarray(c['x']['raw'][s],float),
            rank=np.asarray(c['x']['rank'][s],float),index={k:i for i,k in enumerate(c['keys'].security_id.iloc[s])})
    return DAY_CACHE


def predictions_for(spec):
    if spec['signal'] not in EXTRA:return previous_predictions(spec)
    parent=previous_predictions(dict(spec,signal='forest_rank'))
    out={}
    for day,ranked in parent.items():
        f=features(day);names=list(f['index']);score=dict(ranked)
        col=lambda n:f['rank'][:,f['names'].index(n)]
        q=np.mean([col(n) for n in ('earnings_yield_ttm','book_to_price_mrq','sales_yield_ttm','roe_proxy','net_cashflow_to_earnings_proxy')],axis=0)
        risk=np.mean([col(n) for n in ('volatility_60d','downside_volatility_60d','market_residual_vol_60d')],axis=0)
        beta=col('market_beta_60d');model=np.array([score[s] for s in names])
        name=spec['signal']
        if name=='defensive_prior':v=.4*model+.25*q-.25*risk-.10*beta
        elif name=='defensive_lowvol':v=.2*model+.25*q-.45*risk-.10*beta
        elif name=='defensive_lowbeta':v=.2*model+.25*q-.25*risk-.30*beta
        else:v=.50*q-.35*risk-.15*beta
        assert np.isfinite(v).all()
        order=np.lexsort((names,-v));out[day]=[(names[i],float(v[i])) for i in order]
    return out


def market_sigma(day):
    global MARKET_SIGMA
    if MARKET_SIGMA is None:
        f=pd.read_parquet(ROOT/'data/a_share_full/benchmark_indices.parquet',columns=['trade_date','close','pre_close'],
            filters=[('instrument_id','=','sh.000300'),('trade_date','>=','2019-01-01'),('trade_date','<','2025-01-01')]).sort_values('trade_date')
        vol=(pd.to_numeric(f.close)/pd.to_numeric(f.pre_close)-1).rolling(60,min_periods=60).std()
        MARKET_SIGMA={pd.Timestamp(d).date():float(s) for d,s in zip(f.trade_date,vol) if np.isfinite(s)}
    if day not in MARKET_SIGMA:raise ValueError('Risk estimate requires sixty prior known index returns')
    return MARKET_SIGMA[day]


def portfolio_weights(selected,scores,rows,kind,direction,old_target,budget):
    if kind!='minvar_turnover':return previous_weights(selected,scores,rows,kind,direction,old_target,budget)
    if not selected:return np.array([])
    if direction!=1:raise ValueError('This QP is a fully invested LONG experiment, not an independent-leg neutral optimizer')
    execution=rows[selected[0]].trade_date;signal=CTX['previous'][execution]
    assert signal<execution
    f=features(signal);ix=[f['index'][s] for s in selected]
    beta=f['raw'][ix,f['names'].index('market_beta_60d')]
    residual=f['raw'][ix,f['names'].index('market_residual_vol_60d')]
    prior=[max(0,old_target.get(s,0))*rows[s].decision_quote/max(1,budget) for s in selected]
    w,info=risk_weights([scores[s] for s in selected],beta,residual,market_sigma(signal),prior)
    DIAGNOSTICS.append(dict(execution_date=execution,feature_date=signal,**info))
    return w
