"""Fold-safe blends of Data60 forecasts; X-only post-processing per signal day."""
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from research_end_to_end_v51 import context,P,task_id
from replay_end_to_end_v51 import CTX
from quant_research.cost_aware_weights import proximal_weights
from replay_end_to_end_v51 import weights_for


def ranks(a):
    return 2*(rankdata(a)-1)/max(1,len(a)-1)-1


def predictions_for(spec):
    c=context();label=spec['label'];cut=spec['cut'];name=spec['signal']
    models={'et':['extratrees'],'rf':['rf'],'xgb':['xgb'],'forest_rank':['rf','extratrees'],
        'trees_rank':['rf','extratrees','xgb','catboost'],
        'all_rank':['rf','extratrees','xgb','catboost','ridge'],
        'trees_z':['rf','extratrees','xgb','catboost'],
        'trees_neutral':['rf','extratrees','xgb','catboost'],
        'trees_lowrisk':['rf','extratrees','xgb','catboost'],'defensive':['rf','extratrees']}[name]
    vectors={};meta={}
    for m in models:
        fid=task_id((label,m,'rank','median','2010-01-01',cut,'2025-01-01','core'))
        folder=P/'fits'/fid;meta[m]=json.loads((folder/'receipt.json').read_text())
        assert meta[m]['task'][5]==cut and meta[m]['task'][0]==label
        vectors[m]=np.load(folder/'prediction.npy',mmap_mode='r')
    if name=='defensive':
        weights=pd.read_csv(P/'fits'/task_id((label,'rank_equal_direction','rank','median','2010-01-01',cut,'2025-01-01','core'))/'factor_weights.csv')
        signs=dict(zip(weights.factor,np.sign(weights.train_ic)))
        quality=['earnings_yield_ttm','book_to_price_mrq','sales_yield_ttm','roe_proxy','net_cashflow_to_earnings_proxy']
    out={}
    for day,s in CTX['slices'].items():
        if day<pd.Timestamp(cut).date() or day.year>=2025:continue
        values=[]
        for m in models:
            first,last=meta[m]['first'],meta[m]['last']
            assert first<=s.start and s.stop<=last
            a=np.asarray(vectors[m][s.start-first:s.stop-first],float)
            if len(models)==1:values.append(a)
            elif name=='trees_z':
                sd=a.std();values.append(np.clip((a-a.mean())/sd,-3,3) if sd else np.zeros(len(a)))
            else:values.append(ranks(a))
        score=np.mean(values,axis=0)
        if name in {'trees_neutral','trees_lowrisk','defensive'}:
            x=np.asarray(c['x']['rank'][s],float)
            col=lambda n:x[:,c['names'].index(n)]
            if name=='trees_neutral':
                a=np.column_stack([np.ones(len(score)),*[col(n) for n in ('log_float_mcap','market_beta_60d','amount_mean_20d')]])
                score=score-a@np.linalg.lstsq(a,score,rcond=None)[0]
            else:
                risk=np.mean([col(n) for n in ('volatility_60d','downside_volatility_60d','market_residual_vol_60d')],axis=0)
                if name=='trees_lowrisk':score=score-.35*risk
                else:
                    q=np.mean([signs[n]*col(n) for n in quality],axis=0)
                    score=.4*score+.25*q-.25*risk-.10*col('market_beta_60d')
        assert np.isfinite(score).all()
        names=c['keys'].security_id.iloc[s].to_numpy();order=np.lexsort((names,-score))
        out[day]=list(zip(names[order],score[order]))
    return out


def portfolio_weights(selected,scores,rows,kind,direction,old_target,budget):
    if kind!='proximal':return weights_for(selected,scores,rows,kind,direction)
    if not selected:return np.array([])
    s=[direction*scores[k] for k in selected]
    sigma=[max(.005,float(rows[k].sigma)) for k in selected]
    previous=[max(0,direction*old_target.get(k,0))*rows[k].decision_quote/max(budget,1) for k in selected]
    return proximal_weights(s,sigma,previous)
