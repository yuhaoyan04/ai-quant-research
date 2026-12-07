"""Use accepted maturity-purged forecasts; no fitting and no outcome access."""
import json
import numpy as np
from quant_research.long_signal_ablation import mix_signal,symmetric_rank
from research_end_to_end_v51 import context,P,task_id
from replay_end_to_end_v51 import CTX
from strategy_signals_v63 import predictions_for as original_predictions,features

SIGNAL_DIAGNOSTICS=[]
MODELS={'forest':['rf','extratrees'],'rf':['rf'],'extratrees':['extratrees'],
        'xgb':['xgb'],'diverse':['rf','extratrees','xgb','catboost','ridge']}


def predictions_for(spec):
    if spec['variant']=='control': return original_predictions(spec)
    c=context();models=MODELS[spec['model_source']];vectors={};metadata={}
    for name in models:
        fid=task_id((spec['label'],name,'rank','median','2010-01-01',spec['cut'],'2025-01-01','core'))
        folder=P/'fits'/fid
        receipt=json.loads((folder/'receipt.json').read_text())
        assert receipt['task'][0]==spec['label'] and receipt['task'][5]==spec['cut']
        vectors[name]=np.load(folder/'prediction.npy',mmap_mode='r');metadata[name]=receipt
    out={}
    for day,s in CTX['slices'].items():
        if str(day)<spec['cut'] or day.year>=2025: continue
        ranks=[]
        for name in models:
            first,last=metadata[name]['first'],metadata[name]['last']
            assert first<=s.start and s.stop<=last
            ranks.append(symmetric_rank(vectors[name][s.start-first:s.stop-first]))
        f=features(day);col=lambda n:f['rank'][:,f['names'].index(n)]
        quality=np.mean([col(n) for n in ('earnings_yield_ttm','book_to_price_mrq','sales_yield_ttm','roe_proxy','net_cashflow_to_earnings_proxy')],axis=0)
        risk=np.mean([col(n) for n in ('volatility_60d','downside_volatility_60d','market_residual_vol_60d')],axis=0)
        beta=col('market_beta_60d')
        score=mix_signal(ranks,quality,risk,beta,model_share=spec['model_share'],
                         disagreement_penalty=spec['disagreement_penalty'])
        names=c['keys'].security_id.iloc[s].to_numpy()
        order=np.lexsort((names,-score));out[day]=list(zip(names[order],score[order]))
        def corr(a,b):
            a,b=np.asarray(a),np.asarray(b)
            return float(np.corrcoef(a,b)[0,1]) if a.std() and b.std() else 0.
        r=symmetric_rank(score)
        SIGNAL_DIAGNOSTICS.append(dict(signal_date=day,stocks=len(names),model_share=spec['model_share'],
            model_score_rank_corr=corr(r,symmetric_rank(np.mean(ranks,axis=0))),
            quality_rank_corr=corr(r,quality),volatility_rank_corr=corr(r,risk),beta_rank_corr=corr(r,beta),
            mean_model_disagreement=float(abs(ranks[0]-ranks[1]).mean()) if len(ranks)==2 else 0.))
    return out
