"""Paired 61/53-column forest forecasts and optional explicit quality prior."""
import json
import numpy as np
from quant_research.ingest import ROOT
from quant_research.long_signal_ablation import symmetric_rank,signal_specs,signal_gate
from research_end_to_end_v51 import context,P,task_id
from replay_end_to_end_v51 import CTX
from strategy_signals_v63 import predictions_for as original_predictions,features

SIGNAL_DIAGNOSTICS=[]
FIT_BASE=ROOT/'data/processed/a_share_finance_dependence_v71'


def finance_specs(cfg):
    specs=signal_specs(cfg)
    for spec in specs: spec['id']=spec['id'].replace('signal70__','finance71__')
    return specs


def finance_gate(frame,cfg,original):
    compatible=frame.copy()
    compatible['id']=compatible.id.str.replace('finance71__','signal70__',regex=False)
    return signal_gate(compatible,cfg,original)


def predictions_for(spec):
    if spec['variant']=='control': return original_predictions(spec)
    c=context();models=['rf','extratrees'];vectors={};metadata={}
    for name in models:
        if spec['input_pool']=='price':
            folder=FIT_BASE/'fits'/f"{spec['label']}__{name}__{spec['cut']}"
            receipt=json.loads((folder/'receipt.json').read_text())
            assert receipt['task']==[spec['label'],name,spec['cut']] and len(receipt['columns'])==53
        else:
            folder=P/'fits'/task_id((spec['label'],name,'rank','median','2010-01-01',spec['cut'],'2025-01-01','core'))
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
        beta=col('market_beta_60d');model=np.mean(ranks,axis=0)
        # Keep every surviving coefficient fixed when the explicit prior is off.
        score=.2*model+(.25 if spec['use_quality'] else 0.)*quality-.25*risk-.30*beta
        names=c['keys'].security_id.iloc[s].to_numpy();order=np.lexsort((names,-score))
        out[day]=list(zip(names[order],score[order]))
        SIGNAL_DIAGNOSTICS.append(dict(signal_date=day,stocks=len(names),input_columns=53 if spec['input_pool']=='price' else 61,
            quality_prior_weight=.25 if spec['use_quality'] else 0.,score_std=float(score.std())))
    return out
