"""Independent stock-ID/date/rank checks for the currently selected signal.

Only research-period X and frozen predictions are used. No portfolio returns,
execution, new model fitting or future label values enter the score comparison.
"""
import gc,json,os
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256

BASE=ROOT/'data/processed/a_share_model_integrity_v76'
P=ROOT/'data/processed/a_share_end_to_end_v60'


def main():
    require(not (BASE/'delivery_release.json').exists(),'Signal audit is sealed')
    from audit_training_v76 import context,save
    c=context();key=pd.read_parquet(P/'inputs/keys.parquet',columns=['security_id','trade_date'])
    plan=dict(source_sha256=sha256(__file__),training_input_manifest_sha256=sha256(P/'inputs/manifest.json'),
        audited_sources={name:sha256(ROOT/name) for name in ['scripts/strategy_signals_v62.py','scripts/strategy_signals_v63.py']},
        signal='defensive_lowbeta',labels=['close5d','open5d'],cutoffs=list(range(2020,2025)),scope='Score mapping only; no outcome or return evaluation')
    if (BASE/'signal_plan.json').exists():require(json.loads((BASE/'signal_plan.json').read_text())==plan,'Signal review protocol changed')
    else:save(BASE/'signal_plan.json',plan)
    os.environ['PAIRED_RESEARCH_CONFIG']='config/end_to_end_v60.yaml'
    import research_end_to_end_v51 as fit
    import replay_end_to_end_v51 as replay
    import strategy_signals_v63 as signals
    fit.CTX.update(keys=key,names=c['names'],x=c['x'],dates=c['dates'],known=c['known'],slices=[slice(a,b) for a,b in zip(c['starts'],c['stops'])])
    replay.CTX['slices']={pd.Timestamp(c['dates'][a]).date():slice(a,b) for a,b in zip(c['starts'],c['stops'])}
    names=c['names'];qi=[names.index(n) for n in ['earnings_yield_ttm','book_to_price_mrq','sales_yield_ttm','roe_proxy','net_cashflow_to_earnings_proxy']]
    vi=[names.index(n) for n in ['volatility_60d','downside_volatility_60d','market_residual_vol_60d']];bi=names.index('market_beta_60d');rows=days=0;maxerror=0.;references={}
    for label in ['close5d','open5d']:
        for year in range(2020,2025):
            cut=f'{year}-01-01';vectors=[];firsts=[]
            for model in ['rf','extratrees']:
                folder=P/'fits'/f'{label}__{model}__rank_median__2010-01-01_{cut}_2025-01-01__core'
                receipt=json.loads((folder/'receipt.json').read_text());vectors.append(np.load(folder/'prediction.npy',mmap_mode='r'));firsts.append(receipt['first'])
                references[str((folder/'receipt.json').relative_to(ROOT))]=sha256(folder/'receipt.json')
            actual=signals.predictions_for(dict(label=label,cut=cut,signal='defensive_lowbeta'))
            expected_days={day for day in replay.CTX['slices'] if day>=pd.Timestamp(cut).date()}
            require(set(actual)==expected_days,'Signal date coverage mismatch')
            for day,values in actual.items():
                sl=replay.CTX['slices'][day];n=sl.stop-sl.start;ids=key.security_id.iloc[sl].to_numpy();r=c['x']['rank'][sl].astype(float)
                ranks=[2*(pd.Series(v[sl.start-first:sl.stop-first]).rank(method='average').to_numpy()-1)/max(1,n-1)-1 for v,first in zip(vectors,firsts)]
                expected=.20*np.mean(ranks,axis=0)+.25*r[:,qi].mean(axis=1)-.25*r[:,vi].mean(axis=1)-.30*r[:,bi]
                order=np.lexsort((ids,-expected));gotids=[v[0] for v in values];got=np.array([v[1] for v in values])
                require(np.array_equal(ids[order],gotids),'Stock-ID/score rank mapping mismatch')
                require(np.allclose(expected[order],got,rtol=1e-12,atol=1e-13),'Score formula mismatch')
                maxerror=max(maxerror,float(np.max(np.abs(expected[order]-got))));rows+=n;days+=1
            print('Score mapping PASS',label,year,len(actual),flush=True);del actual;gc.collect()
    save(BASE/'signal_acceptance.json',dict(status='PASS',fold_label_pairs=10,day_comparisons=int(days),row_comparisons=int(rows),max_absolute_error=maxerror,
        date_identity_verified=True,no_future_y_in_score=True,source_sha256=sha256(__file__),references=references,new_fits=0,new_backtests=0,new_holdout_evaluations=0))


if __name__=='__main__':main()
