"""Date-equal PairLogit vs top/profit-weighted PairLogit, same domain/X/trees.

Initially fit only2020 and2025 cuts. Additional four research cuts are allowed
only under the preregistered promotion screen; no post2025 label is fitted.
"""
import argparse,json,multiprocessing,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd,yaml,joblib
from catboost import CatBoostRanker,Pool
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from quant_research.model_audit_v76 import training_rows
from quant_research.ranking_loss_v98 import build_pairs,audit_pairs
from quant_research.local_cache_v82 import local_copy
from build_factors_v82 import save

B=ROOT/'data/processed/a_share_ranking_loss_v98';D=ROOT/'data/processed/a_share_conditional_domain_v91'
P=ROOT/'data/processed/a_share_research_v81';F=ROOT/'data/processed/a_share_research_v82';S=ROOT/'data/processed/a_share_final_evaluation_v88';C={}


def one(t):
    label,year,method=t['label'],t['cut'],t['method'];cut=f'{year}-01-01';folder=B/f'fits/{label}__{year}__{method}';folder.mkdir(parents=True,exist_ok=True)
    require(not (folder/'receipt.json').exists(),'No silent ranking refits')
    ix=training_rows(C['dates'],C['known'],C[label][:,0],'2010-01-01',cut);ix=ix[C['domain'][ix]]
    require(len(ix)>100000 and C['known'][ix].max()<np.datetime64(cut),'Ranking training maturity violation')
    dates=C['dates'][ix];target=np.asarray(C[label][ix,0],float);tic=time.monotonic()
    pairs,weights,groups,summary=build_pairs(dates,target,method=method,max_pairs=1000,seed=42)
    certificate=audit_pairs(dates,target,pairs,weights,method=method,max_pairs=1000)
    np.save(folder/'training_indices.npy',ix);np.save(folder/'pairs.npy',pairs);np.save(folder/'pair_weights.npy',weights);summary.to_parquet(folder/'pair_dates.parquet',index=False)
    params=json.loads((B/'plan.json').read_text())['parameters'];model=CatBoostRanker(**params)
    pool=Pool(np.asarray(C['x'][ix],np.float32),label=target,group_id=groups,pairs=pairs,pairs_weight=weights,thread_count=4)
    model.fit(pool);joblib.dump(model,folder/'model.joblib')
    first=0 if year==2025 else int(np.searchsorted(C['dates'],np.datetime64(cut)));x=C['future'] if year==2025 else C['x'][first:]
    pred=np.empty(len(x),dtype='float32')
    for j in range(0,len(x),100000):pred[j:j+100000]=model.predict(x[j:j+100000],thread_count=4)
    require(np.isfinite(pred).all(),'Invalid ranker forecast');np.save(folder/'prediction.npy',pred)
    sample=ix[::max(1,len(ix)//1000)];np.savez(folder/'training_smoke.npz',indices=sample,predictions=model.predict(C['x'][sample],thread_count=4))
    r=dict(task=t,train_rows=len(ix),first=first,last=len(x) if year==2025 else len(C['dates']),
        last_known=str(C['known'][ix].max()),last_signal=str(C['dates'][ix].max()),post2025_labels_used=False,
        input_factors=279,x='rank',target='within-date ordered five-day returns',parameters=params,effective_parameters=model.get_all_params(),
        pair_certificate=certificate,loss='PairLogit',pair_weighting=method,same_pairs_across_weighting_variants=True,
        plan_sha256=sha256(B/'plan.json'),source_sha256=sha256(__file__),helper_sha256=sha256(ROOT/'src/quant_research/ranking_loss_v98.py'),
        seconds=time.monotonic()-tic,files={p.name:sha256(p) for p in folder.iterdir() if p.name!='receipt.json'})
    freeze_plan(folder/'receipt.json',r);print('RANKER FIT',label,year,method,len(ix),certificate['pairs'],r['seconds'],flush=True);return r


def main(confirm=False,workers=8):
    B.mkdir(parents=True,exist_ok=True)
    params=yaml.safe_load((ROOT/'config/final_evaluation_v88.yaml').read_text())['model_parameters'];params=dict(params,loss_function='PairLogit')
    files=[Path(__file__),ROOT/'src/quant_research/ranking_loss_v98.py',P/'inputs/keys.parquet',P/'inputs/close5d.npy',P/'inputs/open5d.npy',
        F/'inputs/rank.npy',S/'inputs/rank.npy',D/'research_domain.npy',D/'development_domain.npy',ROOT/'config/development_v89.yaml']
    freeze_plan(B/'plan.json',dict(inputs={str(p.relative_to(ROOT)):sha256(p) for p in files},parameters=params,
        initial_tasks=[dict(label=l,cut=y,method=m) for l in ['close5d','open5d'] for y in [2020,2025] for m in ['uniform','top_profit']],
        confirmation_cuts=[2021,2022,2023,2024],no_early_stopping=True,post2025_labels_fit=False,
        groups='Signal date;1000 unique within-date winner/loser pairs, date-specific seed42; each active date total pair weight1000. No object weights (ignored by PairLogit).',
        profit_weight='clip(y_win-y_lose,1e-4,.2)*(1+4*I(training winner return percentile>.9)); normalize within each date.',
        fixed_input='Same279 whole-market RankX, same native-liquid/defensive600 training domain as conditional RMSE.',
        execution_policies=['mixed200','pure_model600'],both_labels_required=True,
        confirmation_gate='Both2025-development labels improve>=.02 Sharpe vs frozen control with gross>=90%,CAGR>0,DD<=20%;2020 continuous research both labels positive and mean gross>=90%. Then fit four additional cuts only for qualified loss variants.',
        independent_validation=False,observed_development=True,all_trials_retained=True,
        api_sources=['https://catboost.ai/docs/en/concepts/loss-functions-ranking','https://catboost.ai/docs/en/concepts/python-reference_pool']))
    if confirm:
        qualified=json.loads((B/'screen_decision.json').read_text())['qualified_methods'];require(qualified,'No qualifying ranking method')
        tasks=[dict(label=l,cut=y,method=m) for l in ['close5d','open5d'] for y in [2021,2022,2023,2024] for m in qualified]
    else:tasks=json.loads((B/'plan.json').read_text())['initial_tasks']
    keys=pd.read_parquet(P/'inputs/keys.parquet');C.update(dates=keys.trade_date.to_numpy('datetime64[ns]'),known=keys.known5.to_numpy('datetime64[ns]'),
        domain=np.load(D/'research_domain.npy',mmap_mode='r'),x=np.load(local_copy(F/'inputs/rank.npy',sha256(F/'inputs/rank.npy')),mmap_mode='r'),
        future=np.load(S/'inputs/rank.npy',mmap_mode='r'))
    for label in ['close5d','open5d']:C[label]=np.load(P/f'inputs/{label}.npy',mmap_mode='r')
    rows=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        for f in as_completed([pool.submit(one,t) for t in tasks]):
            rows.append(f.result());save(B/('confirmation_fit_progress.json' if confirm else 'initial_fit_progress.json'),dict(completed=len(rows),planned=len(tasks)))
    save(B/('confirmation_fit_acceptance.json' if confirm else 'initial_fit_acceptance.json'),dict(status='PASS',models=rows,post2025_label_fit=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--confirm',action='store_true');p.add_argument('--workers',type=int,default=8);a=p.parse_args();main(a.confirm,a.workers)
