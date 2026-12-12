"""Paired domain/ranking/training/covariance contrasts with unchanged execution."""
import argparse,json,multiprocessing,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from quant_research.strategy_iteration_v83 import symmetric
from quant_research.portfolio_solver_v91 import solve
from prepare_development_v89 import design
from build_factors_v82 import save
import run_development_v89 as logic
import bind_development_v90 as binding

B=ROOT/'data/processed/a_share_conditional_domain_v91';P=ROOT/'data/processed/a_share_research_v81'
F=ROOT/'data/processed/a_share_research_v82';S=ROOT/'data/processed/a_share_final_evaluation_v88';A=ROOT/'data/processed/a_share_development_v89'
STAGE=None;KEYS=None;DOMAIN=None;FORECAST={};MODE=None


def variants():
    return [dict(name='control',pool=False,retrain=False,local_rank=False,model_weight=.2,cov='diagonal'),
        dict(name='pool_reference_global_rank',pool=True,retrain=False,local_rank=False,model_weight=.2,cov='diagonal'),
        dict(name='pool_reference_local_rank',pool=True,retrain=False,local_rank=True,model_weight=.2,cov='diagonal'),
        dict(name='pool_prior_only',pool=True,retrain=False,local_rank=True,model_weight=0.,cov='diagonal'),
        *[dict(name=f'pool_retrained_m{int(m*100)}_{c}',pool=True,retrain=True,local_rank=True,model_weight=m,cov=c)
          for m in [.1,.2] for c in ['diagonal','full']]]


def specs():
    templates=[s for s in json.loads((F/'physical_plan.json').read_text())['specs'] if s['variant82']=='full_catboost']
    templates += [dict(s,cut='2025-01-01',start='2025-01-01') for s in templates if s['cut']=='2024-01-01']
    return [dict(s,**v,id=f'domain91__{s["label"]}__{s["cut"][:4]}__{v["name"]}',alpha='old',account=False,cost='old_target',
        participation=.05,impact_coefficient=.5,opening_basis='official',execution_scenario='reference') for s in templates for v in variants()]


def register(mode):
    sources=[Path(__file__),ROOT/'scripts/train_conditional_domain_v91.py',ROOT/'scripts/run_development_v89.py',ROOT/'scripts/bind_development_v90.py',
        ROOT/'src/quant_research/portfolio_development_v89.py',ROOT/'src/quant_research/portfolio_development_v90.py',ROOT/'src/quant_research/portfolio_solver_v91.py',
        B/'plan.json',B/'preparation_acceptance.json',B/'fit_acceptance.json',B/'research_domain.npy',B/'development_domain.npy',
        A/'calendar_inputs/manifest.json',A/'calendar_inputs/closure_acceptance.json']
    for label in ['close5d','open5d']:
        for year in range(2020,2026):
            for folder in [B/f'fits/{label}__{year}',S/f'fits/{label}' if year==2025 else F/f'fits/{label}__{year}__full__catboost__rank__median__tree']:
                receipt=json.loads((folder/'receipt.json').read_text());known=receipt.get('last_known',receipt.get('last_label_known'))
                require(pd.Timestamp(known)<pd.Timestamp(f'{year}-01-01'),'Forecast maturity failure')
                for name in ['receipt.json','prediction.npy' if folder.is_relative_to(B) or year<2025 else 'model.joblib']:sources.append(folder/name)
            if year==2025:sources.append(S/f'predictions/{label}.npy')
    source={str(p.relative_to(ROOT)):sha256(p) for p in sources}
    matrix=specs();require(len(matrix)==96,'Expected eight policies x two labels x six cuts')
    freeze_plan(B/'execution_plan.json',dict(specs=matrix,files=source,
        selection='Pre2025 paired robustness gate: both label median Sharpe gain>=.02, >=4/5 wins each, median CAGR no worse, worst DD<=20%, mean gross>=90%. Development results reported separately.',
        fit_plan_count_estimate_corrected_by_exact_execution_matrix=True,actual_accounts=96,
        no_execution_relaxation=True,no_post2025_model_training=True,original_control_requires_exact_replay=True,
        observed_development=True,independent_validation=False))
    stage=B/('development' if mode=='development' else 'research');stage.mkdir(parents=True,exist_ok=True)
    jobs=[s for s in matrix if (s['cut'][:4]=='2025')==(mode=='development')]
    deps={str((P/f'inputs/{k}.npy').relative_to(ROOT)):sha256(P/f'inputs/{k}.npy') for k in ['raw','rank','z']}
    deps.update(source)
    freeze_plan(stage/'plan.json',dict(specs=jobs,implementation_and_forecast_files=deps,execution_plan_sha256=sha256(B/'execution_plan.json'),
        source_sha256=sha256(__file__),mode=mode,development_is_not_independent_test=True))
    return stage,jobs


def predictions(s):
    key=(s['label'],s['cut'],s['retrain'])
    if key not in FORECAST:
        year=int(s['cut'][:4])
        if s['retrain']:
            folder=B/f'fits/{s["label"]}__{year}';r=json.loads((folder/'receipt.json').read_text());v=np.load(folder/'prediction.npy',mmap_mode='r');first,last=r['first'],r['last']
        elif year==2025:v=np.load(S/f'predictions/{s["label"]}.npy',mmap_mode='r');first,last=0,len(v)
        else:
            folder=F/f'fits/{s["label"]}__{year}__full__catboost__rank__median__tree';r=json.loads((folder/'receipt.json').read_text());v=np.load(folder/'prediction.npy',mmap_mode='r');first,last=r['first'],r['last']
        FORECAST[key]=(v,first,last)
    v,first,last=FORECAST[key];out={}
    for day,sl in logic.physical.CTX['slices'].items():
        if str(day)<s['cut']:continue
        require(first<=sl.start<sl.stop<=last,'Prediction/key coverage differs')
        f=logic.risk.features(day);p=np.asarray(v[sl.start-first:sl.stop-first],float);x=design(p,f['rank'],f['names'])
        take=np.flatnonzero(DOMAIN[sl]) if s['pool'] else np.arange(len(p))
        if not len(take):continue
        model=symmetric(p[take]) if s['local_rank'] else x[take,0]
        score=s['model_weight']*model+.25*x[take,1]-.25*x[take,2]-.30*x[take,3]
        ids=KEYS.security_id.iloc[sl].to_numpy()[take];order=np.lexsort((ids,-score));out[day]=list(zip(ids[order],score[order]))
    return out


def weights(*args,**kwargs):
    spec=logic.SPEC
    if spec['cov']=='diagonal':logic.SPEC=dict(spec,name='control')
    try:return logic.weights(*args,**kwargs)
    finally:logic.SPEC=spec


def setup(mode,stage):
    global KEYS,DOMAIN
    if mode=='development':
        for name in ['calibration.json','returns.npy','return_index.json','market_returns.npy','preparation_acceptance.json']:
            if not (stage/name).exists():shutil.copyfile(A/name,stage/name)
            require(sha256(stage/name)==sha256(A/name),'Risk preparation differs')
        binding.B=stage;logic.binding=binding;logic.B=stage;logic.physical=binding.physical;logic.risk=binding.risk;binding.setup()
        KEYS=binding.C['keys'];ix=json.loads((A/'return_index.json').read_text());logic.RID={s:i for i,s in enumerate(ix['ids'])};logic.RDAY={s:i for i,s in enumerate(ix['dates'])}
        logic.RET=np.load(A/'returns.npy',mmap_mode='r');logic.MRET=np.load(A/'market_returns.npy',mmap_mode='r')
        raw=pd.read_parquet(S/'market.parquet',columns=['trade_date','security_id','close','qfq_status'],filters=[('clock','=','close')]);logic.RAW={(pd.Timestamp(r.trade_date).date(),r.security_id):(r.close,r.qfq_status) for r in raw.itertuples()}
    else:
        import research_nested_portfolios_v90 as nested
        nested.B=stage;nested.setup(json.loads((stage/'plan.json').read_text()))
        import research_end_to_end_v51 as research
        KEYS=research.context()['keys']
    DOMAIN=np.load(B/('development_domain.npy' if mode=='development' else 'research_domain.npy'),mmap_mode='r')
    require(len(DOMAIN)==len(KEYS),'Domain/key alignment differs')
    logic.solve=solve;logic.physical.predictions_for=predictions;logic.physical.portfolio_weights=weights


def one(s):
    logic.SPEC=s;logic.DIAGNOSTICS.clear();r=logic.physical.attempt(s)
    require(r['status']=='REPLAY_COMPLETE_PENDING_INDEPENDENT_AUDIT','Incomplete account retained '+str(r))
    folder=logic.physical.P/'accounts'/s['id'];receipt=json.loads((folder/'receipt.json').read_text())
    if 'portfolio_diagnostics.parquet' not in receipt['files']:
        require(logic.DIAGNOSTICS,'Missing optimizer provenance')
        pd.DataFrame(logic.DIAGNOSTICS).to_parquet(folder/'portfolio_diagnostics.parquet',index=False)
        receipt['files']['portfolio_diagnostics.parquet']=sha256(folder/'portfolio_diagnostics.parquet');save(folder/'receipt.json',receipt)
    if MODE=='development':
        a=logic.audit(s,folder);out=dict(a)
        # Preserve the same exposure/turnover definitions as the fixed release.
        n=pd.read_parquet(folder/'nav.parquet');out.update(mean_gross=float(n.gross_exposure.iloc[20:].mean()),annual_turnover=float(n.turnover.mean()*252))
    else:
        from audit_strategy_account_v63 import audit
        from stress_execution_v82 import audit_case
        audit(folder);a=audit_case(s,folder);out=dict(a['result'])
        if s['name']=='control':
            n=pd.read_parquet(folder/'nav.parquet');old=pd.read_parquet(F/f'physical/accounts/modular82__{s["label"]}__{s["cut"][:4]}__full_catboost/nav.parquet')
            cols=['nav','cash','return','fees','slippage','overnight_pnl','intraday_pnl','corporate_action_pnl']
            err=float(np.max(abs(n[cols].to_numpy()-old[cols].to_numpy())));require(err==0,'Historical control failed exact replay');out['shadow_max_error']=err
    diag=pd.read_parquet(folder/'portfolio_diagnostics.parquet');require((diag.feature_date<diag.execution_date).all() and diag.kkt_stationarity.le(2e-7).all(),'Optimizer clock/certificate failed')
    out.update(id=s['id'],variant=s['name'],label=s['label'],cut=s['cut'],receipt_sha256=sha256(folder/'receipt.json'),
        status='PASS',source_sha256=sha256(__file__),development_period=MODE=='development',independent_holdout=False)
    save(folder/'domain_acceptance.json',out);return out


def main(mode,workers=12,register_only=False):
    global STAGE,MODE
    require(__debug__,'Legacy simulation requires assertions');MODE=mode;STAGE,jobs=register(mode)
    if register_only:return
    setup(mode,STAGE);rows=[];errors=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        futures={pool.submit(one,s):s for s in jobs}
        for f in as_completed(futures):
            s=futures[f]
            try:
                r=f.result();rows.append(r);print('DOMAIN AUDITED',len(rows),'/',len(jobs),r['label'],r['cut'],r['variant'],r['sharpe'],flush=True)
            except Exception as e:errors.append(dict(id=s['id'],error=repr(e)));print('RETAINED DOMAIN FAILURE',errors[-1],flush=True)
            save(STAGE/'progress.json',dict(rows=rows,errors=errors,planned=len(jobs)))
    pd.DataFrame(rows).to_csv(STAGE/'metrics.csv',index=False);save(STAGE/'accounts_acceptance.json',dict(status='PASS' if not errors else 'REQUIRES_REVIEW',rows=rows,errors=errors,checked=len(rows)))
    require(not errors,'Incomplete accounts retained for audit')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['research','development'],required=True);p.add_argument('--workers',type=int,default=12);p.add_argument('--register-only',action='store_true')
    a=p.parse_args();main(a.mode,a.workers,a.register_only)
