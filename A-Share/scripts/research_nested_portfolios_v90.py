"""Four nested calibration cuts, 2021-24; no 2025-26 observations or Y.

The earliest source OOF year is 2020, so no fabricated 2020 calibrator is used.
The existing five-cut V82 controls remain the broader historical reference.
"""
import json,multiprocessing,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from quant_research.strategy_iteration_v83 import symmetric
from quant_research.portfolio_development_v90 import solve
from prepare_development_v89 import design
from build_factors_v82 import save
import run_development_v89 as logic
import research_iteration_v83 as legacy

B=ROOT/'data/processed/a_share_development_v90/nested_research';PREP=ROOT/'data/processed/a_share_development_v89'
P=ROOT/'data/processed/a_share_research_v81';F=ROOT/'data/processed/a_share_research_v82'
CURRENT=None;FORECASTS={}


def specs():
    variants=[v for v in logic.variants() if v['name'] in ['control','cal_blend_full','cal_model_full','cal_model_account']]
    templates=[s for s in json.loads((F/'physical_plan.json').read_text())['specs'] if s['variant82']=='full_catboost' and int(s['cut'][:4])>=2021]
    return [dict(s,**{k:v for k,v in v.items() if k!='turnover_cost'},turnover_cost=.0015,
        id=f'nested90__{s["label"]}__{s["cut"][:4]}__{v["name"]}') for s in templates for v in variants]


def register():
    files={}
    for kind in ['raw','rank','z']:files[str((P/f'inputs/{kind}.npy').relative_to(ROOT))]=sha256(P/f'inputs/{kind}.npy')
    for label in ['close5d','open5d']:
        for year in range(2021,2025):
            folder=F/f'fits/{label}__{year}__full__catboost__rank__median__tree'
            for name in ['receipt.json','prediction.npy']:files[str((folder/name).relative_to(ROOT))]=sha256(folder/name)
    for p in [Path(__file__),ROOT/'scripts/run_development_v89.py',ROOT/'src/quant_research/portfolio_development_v90.py',
        ROOT/'src/quant_research/portfolio_development_v89.py',PREP/'calibration.json']:
        files[str(p.relative_to(ROOT))]=sha256(p)
    plan=dict(specs=specs(),implementation_and_forecast_files=files,earliest_cut='2021-01-01',
        calibration='Only matured nonoverlapping OOF predictions from years strictly before each training cutoff.',
        original_five_cuts_unchanged=True,reason_2020_not_repeated='No pre-2020 OOF source; do not fit a calibrator on future years.',
        outcomes_previously_researched=True,unseen_validation=False,post2025_prices_or_labels_used=False)
    freeze_plan(B/'plan.json',plan);return plan


def predictions(s):
    import research_end_to_end_v51 as research
    c=research.context();key=f'{s["label"]}__{s["cut"][:4]}'
    if key not in FORECASTS:
        folder=F/f'fits/{s["label"]}__{s["cut"][:4]}__full__catboost__rank__median__tree';r=json.loads((folder/'receipt.json').read_text())
        require(pd.Timestamp(r['last_known'])<pd.Timestamp(s['cut']),'Model maturity violation')
        FORECASTS[key]=(np.load(folder/'prediction.npy',mmap_mode='r'),r['first'],r['last'])
    pred,first,last=FORECASTS[key];out={}
    coef=logic.CAL[key].get(s['alpha'])
    for day,sl in logic.physical.CTX['slices'].items():
        if str(day)<s['cut']:continue
        require(str(day)<'2025-01-01' and first<=sl.start<sl.stop<=last,'Nested prediction coverage')
        f=logic.risk.features(day);x=design(pred[sl.start-first:sl.stop-first],f['rank'],f['names'])
        score=.2*x[:,0]+.25*x[:,1]-.25*x[:,2]-.30*x[:,3] if s['alpha']=='old' else np.column_stack([np.ones(len(x)),x])@coef
        ids=c['keys'].security_id.iloc[sl].to_numpy();order=np.lexsort((ids,-score));out[day]=list(zip(ids[order],score[order]))
    return out


def setup(plan):
    stage=B/'setup';stage.mkdir(parents=True,exist_ok=True)
    if not (stage/'plan.json').exists():shutil.copyfile(B/'plan.json',stage/'plan.json')
    legacy.B=stage;legacy.PLAN=plan;legacy.setup();book=legacy.BOOK;parent=book.physical.P;dest=B/'physical'
    (dest/'inputs').mkdir(parents=True,exist_ok=True)
    for p in (parent/'inputs').iterdir():
        target=dest/'inputs'/p.name
        if not target.exists():shutil.copyfile(p,target)
        require(sha256(p)==sha256(target),'Research registry changed')
    freeze_plan(dest/'snapshot.json',dict(parent_snapshot_path=str((parent/'snapshot.json').relative_to(ROOT)),
        parent_snapshot_sha256=sha256(parent/'snapshot.json'),plan_sha256=sha256(B/'plan.json'),holdout_accessed=False))
    logic.physical=book.physical;logic.physical.P=dest;logic.physical.predictions_for=predictions;logic.physical.portfolio_weights=logic.weights
    logic.solve=solve
    ix=json.loads((PREP/'return_index.json').read_text());logic.RID={s:i for i,s in enumerate(ix['ids'])};logic.RDAY={s:i for i,s in enumerate(ix['dates'])}
    # Slice the stored return matrix before any research optimizer can see it.
    bound=next(i for i,d in enumerate(ix['dates']) if d>='2025-01-01')
    logic.RET=np.load(PREP/'returns.npy',mmap_mode='r')[:bound];logic.MRET=np.load(PREP/'market_returns.npy',mmap_mode='r')[:bound]
    logic.CAL=json.loads((PREP/'calibration.json').read_text())


def one(s):
    from stress_execution_v82 import audit_case
    from audit_strategy_account_v63 import audit
    logic.SPEC=s;logic.DIAGNOSTICS.clear();r=logic.physical.attempt(s)
    require(r['status']=='REPLAY_COMPLETE_PENDING_INDEPENDENT_AUDIT','Incomplete research account retained '+str(r))
    folder=logic.physical.P/'accounts'/s['id'];receipt=json.loads((folder/'receipt.json').read_text())
    if 'portfolio_diagnostics.parquet' not in receipt['files']:
        pd.DataFrame(logic.DIAGNOSTICS).to_parquet(folder/'portfolio_diagnostics.parquet',index=False)
        receipt['files']['portfolio_diagnostics.parquet']=sha256(folder/'portfolio_diagnostics.parquet');save(folder/'receipt.json',receipt)
    audit(folder)
    a=audit_case(s,folder)
    diag=pd.read_parquet(folder/'portfolio_diagnostics.parquet')
    require((diag.feature_date<diag.execution_date).all() and diag.kkt_stationarity.le(2e-7).all(),'Nested risk certificate')
    nav=pd.read_parquet(folder/'nav.parquet');shadow=None
    if s['name']=='control':
        old=pd.read_parquet(F/f'physical/accounts/modular82__{s["label"]}__{s["cut"][:4]}__full_catboost/nav.parquet')
        shadow=float(np.max(abs(nav[['nav','cash','return']].to_numpy()-old[['nav','cash','return']].to_numpy())))
        require(shadow==0,'Research control is not exact')
    out=dict(id=s['id'],variant=s['name'],label=s['label'],cut=s['cut'],**a['result'],shadow_error=shadow,receipt_sha256=sha256(folder/'receipt.json'))
    save(folder/'nested_acceptance.json',dict(status='PASS',**out));return out


def main(workers=16):
    require(__debug__,'Unsealed replay requires assertions');B.mkdir(parents=True,exist_ok=True);plan=register();setup(plan);rows=[];failures=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        tasks={pool.submit(one,s):s for s in plan['specs']}
        for f in as_completed(tasks):
            try:
                r=f.result();rows.append(r);print('NESTED',len(rows),'/',len(tasks),r['label'],r['cut'],r['variant'],r['sharpe'],flush=True)
            except Exception as e:failures.append(dict(id=tasks[f]['id'],error=repr(e)));print('RETAINED NESTED FAILURE',failures[-1],flush=True)
            save(B/'progress.json',dict(rows=rows,failures=failures,planned=len(tasks)))
    pd.DataFrame(rows).to_csv(B/'metrics.csv',index=False);save(B/'acceptance.json',dict(status='PASS' if not failures else 'REQUIRES_REVIEW',rows=rows,failures=failures))


if __name__=='__main__':main()
