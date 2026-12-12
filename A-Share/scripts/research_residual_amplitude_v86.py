"""Fixed forecasts, observed eligibility, contemporaneous score maps, unchanged raw ledger."""
import json,multiprocessing,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256,verify_files
from quant_research.research_review import freeze_plan
from quant_research.local_cache_v82 import local_copy
from quant_research.residual_amplitude_v86 import STYLE,map_signal,variants
from build_factors_v82 import save

B=ROOT/'data/processed/a_share_research_v86'
PARENT=ROOT/'data/processed/a_share_research_v85'
FIT_PARENT=ROOT/'data/processed/a_share_research_v84'
CONTROL=ROOT/'data/processed/a_share_research_v82'
DATA=ROOT/'data/processed/a_share_research_v81'
PARENT_SHA='5dcbdce23e0d7225fdd8ebecb27269162e89d2d764218db1d6988bc34440c5fb'
BOOK=None
PLAN=None
VECTORS={}
NATIVE=None
DAILY={}
CANDIDATES=[]
WRITER=None


def source_folder(label,cut,forecast):
    if forecast=='control' or (forecast=='reference' and label=='open5d'):
        return CONTROL/f'fits/{label}__{cut[:4]}__full__catboost__rank__median__tree'
    recipe='liquid_rmse' if forecast=='reference' else 'liquid_huber'
    require(forecast in ['reference','huber'],'Unknown fixed forecast')
    return FIT_PARENT/f'fits/{label}__{cut[:4]}__{recipe}'


def register():
    require(sha256(PARENT/'delivery_release.json')==PARENT_SHA,'Parent release changed')
    release=json.loads((PARENT/'delivery_release.json').read_text())['files'];files={}
    paths=[FIT_PARENT/'eligible.npy',FIT_PARENT/'preparation_acceptance.json',DATA/'inputs/keys.parquet']
    paths += [DATA/f'inputs/{k}.npy' for k in ['raw','rank','z','close5d','open5d']]
    for label in ['close5d','open5d']:
        for year in range(2020,2025):
            for family in ['control','reference','huber']:
                folder=source_folder(label,f'{year}-01-01',family);paths += [folder/'receipt.json',folder/'prediction.npy']
    for p in paths:
        name=str(p.relative_to(ROOT));require(name in release,'Unsealed input '+name);files[name]=release[name]
    for name in ['scripts/research_residual_amplitude_v86.py','src/quant_research/residual_amplitude_v86.py','scripts/audit_residual_amplitude_v86.py','scripts/analyze_residual_amplitude_v86.py']:
        files[name]=sha256(ROOT/name)
    templates=[s for s in json.loads((PARENT/'plan.json').read_text())['specs'] if s['variant85']=='control']
    require(len(templates)==10,'Missing paired controls')
    specs=[dict(s,**{k:v for k,v in variation.items() if k!='name'},variant86=variation['name'],
        variant85='amplitude86_'+variation['name'],id=f'amplitude86__{s["label"]}__{s["cut"][:4]}__{variation["name"]}') for s in templates for variation in variants()]
    plan=dict(specs=specs,implementation_and_forecast_files=files,parent_sha256=PARENT_SHA,new_model_fits=0,
        declared_before_new_outcomes=True,research_end_exclusive='2025-01-01',holdout_accessed=False,
        reference='reference_full: predeclared V84 liquid RMSE for close, V82 full-market Cat for open. Research reference only, not a previously unseen selection.',
        contrasts='Fixed full/reranked-residual shadows; new raw-residual amplitude clipped[-1,1] and novelty-scaled residual rank, sqrt(1-styleR2). Same forecasts/styles/eligibility/execution; no return-driven confidence fitting.',
        residual='Contemporaneous OLS/SVD rcond1e-10 on nine observed styles and intercept; no Y. Residual rounded1e-12. New amplitude=clip(e,-1,1); novelty=sqrt(clip(1-styleR2,0,1))*rank(e). StyleR2 is not predictive confidence. Clipping/rank/blending do not guarantee neutrality.',
        unchanged='1e8 capital, five sleeves99%, candidate200/retention400/band10%, same solver, dated fees, raw cash/share actions, limits,T+1,volume5%,impact.5.',
        selection='Default changes only if a common variant passes the frozen V83 economic gate against BOTH V82 control and per-clock reference, for BOTH labels. Also disclose per-clock research challengers passing both references for that label; never promote an isolated IC improvement.',
        multiplicity='All16 noncontrol candidate-label tests vs reference_full; common20session circular blocks,2000draws,seed86. Reused research, not independent validation.')
    freeze_plan(B/'plan.json',plan);return plan


def forecast(spec):
    folder=source_folder(spec['label'],spec['cut'],spec['forecast']);key=str(folder)
    if key not in VECTORS:
        p=folder/'receipt.json';deps=PLAN['implementation_and_forecast_files'];require(sha256(p)==deps[str(p.relative_to(ROOT))],'Forecast receipt changed')
        r=json.loads(p.read_text());require(r['files']['prediction.npy']==deps[str((folder/'prediction.npy').relative_to(ROOT))],'Forecast identity differs')
        VECTORS[key]=(np.load(local_copy(folder/'prediction.npy',r['files']['prediction.npy']),mmap_mode='r'),r['first'],r['last'])
    return VECTORS[key]


def predictions(spec):
    import research_end_to_end_v51 as research
    from replay_end_to_end_v51 import CTX
    from strategy_signals_v63 import features
    c=research.context();v,first,last=forecast(spec);out={};diagnostics=[]
    for day,s in CTX['slices'].items():
        if str(day)<spec['cut']:continue
        require(day.year<2025 and first<=s.start<s.stop<=last,'Signal/prediction boundary differs')
        f=features(day);x=np.column_stack([f['rank'][:,f['names'].index(n)] for n in STYLE])
        result=map_signal(v[s.start-first:s.stop-first],x,NATIVE[s],spec['mapping'])
        ix=result['indices'];ids=c['keys'].security_id.iloc[s].to_numpy()[ix];score=result['score']
        order=np.lexsort((ids,-score));out[day]=list(zip(ids[order],score[order]))
        DAILY[day]={sid:(float(m),float(q),float(r),float(b)) for sid,m,q,r,b in zip(ids,result['model'],result['quality'],result['risk'],result['beta'])}
        diagnostics.append(dict(signal_date=day,**result['diagnostic']))
    BOOK.SIGNAL_DIAGNOSTICS=diagnostics
    return out


def weights(selected,scores,rows,kind,direction,old_target,budget,*,decision):
    w=BOOK.portfolio_weights(selected,scores,rows,kind,direction,old_target,budget,decision=decision)
    if selected:
        day=rows[selected[0]].trade_date;signal=BOOK.physical.CTX['previous'][day]
        for sid,value in zip(selected,w):
            m,q,r,b=DAILY[signal][sid]
            CANDIDATES.append(dict(trade_date=day,signal_date=signal,security_id=sid,model=m,quality=q,risk=r,beta=b,
                score=float(scores[sid]),optimizer_weight=float(value),decision_quote=float(rows[sid].decision_quote)))
    return w


def writer(path,value):
    path=Path(path)
    if path.name=='receipt.json':
        if not CANDIDATES:raise ValueError('Missing pre-fill candidate trace')
        for name,frame in [('decision_candidates.parquet',pd.DataFrame(CANDIDATES)),('signal_diagnostics.parquet',pd.DataFrame(BOOK.SIGNAL_DIAGNOSTICS))]:
            frame.to_parquet(path.parent/name,index=False);value['files'][name]=sha256(path.parent/name)
        value['signal_mapping_source_sha256']=sha256(__file__)
    WRITER(path,value)


def setup():
    global BOOK,NATIVE,WRITER
    import research_iteration_v83 as legacy
    stage=B/'setup';stage.mkdir(parents=True,exist_ok=True)
    if not (stage/'plan.json').exists():shutil.copyfile(B/'plan.json',stage/'plan.json')
    legacy.B=stage;legacy.PLAN=PLAN;legacy.setup();BOOK=legacy.BOOK
    parent=BOOK.physical.P;dest=B/'physical';(dest/'inputs').mkdir(parents=True,exist_ok=True)
    for p in (parent/'inputs').iterdir():
        if p.is_file() and not (dest/'inputs'/p.name).exists():shutil.copyfile(p,dest/'inputs'/p.name)
    if not (dest/'parent_snapshot.json').exists():shutil.copyfile(parent/'snapshot.json',dest/'parent_snapshot.json')
    freeze_plan(dest/'snapshot.json',dict(parent_snapshot_path=str((parent/'snapshot.json').relative_to(ROOT)),parent_snapshot_archive='parent_snapshot.json',
        parent_snapshot_sha256=sha256(parent/'snapshot.json'),plan_sha256=sha256(B/'plan.json'),
        implementation_sha256={k:v for k,v in PLAN['implementation_and_forecast_files'].items() if k.startswith(('src/','scripts/'))},holdout_accessed=False))
    p=FIT_PARENT/'eligible.npy';NATIVE=np.load(local_copy(p,PLAN['implementation_and_forecast_files'][str(p.relative_to(ROOT))]),mmap_mode='r')
    BOOK.physical.P=dest;BOOK.physical.predictions_for=predictions;BOOK.physical.portfolio_weights=weights
    WRITER=BOOK.physical.write_json;BOOK.physical.write_json=writer


def one(s):
    DAILY.clear();CANDIDATES.clear()
    result=BOOK.one(s);require(result['status']=='AUDITED','Retained failed case '+str(result))
    from audit_residual_amplitude_v86 import audit_case
    return audit_case(s,B/'physical/accounts'/s['id'])


def main(workers=20,register_only=False):
    global PLAN
    require(__debug__,'Unsealed legacy replay requires assertions');B.mkdir(parents=True,exist_ok=True);PLAN=register()
    if register_only:return
    verify_files(ROOT,PLAN['implementation_and_forecast_files']);setup();rows=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        for f in as_completed([pool.submit(one,s) for s in PLAN['specs']]):
            rows.append(f.result());save(B/'account_progress.json',dict(completed=len(rows),planned=90));print('Audited account',len(rows),'/90',flush=True)
    save(B/'accounts_acceptance.json',dict(status='PASS',checked=90,rows=rows,plan_sha256=sha256(B/'plan.json'),source_sha256=sha256(__file__),holdout_accessed=False))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=20);p.add_argument('--register-only',action='store_true');a=p.parse_args();main(a.workers,a.register_only)
