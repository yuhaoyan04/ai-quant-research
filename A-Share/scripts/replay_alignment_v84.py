"""Fixed V82 allocation/execution, with newly audited conditional CatBoost forecasts."""
import json,multiprocessing,shutil
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np,pandas as pd
from quant_research.strict_integrity import require,sha256,verify_files
from quant_research.research_review import freeze_plan
from quant_research.local_cache_v82 import local_copy
from quant_research.strategy_iteration_v83 import symmetric
from train_alignment_v84 import B,CONTROL,DATA,ROOT,save,task_id

BOOK=None
VECTORS={}


def vector(spec):
    key=(spec['label'],spec['cut'],spec['variant84'])
    if key not in VECTORS:
        folder=CONTROL/f'fits/{spec["label"]}__{spec["cut"][:4]}__full__catboost__rank__median__tree' if spec['variant84']=='control' else B/'fits'/task_id(dict(label=spec['label'],cut=spec['cut'],variant=spec['variant84']))
        binding=json.loads((B/'model_bindings.json').read_text())['files'];path=folder/'receipt.json'
        require(sha256(path)==binding[str(path.relative_to(ROOT))],'Bound forecast changed')
        r=json.loads(path.read_text());v=np.load(local_copy(folder/'prediction.npy',r['files']['prediction.npy']),mmap_mode='r')
        VECTORS[key]=(v,r['first'],r['last'])
    return VECTORS[key]


def predictions(spec):
    import research_end_to_end_v51 as research
    from replay_end_to_end_v51 import CTX
    from strategy_signals_v63 import features
    c=research.context();v,first,last=vector(spec);out={}
    for day,s in CTX['slices'].items():
        if str(day)<spec['cut']:continue
        require(day.year<2025 and first<=s.start<s.stop<=last,'Forecast boundary/membership')
        f=features(day);col=lambda n:f['rank'][:,f['names'].index(n)]
        q=np.mean([col(n) for n in ['earnings_yield_ttm','book_to_price_mrq','sales_yield_ttm','roe_proxy','net_cashflow_to_earnings_proxy']],axis=0)
        risk=np.mean([col(n) for n in ['volatility_60d','downside_volatility_60d','market_residual_vol_60d']],axis=0)
        score=.2*symmetric(v[s.start-first:s.stop-first])+.25*q-.25*risk-.3*col('market_beta_60d')
        ids=c['keys'].security_id.iloc[s].to_numpy();order=np.lexsort((ids,-score));out[day]=list(zip(ids[order],score[order]))
    return out


def setup():
    global BOOK
    import research_iteration_v83 as legacy
    plan=json.loads((B/'plan.json').read_text());stage=B/'setup';stage.mkdir(exist_ok=True)
    if not (stage/'plan.json').exists():shutil.copyfile(B/'plan.json',stage/'plan.json')
    legacy.B=stage;legacy.PLAN=plan;legacy.setup();BOOK=legacy.BOOK
    parent=BOOK.physical.P;dest=B/'physical';(dest/'inputs').mkdir(parents=True,exist_ok=True)
    for p in (parent/'inputs').iterdir():
        if p.is_file() and not (dest/'inputs'/p.name).exists():shutil.copyfile(p,dest/'inputs'/p.name)
    if not (dest/'parent_snapshot.json').exists():shutil.copyfile(parent/'snapshot.json',dest/'parent_snapshot.json')
    freeze_plan(dest/'snapshot.json',dict(parent_snapshot_path=str((parent/'snapshot.json').relative_to(ROOT)),
        parent_snapshot_archive='parent_snapshot.json',parent_snapshot_sha256=sha256(parent/'snapshot.json'),
        model_bindings_sha256=sha256(B/'model_bindings.json'),plan_sha256=sha256(B/'plan.json'),
        implementation_sha256={'scripts/replay_alignment_v84.py':sha256(__file__)},holdout_accessed=False))
    BOOK.physical.P=dest;BOOK.physical.predictions_for=predictions


def audit_case(spec,folder):
    from stress_execution_v82 import audit_case as independent
    result=independent(spec,folder);r=json.loads((folder/'receipt.json').read_text())
    require(r['snapshot_sha256']==sha256(B/'physical/snapshot.json'),'Snapshot changed')
    error=None
    if spec['variant84']=='control':
        old=CONTROL/f'physical/accounts/modular82__{spec["label"]}__{spec["cut"][:4]}__full_catboost'
        a=pd.read_parquet(folder/'nav.parquet');b=pd.read_parquet(old/'nav.parquet');require(a.trade_date.equals(b.trade_date),'Control dates differ')
        cols=['nav','cash','return','fees','slippage','overnight_pnl','intraday_pnl','corporate_action_pnl'];error=float(np.max(abs(a[cols].to_numpy()-b[cols].to_numpy())))
        require(error==0,'Control failed exact reproduction')
    result.update(variant=spec['variant84'],control_max_error=error);save(B/'account_audit'/(spec['id']+'.json'),result);return result


def one(s):
    result=BOOK.one(s);require(result['status']=='AUDITED','Retained failed account '+str(result));return audit_case(s,B/'physical/accounts'/s['id'])


def main():
    require(json.loads((B/'model_audit_acceptance.json').read_text())['status']=='PASS','Model audit incomplete')
    plan=json.loads((B/'plan.json').read_text());files={}
    for s in plan['specs']:
        folder=CONTROL/f'fits/{s["label"]}__{s["cut"][:4]}__full__catboost__rank__median__tree' if s['variant84']=='control' else B/'fits'/task_id(dict(label=s['label'],cut=s['cut'],variant=s['variant84']))
        r=json.loads((folder/'receipt.json').read_text());files[str((folder/'receipt.json').relative_to(ROOT))]=sha256(folder/'receipt.json');files[str((folder/'prediction.npy').relative_to(ROOT))]=r['files']['prediction.npy']
    freeze_plan(B/'model_bindings.json',dict(files=files,model_audit_sha256=sha256(B/'model_audit_acceptance.json')))
    verify_files(ROOT,files);setup();rows=[]
    with ProcessPoolExecutor(max_workers=20,mp_context=multiprocessing.get_context('fork')) as pool:
        for f in as_completed([pool.submit(one,s) for s in plan['specs']]):
            rows.append(f.result());save(B/'account_progress.json',dict(completed=len(rows),planned=40));print('Audited account',len(rows),'/40',flush=True)
    save(B/'accounts_acceptance.json',dict(status='PASS',checked=40,rows=rows,plan_sha256=sha256(B/'plan.json'),source_sha256=sha256(__file__),holdout_accessed=False))


if __name__=='__main__':main()
