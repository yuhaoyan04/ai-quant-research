"""Saved-ledger/decision-trace audits and sampled contemporaneous signal reconstruction."""
import json
from types import SimpleNamespace
import numpy as np,pandas as pd
from scipy.stats import rankdata
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
import research_style_retention_v87 as study
from quant_research.signal_mapping_v85 import STYLE


def audit_case(spec,folder):
    from stress_execution_v82 import audit_case as raw_audit
    a=raw_audit(spec,folder);r=json.loads((folder/'receipt.json').read_text())
    require(r['snapshot_sha256']==sha256(study.B/'physical/snapshot.json') and r['signal_mapping_source_sha256']==sha256(study.__file__),'Trace/source snapshot differs')
    f=pd.read_parquet(folder/'decision_candidates.parquet')
    require(len(f)>0 and (f.signal_date<f.trade_date).all() and pd.to_datetime(f.trade_date).max()<pd.Timestamp('2025-01-01'),'Invalid decision clock')
    require(not f.duplicated(['trade_date','security_id']).any(),'Duplicate candidate in one sleeve decision')
    score=.2*f.model.to_numpy()+.25*f.quality.to_numpy()-.25*f.risk.to_numpy()-.3*f.beta.to_numpy()
    error=float(np.max(abs(score-f.score.to_numpy())));require(error<1e-13,'Pre-fill score decomposition differs')
    groups=f.groupby('trade_date').optimizer_weight
    require(abs(groups.sum()-1).max()<1e-8 and f.optimizer_weight.ge(0).all(),'Optimizer target budget differs')
    caps=f.groupby('trade_date').size().map(lambda n:max(.03,1/n))
    require((groups.max()<=caps+1e-8).all(),'Pre-rounding candidate cap violated')
    if spec['mapping']!='full':
        import research_end_to_end_v51 as research
        from replay_end_to_end_v51 import CTX
        c=research.context();native=np.load(study.FIT_PARENT/'eligible.npy',mmap_mode='r')
        for signal,g in f.groupby('signal_date'):
            s=CTX['slices'][signal];loc=pd.Index(c['keys'].security_id.iloc[s]).get_indexer(g.security_id)
            require((loc>=0).all() and native[s.start+loc].all(),'Unobservable/ineligible name entered candidate pool')
    reproduction=None
    if spec['mapping']=='pool_rank':
        old=study.ROOT/f'data/processed/a_share_research_v85/physical/accounts/mapping85__{spec["label"]}__{spec["cut"][:4]}__{spec["forecast"]}_model_rank'
    elif spec['mapping']=='amplitude':
        old=study.PARENT/f'physical/accounts/amplitude86__{spec["label"]}__{spec["cut"][:4]}__{spec["forecast"]}_amplitude'
    elif spec['mapping']=='full':
        if spec['forecast']=='control' or (spec['forecast']=='reference' and spec['label']=='open5d'):
            old=study.CONTROL/f'physical/accounts/modular82__{spec["label"]}__{spec["cut"][:4]}__full_catboost'
        else:
            recipe='liquid_rmse' if spec['forecast']=='reference' else 'liquid_huber'
            old=study.FIT_PARENT/f'physical/accounts/alignment84__{spec["label"]}__{spec["cut"][:4]}__{recipe}'
    if spec['mapping'] in ['full','pool_rank','amplitude']:
        n=pd.read_parquet(folder/'nav.parquet');p=pd.read_parquet(old/'nav.parquet')
        require(n.trade_date.equals(p.trade_date),'Shadow calendar differs')
        cols=['nav','cash','return','fees','slippage','overnight_pnl','intraday_pnl','corporate_action_pnl']
        reproduction=float(np.max(abs(n[cols].to_numpy()-p[cols].to_numpy())));require(reproduction==0,'Endpoint/full-score shadow changed economics')
    a.update(variant=spec['variant87'],shadow_max_error=reproduction,trace_rows=len(f),score_formula_max_error=error)
    study.save(study.B/'account_audit'/(spec['id']+'.json'),a);return a


def reference(p,x,ok,policy):
    rank=lambda a:np.zeros(len(a)) if len(a)<2 else 2*(rankdata(a,method='average')-1)/(len(a)-1)-1
    ids=np.arange(len(p)) if policy=='full' else np.where(ok)[0]
    m=rank(p)[ids] if policy=='full' else rank(p[ids]);z=x[ids].copy()
    if policy=='amplitude' or policy.startswith('retain'):
        e=m.copy()
        if len(m)>=30:
            scale=z.std(0);keep=scale>1e-12;d=np.column_stack([np.ones(len(m)),(z[:,keep]-z[:,keep].mean(0))/scale[keep]])
            e=m-d@np.linalg.lstsq(d,m,rcond=1e-10)[0]
            if e.std()<max(1e-12,1e-8*m.std()):e=np.zeros_like(e)
        er=np.round(e,12)
        if policy=='amplitude':m=np.clip(er,-1,1)
        else:
            rho={'retain25':.25,'retain50':.5,'retain75':.75}[policy]
            m=np.clip((1-rho)*er+rho*m,-1,1)
    q=np.mean([z[:,j] for j in range(5)],axis=0);risk=np.mean([z[:,j] for j in range(5,8)],axis=0)
    return ids,.2*m+.25*q-.25*risk-.3*z[:,8]


def main():
    study.PLAN=json.loads((study.B/'plan.json').read_text());study.BOOK=SimpleNamespace()
    freeze_plan(study.B/'signal_audit_plan.json',dict(source_sha256=sha256(__file__),plan_sha256=sha256(study.B/'plan.json'),
        scope='All130recipes, first/middle/last dates (390 cross-sections); separate arithmetic, shared standard rank/LAPACK primitives. Y arrays removed from signal context.',holdout_accessed=False))
    import research_end_to_end_v51 as research
    import replay_end_to_end_v51 as execution
    research.P=study.DATA;research.CTX.clear();c=research.context();c['y']={}
    study.NATIVE=np.load(study.FIT_PARENT/'eligible.npy',mmap_mode='r')
    slices={pd.Timestamp(c['dates'][s.start]).date():s for s in c['slices']};checks=[];sources=set()
    for spec in study.PLAN['specs']:
        days=sorted(d for d in slices if str(d)>=spec['cut']);sample=[days[0],days[len(days)//2],days[-1]]
        execution.CTX['slices']={d:slices[d] for d in sample};study.DAILY.clear();actual=study.predictions(spec)
        v,first,last=study.forecast(spec);folder=study.source_folder(spec['label'],spec['cut'],spec['forecast']);r=json.loads((folder/'receipt.json').read_text())
        require(pd.Timestamp(r['last_known'])<pd.Timestamp(spec['cut']),'Immature source forecast');sources.add(str(folder))
        for day in sample:
            s=slices[day];x=np.column_stack([np.asarray(c['x']['rank'][s,c['names'].index(n)],float) for n in STYLE])
            ids,score=reference(np.asarray(v[s.start-first:s.stop-first],float),x,study.NATIVE[s],spec['mapping'])
            names=c['keys'].security_id.iloc[s].to_numpy()[ids];order=np.lexsort((names,-score))
            require(np.array_equal(names[order],np.array([a[0] for a in actual[day]])),'Observed pool or score ordering differs')
            error=float(np.max(abs(score[order]-np.array([a[1] for a in actual[day]])),initial=0));require(error<2e-12,'Independent score reconstruction differs')
            checks.append(dict(id=spec['id'],signal_date=str(day),rows=len(ids),maximum_error=error))
    require(len(checks)==390 and len(sources)==25,'Incomplete signal/source audit')
    study.save(study.B/'signal_audit_acceptance.json',dict(status='PASS',checks=len(checks),rows_checked=sum(a['rows'] for a in checks),maximum_error=max(a['maximum_error'] for a in checks),source_forecasts=len(sources),rows=checks,source_sha256=sha256(__file__),holdout_accessed=False))
    print('Signal audit accepted',len(checks),flush=True)


if __name__=='__main__':main()
