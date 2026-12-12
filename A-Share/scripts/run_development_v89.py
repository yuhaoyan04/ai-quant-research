"""Registered return-calibration/covariance contrasts on an already observed period.

Preserve all trials. No training on 2025-26 labels and no execution relaxation.
"""
import argparse,json,multiprocessing
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np,pandas as pd,yaml
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from quant_research.strategy_iteration_v83 import symmetric
from quant_research.portfolio_development_v89 import covariance,solve
from quant_research.actual_inventory_cost import reference_quantity
from quant_research.convex_risk_weights import risk_weights
from prepare_development_v89 import design
from build_factors_v82 import save
import bind_development_v89 as binding

B=binding.B;S=binding.S;physical=binding.physical;risk=binding.risk
SPEC=None;DIAGNOSTICS=[];RET=None;MRET=None;RID={};RDAY={};CAL={}


def variants():
    return [dict(name='control',alpha='old',cov='diagonal',account=False,cost='old_target'),
        dict(name='qp_shadow',alpha='old',cov='diagonal',account=False,cost='old_target'),
        dict(name='cov_rank',alpha='old',cov='full',account=False,cost='old_target'),
        *[dict(name=f'cal_{a}_{c}',alpha=a,cov=c,account=False,cost='old_target') for a in ['blend','model'] for c in ['diagonal','full']],
        *[dict(name=f'cal_{a}_account',alpha=a,cov='full',account=True,cost='old_target') for a in ['blend','model']],
        dict(name='cal_blend_account_net',alpha='blend',cov='full',account=True,cost='actual_net'),
        dict(name='cal_blend_account_cost30',alpha='blend',cov='full',account=True,cost='old_target',turnover_cost=.003),
        dict(name='cal_model_full_cost30',alpha='model',cov='full',account=False,cost='old_target',turnover_cost=.003)]


def specs():
    base=yaml.safe_load((ROOT/'config/final_evaluation_v88.yaml').read_text())['portfolio']
    return [dict(base,**{k:v for k,v in v.items() if k!='turnover_cost'},turnover_cost=v.get('turnover_cost',base['turnover_cost']),
        id=f'dev89__{label}__{v["name"]}',label=label,direction='long',weights='minvar_turnover',signal='defensive_lowbeta',
        kind='observed_period_development',model='catboost',x='rank',y='median',cut='2025-01-01',start='2025-01-01',
        participation=.05,impact_coefficient=.5,opening_basis='official',borrow_rate=0,short_pool='liquid')
        for label in ['close5d','open5d'] for v in variants()]


def predictions(spec):
    out={};coef=CAL[spec['label']+'__2025'].get(spec['alpha'])
    for day,sl in physical.CTX['slices'].items():
        f=risk.features(day);x=design(binding.PRED[spec['label']][sl],f['rank'],f['names'])
        score=.2*x[:,0]+.25*x[:,1]-.25*x[:,2]-.30*x[:,3] if spec['alpha']=='old' else np.column_stack([np.ones(len(x)),x])@coef
        ids=binding.C['keys'].security_id.iloc[sl].to_numpy();order=np.lexsort((ids,-score));out[day]=list(zip(ids[order],score[order]))
    return out


def risk_inputs(ids,f):
    b=[];r=[];missing=0
    for sid in ids:
        ix=f['index'].get(sid)
        if ix is None:b.append(1.);r.append(.03);missing+=1
        else:b.append(f['raw'][ix,f['names'].index('market_beta_60d')]);r.append(f['raw'][ix,f['names'].index('market_residual_vol_60d')])
    return np.clip(b,-1,3),np.clip(r,.005,.15),missing


def full_cov(day,ids,beta,residual,ms):
    end=RDAY[str(day)]+1;start=max(0,end-120)
    x=np.full((end-start,len(ids)),np.nan)
    for j,sid in enumerate(ids):
        if sid in RID:x[:,j]=RET[start:end,RID[sid]]
    return covariance(x,beta,residual,MRET[start:end],ms)


def weights(selected,scores,rows,kind,direction,old_target,budget,*,decision):
    if not selected:return np.array([])
    require(kind=='minvar_turnover' and direction==1,'Long-only portfolio required')
    day=rows[selected[0]].trade_date;signal=physical.CTX['previous'][day]
    require(signal<day,'Risk/alpha clock must precede execution')
    f=risk.features(signal);beta,res,_=risk_inputs(selected,f);ms=risk.market_sigma(signal)
    prior=np.array([reference_quantity(s,old_target,decision,SPEC['cost'])*rows[s].decision_quote/max(1,budget) for s in selected])
    raw=np.array([scores[s] for s in selected]);alpha=.002*symmetric(raw) if SPEC['alpha']=='old' else raw
    if SPEC['name']=='control':
        w,info=risk_weights(raw,beta,res,ms,prior,turnover_cost=SPEC['turnover_cost'],beta_cap=.65,name_cap=.03)
        info['kkt_stationarity']=info['kkt_free_max_error'];info['kkt_primal']=0.
    else:
        background={};cross=None;fraction=1.
        if SPEC['account']:
            for sid,total in decision['actual'].items():
                q=total-decision['sleeve_actual'].get(sid,0)
                require(q>=0,'Invalid economic sleeve ownership')
                if not q:continue
                mark=decision['known_marks'].get(sid)
                if mark is None and sid in rows:mark=rows[sid].decision_quote
                require(mark is not None and np.isfinite(mark) and mark>=0,'No known background mark')
                background[sid]=q*mark/decision['capital']
            ids=selected+sorted(set(background)-set(selected));b,r,missing=risk_inputs(ids,f)
            entire=full_cov(signal,ids,b,r,ms);cov=entire[:len(selected),:len(selected)]
            cross=entire[:len(selected)]@np.array([background.get(s,0.) for s in ids]);fraction=budget/decision['capital']
        elif SPEC['cov']=='full':cov=full_cov(signal,selected,beta,res,ms)
        else:cov=np.diag(res*res)+np.clip(ms,.003,.04)**2*np.outer(beta,beta)
        w,info=solve(alpha,beta,cov,prior,turnover=SPEC['turnover_cost'],fraction=fraction,cross=cross)
        info['background_weight']=float(sum(background.values()))
    DIAGNOSTICS.append(dict(execution_date=day,feature_date=signal,**info));return w


def audit(spec,folder):
    from quant_research.account_audit_v89 import reconcile,metrics
    from audit_remaining_v77 import readflows
    import audit_holdout_accounting_v66 as independent
    independent.RAW=RAW
    holder=independent.audit(folder)
    frames={n:pd.read_parquet(folder/f'{n}.parquet') for n in ['nav','positions','fills','claims','sleeves']}
    errors=reconcile(frames['nav'],frames['positions'],frames['fills'],frames['claims'],readflows(folder),frames['sleeves'])
    nav=frames['nav'];require(len(nav)==459 and str(nav.trade_date.min())=='2025-01-02' and str(nav.trade_date.max())=='2026-11-25','Incomplete development period')
    require(nav.short_weight.eq(0).all() and nav.borrow_fee.eq(0).all(),'Unregistered borrowing')
    diag=pd.read_parquet(folder/'portfolio_diagnostics.parquet')
    require(len(diag)==458 and (diag.feature_date<diag.execution_date).all(),'Optimizer temporal alignment')
    require(diag.kkt_stationarity.le(2e-7).all() and diag.kkt_primal.le(2e-7).all(),'Optimizer certificate failed')
    require(diag.sum_weight.sub(1).abs().max()<1e-8 and diag.max_weight.le(.030001).all() and (diag.portfolio_beta<=diag.enforced_beta_cap+2e-7).all(),'Weight/beta constraints failed')
    shadow_error=None
    if spec['name']=='control':
        old=pd.read_parquet(S/f'physical/accounts/final88__{spec["label"]}/nav.parquet')
        cols=['nav','cash','return','fees','slippage','overnight_pnl','intraday_pnl','corporate_action_pnl']
        shadow_error=float(np.max(abs(nav[cols].to_numpy()-old[cols].to_numpy())))
        require(shadow_error==0,'Frozen V88 control did not reproduce exactly')
    result=dict(status='PASS',id=spec['id'],label=spec['label'],variant=spec['name'],**metrics(nav.nav,nav.trade_date),
        mean_gross=float(nav.gross_weight.mean()) if 'gross_weight' in nav else float(nav.long_weight.mean()),
        fees=float(nav.fees.sum()),slippage=float(nav.slippage.sum()),max_ledger_error=max(errors.values()),
        shadow_max_error=shadow_error,receipt_sha256=sha256(folder/'receipt.json'),source_sha256=sha256(__file__),
        development_period=True,independent_holdout=False)
    save(folder/'development_acceptance.json',result);return result


def one(spec):
    global SPEC
    SPEC=spec;DIAGNOSTICS.clear();folder=physical.P/'accounts'/spec['id']
    r=physical.attempt(spec);require(r['status']=='REPLAY_COMPLETE_PENDING_INDEPENDENT_AUDIT','Retained account failure '+str(r))
    receipt=json.loads((folder/'receipt.json').read_text())
    if 'portfolio_diagnostics.parquet' not in receipt['files']:
        require(len(DIAGNOSTICS)==458,'Missing pre-order optimizer provenance')
        pd.DataFrame(DIAGNOSTICS).to_parquet(folder/'portfolio_diagnostics.parquet',index=False)
        receipt['files']['portfolio_diagnostics.parquet']=sha256(folder/'portfolio_diagnostics.parquet');save(folder/'receipt.json',receipt)
    return audit(spec,folder)


def main(workers=12,register_only=False):
    global RET,MRET,RID,RDAY,CAL,RAW
    require(__debug__,'Unsealed replay requires assertions')
    require(json.loads((B/'preparation_acceptance.json').read_text())['status']=='PASS','Missing preparation')
    source=[Path(__file__),ROOT/'scripts/bind_development_v89.py',ROOT/'scripts/prepare_development_v89.py',
        ROOT/'src/quant_research/portfolio_development_v89.py',ROOT/'src/quant_research/account_audit_v89.py',ROOT/'config/development_v89.yaml',
        Path(physical.__file__),B/'calibration.json',B/'preparation_acceptance.json']
    freeze_plan(B/'plan.json',dict(specs=specs(),implementation={str(p.relative_to(ROOT)):sha256(p) for p in source},
        declared_before_new_outcomes=True,development_not_independent_validation=True,no_new_fits=True,
        unchanged_execution=True,source_release_sha256=sha256(S/'delivery_release.json'),
        comparisons=24,report_all=True,target_sharpe=1.5,selection_on_previously_observed_data=True))
    if register_only:return
    binding.setup();physical.predictions_for=predictions;physical.portfolio_weights=weights
    idx=json.loads((B/'return_index.json').read_text());RID={s:i for i,s in enumerate(idx['ids'])};RDAY={s:i for i,s in enumerate(idx['dates'])}
    RET=np.load(B/'returns.npy',mmap_mode='r');MRET=np.load(B/'market_returns.npy',mmap_mode='r');CAL=json.loads((B/'calibration.json').read_text())
    f=pd.read_parquet(S/'market.parquet',columns=['trade_date','security_id','close','qfq_status'],filters=[('clock','=','close')])
    RAW={(pd.Timestamp(r.trade_date).date(),r.security_id):(r.close,r.qfq_status) for r in f.itertuples()};del f
    result=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        pending={pool.submit(one,s):s for s in specs()}
        for future in as_completed(pending):
            row=future.result();result.append(row);pd.DataFrame(result).to_csv(B/'progress.csv',index=False)
            print('AUDITED',len(result),'/',len(pending),row['label'],row['variant'],'Sharpe',row['sharpe'],flush=True)
    frame=pd.DataFrame(result).sort_values(['label','sharpe'],ascending=[True,False]);frame.to_csv(B/'metrics.csv',index=False)
    save(B/'accounts_acceptance.json',dict(status='PASS',checked=len(result),rows=result,plan_sha256=sha256(B/'plan.json'),development_period=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=12);p.add_argument('--register-only',action='store_true');a=p.parse_args();main(a.workers,a.register_only)
