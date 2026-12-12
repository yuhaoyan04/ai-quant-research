"""Two predeclared long-only accounts; no outcome-driven strategy changes."""
import json,multiprocessing,re,shutil
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import joblib,numpy as np,pandas as pd,yaml
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from quant_research.holdout_authorization import evaluation_scope,validate_frozen_forecast
from quant_research.strategy_iteration_v83 import symmetric
from quant_research.convex_risk_weights import risk_weights
from quant_research.actual_inventory_cost import reference_quantity
from quant_research.close1d_baselines import daily_slices
from quant_research.listing_status import read_listing_notices,restrictions_at
from build_entitlement_registry_v56 import load_registry
from build_rights_registry_v56 import load_rights
from authorized_share_exchanges_v66 import load_exchanges
from quant_research.short_entitlements import BorrowableExchange
from build_factors_v82 import save
import replay_final_evaluation_engine_v88 as physical
import strategy_signals_v63 as risk

B=ROOT/'data/processed/a_share_final_evaluation_v88'
OLD=ROOT/'data/processed/a_share_final_holdout_v66'
CONFIG=ROOT/'config/final_evaluation_v88.yaml'
C={};PRED={};SPEC=None;DIAGNOSTICS=[]


def predict():
    m=json.loads((B/'inputs/manifest.json').read_text());keys=pd.read_parquet(B/'inputs/keys.parquet');dates=keys.trade_date.to_numpy('datetime64[ns]')
    x=np.load(B/'inputs/rank.npy',mmap_mode='r');require(x.shape==(len(keys),279),'Invalid X shape')
    dest=B/'predictions';dest.mkdir(exist_ok=True)
    for label in ['close5d','open5d']:
        r=json.loads((B/'fits'/label/'receipt.json').read_text());require(r['protocol_sha256']==sha256(CONFIG),'Fit protocol changed')
        modelpath=B/'fits'/label/'model.joblib';require(sha256(modelpath)==r['files']['model.joblib'],'Frozen model changed')
        model=joblib.load(modelpath);p=np.empty(len(x),dtype='float32')
        for start in range(0,len(x),100000):p[start:start+100000]=model.predict(x[start:start+100000])
        require(np.isfinite(p).all(),'Invalid reserved predictions');np.save(dest/f'{label}.npy',p)
        record=dict(label=label,holdout_accessed=True,training_cutoff_exclusive=r['training_cutoff_exclusive'],
            last_label_known=r['last_label_known'],evaluation_authorization_sha256=sha256(CONFIG),
            model_receipt_sha256=sha256(B/'fits'/label/'receipt.json'),input_manifest_sha256=sha256(B/'inputs/manifest.json'),
            predictions_sha256=sha256(dest/f'{label}.npy'),source_sha256=sha256(__file__),dtype='float32 as in research, rank arithmetic float64')
        validate_frozen_forecast(dates,record,evaluation_scope(CONFIG,str(keys.trade_date.min()),str(keys.trade_date.max())))
        save(dest/f'{label}.json',record)
    save(B/'prediction_acceptance.json',dict(status='PASS',models=2,source_sha256=sha256(__file__),holdout_accessed=True,rows=len(x)))


def predictions(spec):
    out={};label=spec['label'];p=PRED[label]
    for day,sl in physical.CTX['slices'].items():
        f=risk.features(day);col=lambda n:f['rank'][:,f['names'].index(n)]
        q=np.mean([col(n) for n in ['earnings_yield_ttm','book_to_price_mrq','sales_yield_ttm','roe_proxy','net_cashflow_to_earnings_proxy']],axis=0)
        v=np.mean([col(n) for n in ['volatility_60d','downside_volatility_60d','market_residual_vol_60d']],axis=0)
        score=.2*symmetric(np.asarray(p[sl],float))+.25*q-.25*v-.30*col('market_beta_60d')
        names=C['keys'].security_id.iloc[sl].to_numpy();order=np.lexsort((names,-score));out[day]=list(zip(names[order],score[order]))
    return out


def weights(selected,scores,rows,kind,direction,old_target,budget,*,decision):
    if not selected:return np.array([])
    require(kind=='minvar_turnover' and direction==1,'Unregistered portfolio')
    day=rows[selected[0]].trade_date;signal=physical.CTX['previous'][day]
    require(pd.Timestamp('2025-01-01').date()<=signal<day<pd.Timestamp('2026-11-26').date(),'Invalid risk clock')
    f=risk.features(signal);ix=[f['index'][s] for s in selected]
    beta=f['raw'][ix,f['names'].index('market_beta_60d')];res=f['raw'][ix,f['names'].index('market_residual_vol_60d')]
    q=[reference_quantity(s,old_target,decision,'old_target') for s in selected]
    prior=[quantity*rows[s].decision_quote/max(1,budget) for s,quantity in zip(selected,q)]
    w,info=risk_weights([scores[s] for s in selected],beta,res,risk.market_sigma(signal),prior,turnover_cost=.0015,beta_cap=.65,name_cap=.03)
    DIAGNOSTICS.append(dict(execution_date=day,feature_date=signal,**info));return w


def setup():
    evaluation_scope(CONFIG,'2025-01-02','2026-11-25');m=json.loads((B/'inputs/manifest.json').read_text());keys=pd.read_parquet(B/'inputs/keys.parquet')
    rank=np.load(B/'inputs/rank.npy',mmap_mode='r');C.update(keys=keys,names=m['risk_columns'],x=dict(raw=np.load(B/'inputs/raw61.npy',mmap_mode='r'),rank=rank[:,:61]))
    for label in ['close5d','open5d']:PRED[label]=np.load(B/f'predictions/{label}.npy',mmap_mode='r')
    frame=pd.read_parquet(B/'market.parquet')
    for col in ['trade_date','first_trade_date','available_date']:frame[col]=pd.to_datetime(frame[col]).dt.date
    fields=['security_id','instrument_id','trade_date','pre_close','open','close','is_st','first_trade_date','qfq_status','qfq_history_multiplier',
        'decision_quote','low','high','shares','amount','quote_valid','trades_valid','prefix_zero','sigma','adv']
    markets={clock:{d:{r.security_id:r for r in g[fields].itertuples(index=False)} for d,g in f.groupby('trade_date',sort=True)} for clock,f in frame.groupby('clock')}
    days=sorted(markets['close']);require(str(days[0])=='2025-01-02' and str(days[-1])=='2026-11-25' and len(days)==459,'Unexpected data extent')
    calendar=pd.read_parquet(ROOT/'data/a_share_full/calendar.parquet');cal=sorted(pd.to_datetime(calendar.loc[calendar.is_open.astype(str).eq('1'),'cal_date']).dt.date)
    require(days==[d for d in cal if days[0]<=d<=days[-1]],'Missing evaluation session')
    notices=read_listing_notices(OLD/'sources/notices/listing_notices.csv',days[-1])
    close=frame.loc[frame.clock.eq('close')];approved={d:set(g.security_id) for d,g in close.loc[close.qfq_status.eq('linked')&close.qfq_history_multiplier.sub(1).abs().gt(1e-10)].groupby('trade_date')}
    slices={pd.Timestamp(keys.trade_date.iloc[s.start]).date():s for s in daily_slices(keys.trade_date.to_numpy())}
    physical.CTX.clear();physical.CTX.update(markets=markets,days=days,restrictions={d:restrictions_at(notices,d) for d in days},approved=approved,
        official_open={(r.trade_date,r.security_id):float(r.open) for r in close.itertuples() if np.isfinite(r.open) and r.open>0},
        ordinals={d:i for i,d in enumerate(cal)},slices=slices,previous=dict(zip(days[1:],days[:-1])))
    dest=B/'physical';inputs=dest/'inputs';inputs.mkdir(parents=True,exist_ok=True)
    old_snapshot=Path(json.loads((OLD/'active_snapshot.json').read_text())['path'])
    old_contract=json.loads((OLD/'delivery_release.json').read_text())['files']
    for name in ['distributions_working.parquet','rights_working.parquet','restructuring_reviews.parquet','calendar_review_queue.csv','share_exchanges.json','closure_notices.csv']:
        source=old_snapshot/'inputs'/name;target=inputs/name
        require(sha256(source)==old_contract[str(source.relative_to(ROOT))],'Original registry contract changed')
        if not target.exists():shutil.copyfile(source,target)
        require(sha256(source)==sha256(target),'Registry copy differs')
    distributions=load_registry(inputs/'distributions_working.parquet');rights=load_rights(inputs/'rights_working.parquet');by_ex=defaultdict(list)
    for e in distributions:by_ex[e.ex_date].append(e)
    exchanges=tuple(BorrowableExchange(**e.__dict__) for e in load_exchanges(inputs/'share_exchanges.json'))
    zero=pd.read_parquet(inputs/'restructuring_reviews.parquet');zero_keys=set(zip(pd.to_datetime(zero.ex_date).dt.date,zero.security_id))
    pending_R=defaultdict(set)
    for r in pd.read_csv(inputs/'calendar_review_queue.csv').itertuples():
        if r.reason=='restructuring_requires_actual_original_holder_allocation' and r.cash_component_present==False and ((zero.instrument_id.eq(r.code))&(zero.ex_date.eq(r.ex_date))).any():continue
        for d in re.findall(r'\d{4}-\d{2}-\d{2}',str(r.record_dates)):pending_R[pd.Timestamp(d).date()].add(r.code)
    expected={}
    for r in pd.read_parquet(OLD/'daily_final/dated_action_proofs.parquet').itertuples():expected[pd.Timestamp(r.trade_date).date(),r.instrument_id]={pd.Timestamp(x).date() for x in r.effective_dates.split(',')}
    physical.CTX.update(physical_distributions=distributions,physical_rights=rights,physical_by_ex=by_ex,physical_zero=zero_keys,physical_pending_R=pending_R,
        physical_expected_dates=expected,physical_proved_dates={(e.ex_date,e.security_id) for e in distributions}|{(e.ex_date,e.security_id) for e in rights}|zero_keys,
        rights_ex_references={(e.ex_date,e.security_id):float(markets['close'][e.ex_date][e.security_id].pre_close) for e in rights},
        share_exchanges=exchanges,exchange_references={(e.ex_date,e.target_id):float(markets['close'][e.ex_date][e.target_id].pre_close) for e in exchanges})
    risk.context=lambda:C;risk.DAY_CACHE.clear()
    bm=pd.read_parquet(ROOT/'data/a_share_full/benchmark_indices.parquet',filters=[('instrument_id','=','sh.000300'),('trade_date','>=','2024-01-01'),('trade_date','<=','2026-11-25')]).sort_values('trade_date')
    sigma=(bm.close/bm.pre_close-1).rolling(60,min_periods=60).std();risk.MARKET_SIGMA={pd.Timestamp(d).date():float(v) for d,v in zip(bm.trade_date,sigma) if np.isfinite(v)}
    from replay_strategy_v63 import observed_bar,band
    physical.observed_bar=observed_bar;physical.band=band;physical.predictions_for=predictions;physical.portfolio_weights=weights;physical.P=dest;physical.BASE=B
    paths=[*inputs.iterdir(),B/'market.parquet',B/'inputs/manifest.json',B/'inputs/keys.parquet',B/'inputs/raw61.npy',B/'inputs/rank.npy',
        CONFIG,ROOT/'config/final_evaluation_fees_v88.yaml',B/'preregistration.json',B/'execution_adaptation.json']
    paths += list((B/'predictions').iterdir())+[B/'fits'/l/'receipt.json' for l in ['close5d','open5d']]
    paths += [OLD/'daily_final/dated_action_proofs.parquet',OLD/'daily_final/manifest.json',OLD/'windows/manifest.json',
        OLD/'sources/notices/listing_notices.csv',OLD/'delivery_release.json',old_snapshot/'snapshot.json',
        ROOT/'data/a_share_full/calendar.parquet',ROOT/'data/a_share_full/benchmark_indices.parquet']
    freeze_plan(dest/'snapshot.json',dict(inputs={str(p.relative_to(ROOT)):sha256(p) for p in paths if p.is_file()},
        implementation={str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),Path(physical.__file__),ROOT/'scripts/contract_short_account_v63.py',ROOT/'src/quant_research/convex_risk_weights.py']},
        protocol_sha256=sha256(CONFIG),holdout_accessed=True,model_selection_enabled=False))
    print('Authorized current-strategy ledger ready',len(days),'sessions',flush=True)


def one(spec):
    global SPEC
    SPEC=spec;DIAGNOSTICS.clear();result=physical.attempt(spec)
    require(result['status']=='REPLAY_COMPLETE_PENDING_INDEPENDENT_AUDIT','Retained failed account '+str(result))
    folder=physical.P/'accounts'/spec['id'];r=json.loads((folder/'receipt.json').read_text())
    pd.DataFrame(DIAGNOSTICS).to_parquet(folder/'portfolio_diagnostics.parquet',index=False)
    r['files']['portfolio_diagnostics.parquet']=sha256(folder/'portfolio_diagnostics.parquet');save(folder/'receipt.json',r)
    from audit_final_evaluation_v88 import audit
    return audit(spec,folder)


def main():
    require(__debug__,'Unsealed physical replay requires assertions')
    for stage in ['preparation','fit']:require(json.loads((B/f'{stage}_acceptance.json').read_text())['status']=='PASS','Missing '+stage)
    files={str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),Path(physical.__file__),ROOT/'scripts/audit_final_evaluation_v88.py',CONFIG,ROOT/'config/final_evaluation_fees_v88.yaml']}
    cfg=yaml.safe_load(CONFIG.read_text());base=cfg['portfolio']
    specs=[dict(base,id='final88__'+label,label=label,direction='long',weights='minvar_turnover',signal='defensive_lowbeta',kind='frozen_final',
        model='catboost',x='rank',y='median',cut='2025-01-01',start='2025-01-01',participation=.05,impact_coefficient=.5,opening_basis='official',borrow_rate=0,short_pool='liquid') for label in ['close5d','open5d']]
    freeze_plan(B/'execution_plan.json',dict(specs=specs,implementation=files,preregistration_sha256=sha256(B/'preregistration.json'),
        no_recipe_changes_after_results=True,primary='close5d',secondary='open5d',holdout_accessed=True))
    predict();setup()
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('fork')) as pool:rows=[f.result() for f in as_completed([pool.submit(one,s) for s in specs])]
    save(B/'accounts_acceptance.json',dict(status='PASS',checked=2,rows=rows,holdout_accessed=True,source_sha256=sha256(__file__)))


if __name__=='__main__':main()
