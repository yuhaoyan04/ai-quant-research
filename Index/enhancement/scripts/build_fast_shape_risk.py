"""Fixed fast risk feedback from strictly previous unscaled source books, pre-2025 only.

--prepare seals the protocol; --run generates daily proxy labels and fixed HL20/60
coefficients before any forward diagnostics. No new account is simulated here.
"""
import argparse
import gc
import hashlib
import json
import pickle
from pathlib import Path
import shutil
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
NAME='csi1000-fast-shape-risk-scales-20261211-v1'
PUB=ROOT/'analysis'/NAME
OUT=ROOT/'data'/NAME
SLOW=ROOT/'analysis/csi1000-shape-risk-scales-20261211-v1'
BOOKS=ROOT/'data/csi1000-shape-risk-scales-20261211-v1/reference_books.parquet'
RISK=ROOT/'data/fresh-adjusted-risk-20261210-v5/risk_contexts.pkl'
PANEL=ROOT/'data/causal-adjusted-quotes-20261210-v1'
PARENT=ROOT/'analysis/csi1000-shape-risk-portfolios-20261211-v1'
SLOW_PIN='a4d0ad2d8f1613988b73229d3780392d8b6d5de4c19d4180e9ea58c68fa26efd'
SOURCE_PIN='444b7e0abc411b93eb596b20eee35a7cab4abad015a92fce4aec29074cbb2f77'
RISK_PIN='70a6bd240910c72f89efb911a932225582818ba88f998c2aab077a7cd29535cc'
PARENT_PIN='439485e777543e0520b11dad708ff1b56c333b6b74b27fe6b54a2d9d0eb21264'
ARMS=['hgb_cardinal','hgb_blend_cubic']
HALVES=[20,60]
PROTOCOL=dict(protocol='csi1000_fast_shape_risk_v1',scope='Prespecified daily fast risk-level feedback for two fixed alpha shapes; no new portfolio simulation',
    unscaled_source_manifest_sha256=SOURCE_PIN,slow_calibration_manifest_sha256=SLOW_PIN,parent_scaled_strategy_manifest_sha256=PARENT_PIN,
    source_arms=ARMS,half_lives=HALVES,lookback_exchange_label_days=252,minimum_available_labels=60,
    daily_book='For label_day d use the most recent original UNSCALED December 11 source decision tau strictly BEFORE d, with fixed a_tau=target-benchmark and raw v5 Sigma_tau. Never bind d to a new same-day source anchor. No earlier book means unavailable daily label, retained.',
    units='z_d=a_tau dot daily frozen reference proxy returns; Vf_d=a_tau Sigma_tau a_tau, raw DAILY variance. Neither slow-scaled nor fast-scaled covariance enters Vf.',
    quote_policy='Same explicit slow proxy: only an absent source row receives zero return as unverified valuation continuation, with unknown exposure retained. Existing invalid/nonfinite/<=-1 return or missing availability is unavailable, never filled zero. Finite late source rows delay known.',
    label_clock='known_d=max(next development exchange session after d, every adopted quote available_date). No next session, invalid existing row, missing availability, known beyond 2024 or no source book => unavailable/right-censored, retained.',
    training_clock='At decision t take the last 252 exchange calendar label days strictly before risk_date_t: calendar[max(0,index(risk_date)-252):index(risk_date)]. Then retain available labels with known_d<t. Do not backfill unavailable days with observations before this fixed left boundary.',
    age='age_d=index(risk_date)-1-index(label_day); decay follows original label trading day, not receipt rank/time. An overall common age offset cancels on normalization.',
    weights='w_d proportional 2**(-age_d/half_life), normalized over available labels of the SAME source arm only.',
    variance='mean_w=sum(w*z); vReal=sum(w*(z-mean_w)**2)/(1-sum(w**2)); vPred=sum(w*Vf); rho=vReal/vPred. Finite-weight correction only, not evidence of independent observations.',
    n_eff='1/sum(w**2), reported only as a weight concentration diagnostic; minimum eligibility uses actual available label count n>=60, not n_eff.',
    effective_scale='effective_k=max(original slow_k_t,rho) if n>=60 and positive finite vReal/vPred/rho is estimable; otherwise effective_k=slow_k_t. No upper clip, no risk reduction below slow, no parameter search.',
    slow_parser='Read pinned original slow risk_scale.csv with pandas default float parser, matching parent runner. Preserve slow_k full repr in new scales.csv; downstream reads new table with round_trip. Slow coefficients are never recomputed.',
    variants=['hgb_cardinal_fast20','hgb_cardinal_fast60','hgb_blend_cubic_fast20','hgb_blend_cubic_fast60'],
    application='effective_k is ABSOLUTE relative to raw v5 Sigma. Runner root*=sqrt(effective_k), d*=effective_k exactly once; beta/industry/alpha/quote volatility/cost forecasts remain fixed. k=1 preserves original arrays.',
    forward_diagnostic='After all coefficients are serialized and hash-frozen, pair original slow NEXT20 reference-window Vf/Vr with raw, slow, fast20 and fast60 predictions at the SAME source decision. Report both books, full 2020–2024/common 2021–2024/every year, QLIKE=Vr/pred-log(Vr/pred)-1 and forecastsum/realizedsum; identical 253 available windows and four right-censored rows retained per source. No diagnostic feeds back into k or parameter choice.',
    reference_limitation='Daily labels stitch previous frozen source books, not newly reoptimized accounts. These and slow NEXT20 labels share an absent-row valuation proxy. No claim of economic-risk/exit/redemption repair or dynamic-account forecast guarantee; overlapping labels/windows are not independent samples.',
    quote_return_years=list(range(2020,2025)),calendar_years=list(range(2019,2025)),holdout_accessed=False,reserved_partitions_opened=0,models_retrained=0,strategies_replayed=0)


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def write(p,obj):
    with Path(p).open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')


def prior_source(source_days,label_day):
    position=np.searchsorted(np.asarray(source_days,dtype='U10'),label_day,side='left')-1
    return str(source_days[position]) if position>=0 else ''


def daily_proxy(ret,present,available,a,next_known,observed=None):
    ret=np.asarray(ret,dtype=float);present=np.asarray(present,dtype=bool);available=np.asarray(available,dtype='U10');a=np.asarray(a,dtype=float)
    absent=~present;invalid=present&(~np.isfinite(ret)|(ret<=-1));adopted=present&~invalid;missing_availability=adopted&(available=='')
    r=ret.copy();r[absent]=0.;z=float(a@r) if not invalid.any() else np.nan
    maxquote=max(available[adopted].tolist(),default='');known=max(next_known,maxquote) if next_known else ''
    usable=bool(next_known and known<='2024-12-31' and not invalid.any() and not missing_availability.any() and np.isfinite(z))
    unknown_abs=float(np.abs(a[absent]).sum());gross=float(np.abs(a).sum());obs=np.zeros(len(a),dtype=bool) if observed is None else np.asarray(observed,dtype=bool)&present
    reasons=[]
    if not next_known:reasons.append('right_censored_no_next_development_session')
    if absent.any():reasons.append('absent_row_valuation_carry_unknown_economic_return')
    if invalid.any():reasons.append('invalid_existing_row_reference')
    if missing_availability.any():reasons.append('missing_existing_row_availability')
    if known>'2024-12-31':reasons.append('known_after_development')
    return dict(z_proxy=z,label_known_date=known,maximum_adopted_quote_available_date=maxquote,proxy_available=usable,strict_available=bool(usable and not absent.any()),nonzero_legs=len(a),active_abs_weight=gross,unknown_legs=int(absent.sum()),unknown_abs_weight=unknown_abs,unknown_signed_weight=float(a[absent].sum()),invalid_existing_row_legs=int(invalid.sum()),missing_availability_legs=int(missing_availability.sum()),finite_reference_legs=int(adopted.sum()),observed_trade_legs=int(obs.sum()),observed_abs_exposure_coverage=float(np.abs(a[adopted]).sum()/gross) if gross else 1.,missing_reason=';'.join(reasons) if reasons else 'none')


def estimate_fast(labels,calendar,day,risk_date,arm,half_life,slow_k):
    if half_life not in HALVES:raise ValueError('Only prespecified half-lives')
    rp=calendar.get_loc(risk_date);left=max(0,rp-252);candidates=calendar[left:rp];positions={d:i for i,d in enumerate(calendar)}
    q=labels.loc[labels.source_arm.eq(arm)&labels.label_day.isin(candidates)&labels.proxy_available&labels.label_known_date.ne('')&labels.label_known_date.lt(day)]
    n=len(q);mu=vr=vp=rho=np.nan;eff=0.;sq=0.;fast_available=False
    if n:
        ages=np.array([rp-1-positions[d] for d in q.label_day],dtype=float);weights=np.exp2(-ages/half_life);weights/=weights.sum();sq=float(weights@weights);eff=1/sq
        z=q.z_proxy.to_numpy();vf=q.raw_forecast_variance.to_numpy();mu=float(weights@z);vp=float(weights@vf)
        if 1-sq>0:vr=float(weights@((z-mu)**2)/(1-sq))
        if n>=60 and np.isfinite(vr) and vr>0 and np.isfinite(vp) and vp>0:
            rho=vr/vp;fast_available=bool(np.isfinite(rho) and rho>0)
    effective=max(float(slow_k),float(rho)) if fast_available else float(slow_k)
    return dict(trade_date=day,source_arm=arm,half_life=half_life,variant=arm+'_fast'+str(half_life),risk_date=risk_date,slow_k=float(slow_k),fast_ratio=rho,effective_k=effective,n=n,n_eff=eff,sum_w_squared=sq,weighted_mean_z=mu,v_real=vr,v_pred=vp,warmup=n<60,fast_available=fast_available,floor_active=bool(not fast_available or rho<=slow_k),
        candidate_label_start=str(candidates[0]) if len(candidates) else '',candidate_label_end=str(candidates[-1]) if len(candidates) else '',last_label_day=str(q.label_day.max()) if n else '',last_known_date=str(q.label_known_date.max()) if n else '',first_used_label_day=str(q.label_day.min()) if n else '',used_labels_with_unknown_legs=int(q.unknown_legs.gt(0).sum()))


def scale_arrays(root,d,k):
    if not np.isfinite(k) or k<=0:raise ValueError('Positive finite k required')
    return (root,d) if k==1. else (root*np.sqrt(k),d*k)


def prepare():
    if PUB.exists() or OUT.exists():raise FileExistsError('No overwrite')
    PUB.mkdir(parents=True);OUT.mkdir(parents=True);write(PUB/'protocol.json',PROTOCOL)
    print('PROTOCOL '+digest(PUB/'protocol.json'),flush=True)


def forward_diagnostics(reference,slow,scales):
    f=reference.loc[reference.source_arm.isin(ARMS)].copy();lookup=scales.set_index(['trade_date','source_arm','half_life']);old=slow.set_index(['trade_date','source_arm'])
    for model in ['raw','slow','fast20','fast60']:
        ks=[]
        for r in f.itertuples(index=False):
            ks.append(1. if model=='raw' else float(old.loc[(r.source_decision_date,r.source_arm),'k']) if model=='slow' else float(lookup.loc[(r.source_decision_date,r.source_arm,int(model[4:])),'effective_k']))
        f['k_'+model]=ks;f['forecast_'+model]=f.forecast_variance*f['k_'+model]
        ratio=f.realized_variance_proxy/f['forecast_'+model];f['qlike_'+model]=(ratio-np.log(ratio)-1).where(f.proxy_available)
    rows=[]
    for arm,g in f.groupby('source_arm'):
        for period in ['2020-2024','2021-2024']+[str(y) for y in range(2020,2025)]:
            sample=g if period=='2020-2024' else g.loc[g.source_decision_date.ge('2021-01-01')] if period=='2021-2024' else g.loc[g.source_decision_date.str.startswith(period)]
            q=sample.loc[sample.proxy_available&sample.realized_variance_proxy.gt(0)]
            for model in ['raw','slow','fast20','fast60']:
                vf=float(q['forecast_'+model].sum());vr=float(q.realized_variance_proxy.sum())
                rows.append(dict(source_arm=arm,period=period,model=model,reference_windows=len(sample),paired_available_windows=len(q),right_censored_or_unavailable=len(sample)-len(q),forecast_sum=vf,realized_sum=vr,sumratio=vf/vr if vr else np.nan,mean_normalized_qlike=float(q['qlike_'+model].mean()) if len(q) else np.nan))
    return f,pd.DataFrame(rows)


def load_data():
    assert digest(SLOW/'manifest.json')==SLOW_PIN and digest(PARENT/'manifest.json')==PARENT_PIN
    m=json.loads((SLOW/'manifest.json').read_text());assert m['source_pins']['source_manifest_sha256']==SOURCE_PIN and m['source_pins']['risk_payload_sha256']==RISK_PIN
    assert digest(BOOKS)==m['private_files_sha256']['reference_books.parquet'] and digest(RISK)==RISK_PIN
    for n in ['risk_scale.csv','reference_windows.csv','calendar_2019_2024.csv']:assert digest(SLOW/n)==m['files_sha256'][n]
    # Default parser deliberately matches the already replayed parent account.
    slow=pd.read_csv(SLOW/'risk_scale.csv');ref=pd.read_csv(SLOW/'reference_windows.csv')
    ref['label_available_date']=ref.label_available_date.fillna('');ref['label_end']=ref.label_end.fillna('')
    books=pd.read_parquet(BOOKS);books=books.loc[books.source_arm.isin(ARMS)].reset_index(drop=True)
    with RISK.open('rb') as f:contexts=pickle.load(f)
    ids=pd.Index(sorted(books.security_id.unique()));cache={}
    for (day,arm),g in books.groupby(['source_decision_date','source_arm'],sort=True):
        g=g.loc[g.active_weight.ne(0)];a=g.active_weight.to_numpy();ctx=contexts[day];ri=pd.Index(ctx['ids']).get_indexer(g.security_id);assert (ri>=0).all()
        vf=float(np.square(ctx['root'][:,ri]@a).sum()+ctx['d'][ri]@a**2)
        previous=ref.loc[ref.source_decision_date.eq(day)&ref.source_arm.eq(arm)].iloc[0]
        np.testing.assert_allclose(vf,previous.forecast_variance,rtol=1e-12,atol=1e-20)
        cache[(day,arm)]=(a,ids.get_indexer(g.security_id),vf,str(ctx['risk_date'])[:10])
    del contexts;gc.collect()
    calendar=pd.Index(pd.read_csv(SLOW/'calendar_2019_2024.csv',dtype=str).trade_date);assert calendar.is_unique and calendar.max()<='2024-12-31'
    qm=json.loads((PANEL/'manifest.json').read_text());assert digest(PANEL/'manifest.json')==m['source_pins']['panel_manifest_sha256'];byyear={x['year']:x for x in qm['years']};tabs=[];pins={}
    for year in range(2020,2025):
        path=PANEL/f'year={year}/data.parquet';pins[str(year)]=digest(path);assert pins[str(year)]==byyear[year]['sha256']
        q=pd.read_parquet(path,columns=['security_id','trade_date','reference_proxy_return','available_date','observed_trade'],filters=[('security_id','in',list(ids))]);q.trade_date=q.trade_date.dt.strftime('%Y-%m-%d');q.available_date=q.available_date.dt.strftime('%Y-%m-%d');assert q.trade_date.str.startswith(str(year)).all();tabs.append(q)
    q=pd.concat(tabs,ignore_index=True);del tabs
    returns=q.pivot(index='trade_date',columns='security_id',values='reference_proxy_return').reindex(index=calendar,columns=ids).to_numpy(dtype=float)
    available=q.pivot(index='trade_date',columns='security_id',values='available_date').reindex(index=calendar,columns=ids).fillna('').to_numpy(dtype='U10')
    present=q.assign(present=True).pivot(index='trade_date',columns='security_id',values='present').reindex(index=calendar,columns=ids).eq(True).to_numpy()
    observed=q.pivot(index='trade_date',columns='security_id',values='observed_trade').reindex(index=calendar,columns=ids).eq(True).to_numpy()
    del q;gc.collect()
    return m,slow,ref,books,cache,calendar,returns,available,present,observed,pins


def build():
    assert json.loads((PUB/'protocol.json').read_text())==PROTOCOL and sorted(x.name for x in PUB.iterdir())==['protocol.json'] and not list(OUT.iterdir())
    m,slow,reference,books,cache,calendar,returns,available,present,observed,quote_pins=load_data();rows=[]
    for arm in ARMS:
        source_days=sorted(books.loc[books.source_arm.eq(arm),'source_decision_date'].unique())
        for day in calendar[calendar>='2020-01-01']:
            idx=calendar.get_loc(day);next_known=str(calendar[idx+1]) if idx+1<len(calendar) else '';tau=prior_source(source_days,day)
            if tau:
                a,cols,vf,rd=cache[(tau,arm)];record=daily_proxy(returns[idx,cols],present[idx,cols],available[idx,cols],a,next_known,observed[idx,cols])
            else:
                vf=np.nan;rd='';record=dict(z_proxy=np.nan,label_known_date='',maximum_adopted_quote_available_date='',proxy_available=False,strict_available=False,nonzero_legs=0,active_abs_weight=0.,unknown_legs=0,unknown_abs_weight=0.,unknown_signed_weight=0.,invalid_existing_row_legs=0,missing_availability_legs=0,finite_reference_legs=0,observed_trade_legs=0,observed_abs_exposure_coverage=0.,missing_reason='no_strictly_earlier_source_book')
            rows.append(dict(label_day=str(day),source_arm=arm,source_decision_date=tau,source_risk_date=rd,calendar_next_known=next_known,raw_forecast_variance=vf,**record))
    labels=pd.DataFrame(rows);daily_count=len(calendar[calendar>='2020-01-01']);assert len(labels)==2*daily_count
    scales=[]
    for day in sorted(books.source_decision_date.unique()):
        risk_date=str(calendar[calendar.get_loc(day)-1])
        for arm in ARMS:
            s=slow.loc[slow.trade_date.eq(day)&slow.source_arm.eq(arm)];assert len(s)==1 and s.risk_date.iat[0]==risk_date
            for hl in HALVES:scales.append(estimate_fast(labels,calendar,day,risk_date,arm,hl,float(s.k.iat[0])))
    scale=pd.DataFrame(scales);assert len(scale)==1028
    labels.to_csv(PUB/'source_daily_proxy.csv',index=False);scale.to_csv(PUB/'scales.csv',index=False)
    locked=digest(PUB/'scales.csv')
    # All coefficients are now fixed. Forward labels only diagnose these already sealed coefficients.
    forward,summary=forward_diagnostics(reference,slow,scale);forward.to_csv(PUB/'forward_forecasts.csv',index=False);summary.to_csv(PUB/'forward_summary.csv',index=False);assert digest(PUB/'scales.csv')==locked
    books.to_parquet(OUT/'reference_books.parquet',index=False,compression='zstd')
    for file,target in [('risk_scale.csv','slow_scales.csv'),('reference_windows.csv','slow_reference_windows.csv'),('calendar_2019_2024.csv','calendar_2019_2024.csv'),('manifest.json','slow_manifest.json')]:shutil.copyfile(SLOW/file,PUB/target)
    shutil.copyfile(PARENT/'manifest.json',PUB/'parent_strategy_manifest.json');shutil.copyfile(SLOW/'source_portfolios_manifest.json',PUB/'unscaled_source_manifest.json');shutil.copyfile(SLOW/'shape_validation_manifest.json',PUB/'shape_validation_manifest.json')
    rows=[]
    for variant,g in scale.groupby('variant'):
        rows.append(dict(variant=variant,source_arm=g.source_arm.iat[0],half_life=int(g.half_life.iat[0]),decisions=len(g),fast_available_decisions=int(g.fast_available.sum()),fallback_decisions=int((~g.fast_available).sum()),floor_active_decisions=int(g.floor_active.sum()),first_fast_available=g.loc[g.fast_available,'trade_date'].min(),minimum_effective_k=float(g.effective_k.min()),maximum_effective_k=float(g.effective_k.max()),mean_effective_k=float(g.effective_k.mean()),maximum_fast_ratio=float(g.fast_ratio.max()),maximum_n=int(g.n.max()),maximum_n_eff=float(g.n_eff.max())))
    pd.DataFrame(rows).to_csv(PUB/'scale_summary.csv',index=False)
    pins=dict(unscaled_source_manifest_sha256=SOURCE_PIN,slow_manifest_sha256=SLOW_PIN,parent_strategy_manifest_sha256=PARENT_PIN,base_risk_payload_sha256=RISK_PIN,original_reference_books_sha256=digest(BOOKS),new_reference_books_sha256=digest(OUT/'reference_books.parquet'),panel_manifest_sha256=m['source_pins']['panel_manifest_sha256'],quote_partitions_sha256=quote_pins,source_shape_validation_manifest_sha256=m['source_pins']['shape_validation_manifest_sha256'])
    write(PUB/'input_pins.json',pins)
    from check_fast_shape_risk import issue_receipt
    issue_receipt(PUB)
    write(PUB/'manifest.json',dict(protocol=PROTOCOL['protocol'],passed=True,holdout_accessed=False,source_pins=pins,scales_sha256=locked,code_sha256=digest(Path(__file__)),checker_sha256=digest(ROOT/'scripts/check_fast_shape_risk.py'),test_source_sha256=digest(ROOT/'tests/test_fast_shape_risk.py'),private_files_sha256={'reference_books.parquet':digest(OUT/'reference_books.parquet')},private_interfaces={'reference_books':{'path':'data/'+NAME+'/reference_books.parquet','sha256':digest(OUT/'reference_books.parquet')}},files_sha256={p.name:digest(p) for p in sorted(PUB.iterdir()) if p.is_file()}))
    print('READY '+digest(PUB/'manifest.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--prepare',action='store_true');g.add_argument('--run',action='store_true');a=p.parse_args();prepare() if a.prepare else build()
