"""Prespecified per-shape mature risk scales on frozen full-book valuation proxies.

Only 2019–2024 quote partitions are read (2019 date calendar only). No new portfolio
is optimized here. --prepare freezes the protocol; --run creates an immutable bundle.
Public arithmetic verification is the independent check_shape_risk_scales.py.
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
NAME='csi1000-shape-risk-scales-20261211-v1'
PUB=ROOT/'analysis'/NAME
OUT=ROOT/'data'/NAME
SOURCE_PUB=ROOT/'analysis/csi1000-alpha-shape-portfolios-20261211-v1'
SOURCE=ROOT/'data/csi1000-alpha-shape-portfolios-20261211-v1'
PANEL=ROOT/'data/causal-adjusted-quotes-20261210-v1'
RISK_PUB=ROOT/'analysis/fresh-adjusted-risk-20261210-v5'
RISK=ROOT/'data/fresh-adjusted-risk-20261210-v5/risk_contexts.pkl'
SHAPE_VALID=ROOT/'analysis/csi1000-alpha-shape-validation-20261211-v1'
INVENTORY=ROOT/'analysis/csi1000-shape-risk-scale-gap-inventory-20261211-v1'
SOURCE_PIN='444b7e0abc411b93eb596b20eee35a7cab4abad015a92fce4aec29074cbb2f77'
RISK_PIN='78a509419820f9e782db76b5749ae2b88d42012cd9b38f8e0ff96303aae4779f'
PANEL_PIN='23da6adfcc5e1d41458c0a63fe21807c4b9f6da1170d2ab52db40604c366c42d'
VALID_PIN='687e1493eec497520a1a158c18e3f6fe09598366a458eab3172fc21fedc535bb'
ARMS=['ridge_cardinal','hgb_cardinal','old_cubic','hgb_blend_cubic']
PRIOR,MINIMUM,LOOKBACK,HORIZON=26,13,364,20
PROTOCOL=dict(protocol='csi1000_shape_risk_scales_v1',scope='Signal-specific proxy risk-level calibration on frozen December 11 target books; no new portfolio returns or strategy replay',
    source_manifest_sha256=SOURCE_PIN,risk_manifest_sha256=RISK_PIN,quote_manifest_sha256=PANEL_PIN,shape_validation_manifest_sha256=VALID_PIN,
    source_arms=ARMS,book='For each source arm and source decision, fixed signed stock weights a=target_weight-benchmark_weight at prior-close sizing. Full support includes outside holdings and cash implies sum(a) may be negative. Weights are held numerically constant over each reference window; no drift/reinvestment or execution replay.',
    raw_forecast='Daily variance sum((root_v5 @ a)**2)+d_v5 @ a**2 on the entire original signed book at its source decision. No factor of 20 or 252. Cash risk zero under this model.',
    horizon_sessions=20,label_window='First exchange session strictly AFTER source_decision_date through the next 20 sessions; realized sample daily variance ddof=1 of fixed a dot reference proxy returns.',
    missing_policy='Approved explicit absent-source-row valuation carry: only when no source row exists, that leg return is 0 as the frozen daily_market valuation continuation convention. It is unknown economic return, not observed/verified suspension/dividend/exit proceeds. Do not change source quotes or remove any stock/book/strategy decision/window.',
    existing_rows='Use finite frozen reference_proxy_return, including frozen verified nontrade references. Existing row with invalid return is unavailable, never reclassified absent or filled 0. Missing availability is unavailable. Late finite quotes are used only after their actual available_date; late rows are never treated absent.',
    clock='label_available_date=max(next known development exchange session after label_end, every available_date of every adopted source row on nonzero book legs). No next session, incomplete 20-session window, missing required availability, invalid existing-row return, or availability after 2024 means unavailable/right-censored and is retained.',
    scale_training='Only SAME source_arm reference windows with source_decision_date >= trade_date minus 364 calendar days and source_decision_date < trade_date; proxy_available=True; label_available_date < trade_date AND label_end < risk_date. Equality available_date==risk_date is allowed. No other book labels enter.',
    prior_windows=26,minimum_mature_windows=13,lookback_calendar_days=364,formula='k=(26+n*sum(realized_variance_proxy)/sum(forecast_variance))/(26+n); if n<13 k=1',
    clipping=False,parameter_search=False,strict_diagnostic='Retain strict_available and compute strict-only mature n/k1 counts as a missingness diagnostic only; do not run a strict alternative strategy or select policy by performance.',
    overlap='Reference 20-session windows overlap; n is window count, not independent sample size.',
    application='Runner alone scales root*=sqrt(k), d*=k; k=1 passes original arrays. Beta style/industry/alpha/constraints and F correlation structure remain unchanged.',
    transfer_limitation='Each scalar is estimated on its own frozen original target book, then transferred to a reoptimized whole account only as a testable approximation. It calibrates the stated valuation proxy, not economic risk, dynamic account risk, exit proceeds or redemption certainty.',
    diagnostics='Public per-window forecast/proxy variance, timing, observed/unknown exposure and missing reasons; all 4x257 reference windows and all 4x257 scale decisions retained. No individual stock raw data published.',
    source_quote_years=list(range(2019,2025)),quote_return_years=list(range(2020,2025)),holdout_accessed=False,reserved_partitions_opened=0,models_retrained=0,strategies_replayed=0)

FORWARD_PROTOCOL=dict(scope='Fixed reference book forward risk-level diagnostics only, not reoptimized account quality',clock='All 1028 k values are generated and serialized before diagnostic pairing; k_t uses strictly mature earlier windows only. Pair source t raw daily forecast with k_t times that forecast and its NEXT20 proxy realized daily variance.',periods=['2020-2024','2021-2024','2020','2021','2022','2023','2024'],models=['raw','scaled'],sumratio='sum(forecast variance)/sum(realized proxy variance), identical available positive windows paired between raw and scaled',qlike='mean(Vr/pred-log(Vr/pred)-1)',overlapping_windows=True,independent_sample_count_claimed=False,parameter_search=False,labels_used_to_update_k_before_maturity=False,holdout_accessed=False)


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def write(p,value):
    with Path(p).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def window_clock(calendar,source_day):
    i=calendar.get_loc(source_day);future=calendar[i+1:i+1+HORIZON]
    end=str(future[-1]) if len(future) else ''
    j=i+HORIZON+1
    next_known=str(calendar[j]) if len(future)==HORIZON and j<len(calendar) else ''
    return future,next_known


def proxy_variance(returns,present,available,weights,next_known,observed=None):
    returns=np.asarray(returns,dtype=float);present=np.asarray(present,dtype=bool);available=np.asarray(available,dtype='U10');a=np.asarray(weights,dtype=float)
    assert returns.shape==present.shape==available.shape and returns.shape[1]==len(a)
    absent=~present;invalid=present&(~np.isfinite(returns)|(returns<=-1));adopted=present&~invalid;missing_available=adopted&(available=='')
    # Absence is the only authorized zero-return valuation proxy. Existing invalid rows remain invalid.
    proxy=returns.copy();proxy[absent]=0.
    complete=len(returns)==HORIZON and bool(next_known)
    valid_returns=not invalid.any();valid_clock=not missing_available.any()
    quote_max=max(available[adopted].tolist(),default='')
    latest=max(next_known,quote_max) if next_known else ''
    eligible_clock=complete and valid_clock and latest<='2024-12-31'
    result=float(np.var(proxy@a,ddof=1)) if len(returns)==HORIZON and valid_returns else np.nan
    positive=np.isfinite(result) and result>0
    abs_a=np.abs(a);gross=float(abs_a.sum());unknown_abs=absent@abs_a;unknown_signed=absent@a
    observed_reference=adopted;denom=len(returns)*gross
    observed_trade=np.zeros_like(present) if observed is None else np.asarray(observed,dtype=bool)&present
    reasons=[]
    if not complete:reasons.append('right_censored_calendar')
    if absent.any():reasons.append('absent_row_valuation_carry_unknown_economic_return')
    if invalid.any():reasons.append('invalid_existing_row_reference')
    if missing_available.any():reasons.append('missing_existing_row_availability')
    if latest and latest>'2024-12-31':reasons.append('known_after_development')
    if len(returns)==HORIZON and valid_returns and not positive:reasons.append('nonpositive_variance')
    return dict(realized_variance_proxy=result,proxy_available=bool(eligible_clock and valid_returns and positive),strict_available=bool(eligible_clock and valid_returns and positive and not absent.any()),label_available_date=latest,maximum_adopted_quote_available_date=quote_max,
        available_sessions=len(returns),active_abs_weight=gross,unknown_leg_days=int(absent.sum()),invalid_existing_row_leg_days=int(invalid.sum()),missing_availability_leg_days=int(missing_available.sum()),
        finite_reference_leg_days=int(observed_reference.sum()),observed_trade_leg_days=int(observed_trade.sum()),frozen_nontrade_reference_leg_days=int((observed_reference&~observed_trade).sum()),
        effective_fully_observed_days=int(observed_reference.all(axis=1).sum()),observed_abs_exposure_coverage=float((observed_reference@abs_a).sum()/denom) if denom else 1.,
        unknown_abs_weight_day_sum=float(unknown_abs.sum()),maximum_unknown_abs_weight=float(unknown_abs.max()) if len(returns) else 0.,
        unknown_signed_weight_day_sum=float(unknown_signed.sum()),maximum_abs_unknown_signed_weight=float(np.abs(unknown_signed).max()) if len(returns) else 0.,
        missing_reason=';'.join(reasons) if reasons else 'none')


def mature_scale(windows,trade_date,risk_date,arm,strict=False):
    cutoff=str((pd.Timestamp(trade_date)-pd.Timedelta(days=LOOKBACK)).date());available='strict_available' if strict else 'proxy_available'
    q=windows.loc[windows.source_arm.eq(arm)&windows.source_decision_date.ge(cutoff)&windows.source_decision_date.lt(trade_date)&windows[available]&windows.label_available_date.ne('')&windows.label_available_date.lt(trade_date)&windows.label_end.lt(risk_date)]
    n=len(q);vf=float(q.forecast_variance.sum());vr=float(q.realized_variance_proxy.sum());ratio=vr/vf if n else 1.
    k=(PRIOR+n*ratio)/(PRIOR+n) if n>=MINIMUM else 1.
    if not np.isfinite(k) or k<=0:raise ValueError('Nonpositive/nonfinite variance scale')
    return dict(trade_date=trade_date,source_arm=arm,risk_date=risk_date,k=k,n=n,train_n=n,warmup=n<MINIMUM,sumVr=vr,sumVf=vf,pooled_variance_ratio=ratio,
        last_label_end=str(q.label_end.max()) if n else '',last_available_date=str(q.label_available_date.max()) if n else '',last_source_decision_date=str(q.source_decision_date.max()) if n else '',
        training_windows_with_unknown_legs=int(q.unknown_leg_days.gt(0).sum()),training_unknown_abs_weight_day_sum=float(q.unknown_abs_weight_day_sum.sum()))


def forward_diagnostics(windows,scales):
    k=scales[['trade_date','source_arm','risk_date','k','n','warmup']].rename(columns={'trade_date':'source_decision_date','risk_date':'scale_risk_date','k':'k_at_source_decision','n':'train_n_at_source_decision','warmup':'warmup_at_source_decision'})
    f=windows.merge(k,on=['source_decision_date','source_arm'],how='left',validate='one_to_one')
    assert f.source_risk_date.eq(f.scale_risk_date).all() and f.k_at_source_decision.notna().all()
    f['scaled_forecast_variance']=f.forecast_variance*f.k_at_source_decision
    valid=f.proxy_available&np.isfinite(f.realized_variance_proxy)&f.realized_variance_proxy.gt(0)
    for model,col in [('raw','forecast_variance'),('scaled','scaled_forecast_variance')]:
        ratio=f.realized_variance_proxy/f[col]
        f['qlike_'+model]=(ratio-np.log(ratio)-1).where(valid)
    rows=[]
    for arm,g in f.groupby('source_arm'):
        for period in ['2020-2024','2021-2024']+[str(y) for y in range(2020,2025)]:
            sample=g if period=='2020-2024' else g.loc[g.source_decision_date.ge('2021-01-01')] if period=='2021-2024' else g.loc[g.source_decision_date.str.startswith(period)]
            q=sample.loc[sample.proxy_available&sample.realized_variance_proxy.gt(0)]
            for model,col in [('raw','forecast_variance'),('scaled','scaled_forecast_variance')]:
                vr=float(q.realized_variance_proxy.sum());vf=float(q[col].sum())
                rows.append(dict(source_arm=arm,period=period,model=model,reference_windows=len(sample),paired_available_windows=len(q),excluded_windows=len(sample)-len(q),forecast_sum=vf,realized_sum=vr,sumratio=vf/vr if vr else np.nan,mean_normalized_qlike=float(q['qlike_'+model].mean()) if len(q) else np.nan))
    return f,pd.DataFrame(rows)


def scale_arrays(root,d,k):
    if not np.isfinite(k) or k<=0:raise ValueError('Invalid scale')
    return (root,d) if k==1. else (root*np.sqrt(k),d*k)


def prepare():
    if PUB.exists() or OUT.exists():raise FileExistsError('No overwrite')
    PUB.mkdir(parents=True);OUT.mkdir(parents=True);write(PUB/'protocol.json',PROTOCOL);write(PUB/'forward_diagnostic_protocol.json',FORWARD_PROTOCOL)
    print('PROTOCOL '+digest(PUB/'protocol.json'),flush=True)


def load_inputs():
    assert digest(SOURCE_PUB/'manifest.json')==SOURCE_PIN and digest(RISK_PUB/'manifest.json')==RISK_PIN
    assert digest(PANEL/'manifest.json')==PANEL_PIN and digest(SHAPE_VALID/'manifest.json')==VALID_PIN
    sm=json.loads((SOURCE_PUB/'manifest.json').read_text());rm=json.loads((RISK_PUB/'manifest.json').read_text());vm=json.loads((SHAPE_VALID/'receipt.json').read_text())
    assert sm['validated'] and not sm['holdout_accessed'] and vm['passed'] and vm['numerical_payload_accepted_by_independent_check']
    assert digest(RISK)==rm['private_interfaces']['risk_contexts']['sha256']
    books=[];parts={}
    for arm in ARMS:
        for year in range(2020,2025):
            key=f'plans/{arm}/{year}/data.parquet';p=SOURCE/key;parts[key]=digest(p)
            assert parts[key]==sm['private_interfaces']['plans']['parts_sha256'][key]
            q=pd.read_parquet(p,columns=['trade_date','security_id','target_weight','benchmark_weight','risk_date']);q=q.rename(columns={'trade_date':'source_decision_date','risk_date':'source_risk_date'});q['source_arm']=arm;q['active_weight']=q.target_weight-q.benchmark_weight
            assert q.source_decision_date.str.startswith(str(year)).all() and np.isfinite(q[['target_weight','benchmark_weight','active_weight']]).all(axis=None)
            assert not q.duplicated(['source_decision_date','security_id']).any();books.append(q)
    books=pd.concat(books,ignore_index=True)
    assert books.groupby('source_arm').source_decision_date.nunique().eq(257).all()
    ids=pd.Index(sorted(books.security_id.unique()));qm=json.loads((PANEL/'manifest.json').read_text());byyear={r['year']:r for r in qm['years']};cal=[];tabs=[];quote_pins={}
    for year in range(2019,2025):
        p=PANEL/f'year={year}/data.parquet';quote_pins[str(year)]=digest(p);assert quote_pins[str(year)]==byyear[year]['sha256']
        dates=pd.read_parquet(p,columns=['trade_date']).trade_date.drop_duplicates().sort_values();assert dates.dt.year.eq(year).all();cal.extend(dates.dt.strftime('%Y-%m-%d'))
        if year>=2020:
            q=pd.read_parquet(p,columns=['trade_date','security_id','reference_proxy_return','available_date','observed_trade'],filters=[('security_id','in',list(ids))]);q.trade_date=q.trade_date.dt.strftime('%Y-%m-%d');q.available_date=q.available_date.dt.strftime('%Y-%m-%d');tabs.append(q)
    calendar=pd.Index(cal);assert calendar.is_unique and calendar.is_monotonic_increasing and calendar.max()<='2024-12-31'
    tab=pd.concat(tabs,ignore_index=True);del tabs
    assert not tab.duplicated(['trade_date','security_id']).any()
    returns=tab.pivot(index='trade_date',columns='security_id',values='reference_proxy_return').reindex(index=calendar,columns=ids).to_numpy(dtype=float)
    available=tab.pivot(index='trade_date',columns='security_id',values='available_date').reindex(index=calendar,columns=ids).fillna('').to_numpy(dtype='U10')
    present=tab.assign(present=True).pivot(index='trade_date',columns='security_id',values='present').reindex(index=calendar,columns=ids).eq(True).to_numpy()
    observed=tab.pivot(index='trade_date',columns='security_id',values='observed_trade').reindex(index=calendar,columns=ids).eq(True).to_numpy()
    del tab;gc.collect()
    with RISK.open('rb') as f:risk=pickle.load(f)
    return books,ids,calendar,returns,available,present,observed,risk,parts,quote_pins


def build():
    assert json.loads((PUB/'protocol.json').read_text())==PROTOCOL
    assert not list(OUT.iterdir()) and sorted(p.name for p in PUB.iterdir())==['forward_diagnostic_protocol.json','protocol.json']
    assert json.loads((PUB/'forward_diagnostic_protocol.json').read_text())==FORWARD_PROTOCOL
    books,ids,calendar,returns,available,present,observed,risk,parts,quote_pins=load_inputs()
    rows=[]
    for number,((day,arm),g) in enumerate(books.groupby(['source_decision_date','source_arm'],sort=True)):
        needed=g.active_weight.ne(0);g=g.loc[needed];a=g.active_weight.to_numpy();cols=ids.get_indexer(g.security_id);assert (cols>=0).all()
        future,next_known=window_clock(calendar,day);pos=calendar.get_indexer(future);index=np.ix_(pos,cols)
        ctx=risk[day];risk_date=str(ctx['risk_date'])[:10];assert risk_date==calendar[calendar.get_loc(day)-1] and g.source_risk_date.eq(risk_date).all()
        ri=pd.Index(ctx['ids']).get_indexer(g.security_id);assert (ri>=0).all()
        forecast=float(np.square(ctx['root'][:,ri]@a).sum()+ctx['d'][ri]@a**2);assert np.isfinite(forecast) and forecast>0
        record=proxy_variance(returns[index],present[index],available[index],a,next_known,observed[index])
        rows.append(dict(source_decision_date=day,source_arm=arm,source_risk_date=risk_date,label_start=str(future[0]) if len(future) else '',label_end=str(future[-1]) if len(future) else '',calendar_next_known=next_known,nonzero_legs=len(a),forecast_variance=forecast,**record))
        if number%200==0:print('REFERENCE',number,day,arm,flush=True)
    windows=pd.DataFrame(rows);assert len(windows)==1028
    scales=[];strict=[]
    for day in sorted(books.source_decision_date.unique()):
        rd=str(risk[day]['risk_date'])[:10]
        for arm in ARMS:
            scales.append(mature_scale(windows,day,rd,arm));strict.append(mature_scale(windows,day,rd,arm,strict=True))
    scale=pd.DataFrame(scales);strict=pd.DataFrame(strict)
    books.to_parquet(OUT/'reference_books.parquet',index=False,compression='zstd')
    windows.to_csv(PUB/'reference_windows.csv',index=False);scale.to_csv(PUB/'risk_scale.csv',index=False)
    frozen_scale_sha256=digest(PUB/'risk_scale.csv')
    forward,forward_summary=forward_diagnostics(windows,scale)
    forward.to_csv(PUB/'forward_forecasts.csv',index=False);forward_summary.to_csv(PUB/'forward_summary.csv',index=False)
    assert digest(PUB/'risk_scale.csv')==frozen_scale_sha256
    strict[['trade_date','source_arm','risk_date','n','warmup']].rename(columns={'n':'strict_mature_n','warmup':'strict_below_minimum'}).to_csv(PUB/'strict_maturity_diagnostic.csv',index=False)
    pd.DataFrame({'trade_date':calendar}).to_csv(PUB/'calendar_2019_2024.csv',index=False)
    summaries=[];annual=[]
    for arm,g in scale.groupby('source_arm'):
        w=windows.loc[windows.source_arm.eq(arm)];s=strict.loc[strict.source_arm.eq(arm)]
        summaries.append(dict(source_arm=arm,decisions=len(g),warmup_decisions=int(g.warmup.sum()),first_scaled_decision=g.loc[~g.warmup,'trade_date'].min(),minimum_k=float(g.k.min()),maximum_k=float(g.k.max()),mean_k=float(g.k.mean()),maximum_n=int(g.n.max()),proxy_available_windows=int(w.proxy_available.sum()),strict_available_windows=int(w.strict_available.sum()),strict_below_minimum_decisions=int(s.warmup.sum()),windows_with_absent_legs=int(w.unknown_leg_days.gt(0).sum()),maximum_unknown_abs_weight=float(w.maximum_unknown_abs_weight.max())))
        for year in range(2020,2025):
            q=w.loc[w.source_decision_date.str.startswith(str(year))];d=s.loc[s.trade_date.str.startswith(str(year))]
            annual.append(dict(source_arm=arm,year=year,reference_windows=len(q),proxy_available_windows=int(q.proxy_available.sum()),strict_available_windows=int(q.strict_available.sum()),strict_below_minimum_decisions=int(d.warmup.sum()),decisions=len(d)))
    pd.DataFrame(summaries).to_csv(PUB/'scale_summary.csv',index=False);pd.DataFrame(annual).to_csv(PUB/'strict_annual_diagnostic.csv',index=False)
    for src,name in [(SOURCE_PUB,'source_portfolios'),(RISK_PUB,'risk'),(SHAPE_VALID,'shape_validation'),(INVENTORY,'gap_inventory')]:shutil.copyfile(src/'manifest.json',PUB/(name+'_manifest.json'))
    sourcepins=dict(source_manifest_sha256=SOURCE_PIN,private_plan_parts_sha256=parts,risk_manifest_sha256=RISK_PIN,risk_payload_sha256=digest(RISK),panel_manifest_sha256=PANEL_PIN,quote_partitions_sha256=quote_pins,shape_validation_manifest_sha256=VALID_PIN,gap_inventory_manifest_sha256=digest(INVENTORY/'manifest.json'))
    write(PUB/'input_pins.json',sourcepins)
    from check_shape_risk_scales import issue_receipt
    issue_receipt(PUB)
    write(PUB/'manifest.json',dict(protocol=PROTOCOL['protocol'],passed=True,holdout_accessed=False,source_pins=sourcepins,source_shape_validation_passed=True,risk_scale_sha256=digest(PUB/'risk_scale.csv'),code_sha256=digest(Path(__file__)),checker_sha256=digest(ROOT/'scripts/check_shape_risk_scales.py'),test_source_sha256=digest(ROOT/'tests/test_shape_risk_scales.py'),private_files_sha256={'reference_books.parquet':digest(OUT/'reference_books.parquet')},private_interfaces={'reference_books':{'path':'data/'+NAME+'/reference_books.parquet','sha256':digest(OUT/'reference_books.parquet')},'base_risk_contexts':{'path':'data/fresh-adjusted-risk-20261210-v5/risk_contexts.pkl','sha256':digest(RISK)}},files_sha256={p.name:digest(p) for p in sorted(PUB.iterdir()) if p.is_file()}))
    # The independent checker receipt is pinned by this final manifest; no artifacts are rewritten.
    print('BUILT manifest='+digest(PUB/'manifest.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--prepare',action='store_true');mode.add_argument('--run',action='store_true');a=p.parse_args()
    prepare() if a.prepare else build()
