"""Independent fixed-book covariance, quote-label and causal risk-scale audit."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from index_paths import ENHANCEMENT as ROOT

NAME='csi1000-research-v2-ownrisk-20261211-v1'
PUB=ROOT/'analysis'/NAME;DATA=ROOT/'data'/NAME
OUT=ROOT/'analysis/csi1000-research-v2-ownrisk-audit-20261211-v1'
PARENT=ROOT/'analysis/csi1000-research-v2-portfolios-20261211-v1'
PLANS=ROOT/'data'/PARENT.name
RISK=ROOT/'data/fresh-adjusted-risk-20261210-v5/risk_contexts.pkl'
PANEL=ROOT/'data/causal-adjusted-quotes-20261210-v1'
PARENT_PIN='aaf3c2a5520a61b1c56087720008c7b60608aa55e1a4b662acce76c819797a0a'
RISK_PIN='70a6bd240910c72f89efb911a932225582818ba88f998c2aab077a7cd29535cc'


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def put(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def equal(actual,expected,label,rtol=1e-12,atol=1e-14):
    a,b=np.asarray(actual,float),np.asarray(expected,float)
    np.testing.assert_allclose(a,b,rtol=rtol,atol=atol,equal_nan=True,err_msg=label)
    mask=np.isfinite(a)&np.isfinite(b)
    return float(np.max(np.abs(a[mask]-b[mask]),initial=0.))


def independent_label(day,next_day,ids,a,quote,vf,tau,risk_date):
    q=quote.reindex(ids);present=ids.isin(quote.index);r=q.reference_proxy_return.to_numpy(float)
    available=q.available_date.fillna('').astype(str).to_numpy()
    invalid=present&(~np.isfinite(r)|(r<=-1));adopted=present&~invalid
    absent=~present;no_clock=adopted&np.isin(available,['','NaT'])
    receipt=max(available[adopted&~no_clock],default='');known=max(next_day,receipt) if next_day else ''
    z=np.nan if invalid.any() else float(np.dot(a,np.where(absent,0.,r)))
    usable=bool(known and known<='2024-12-31' and not(invalid.any() or no_clock.any()))
    return dict(source_arm='N1',source_decision_date=tau,source_risk_date=risk_date,label_day=day,
      z_proxy=z,raw_forecast_variance=vf,label_known_date=known,proxy_available=usable,
      strict_available=bool(usable and not absent.any()),unknown_legs=int(absent.sum()),
      unknown_abs_weight=float(np.abs(a[absent]).sum()),unknown_signed_weight=float(a[absent].sum()),
      invalid_existing_row_legs=int(invalid.sum()),missing_availability_legs=int(no_clock.sum()),
      maximum_adopted_quote_available_date=receipt)


def independent_scale(windows,labels,calendar,day,rd,common):
    cutoff=str((pd.Timestamp(day)-pd.Timedelta(days=364)).date())
    slow=[r for r in windows if r['source_arm']=='N1' and r['source_decision_date']>=cutoff and r['source_decision_date']<day and
      r['proxy_available'] and r['label_available_date'] and r['label_available_date']<day and r['label_end']<rd]
    n=len(slow);vr=sum(r['realized_variance_proxy'] for r in slow);vf=sum(r['forecast_variance'] for r in slow)
    sk=(26+n*(vr/vf))/(26+n) if n>=13 else 1.
    rp=calendar.get_loc(rd);positions={d:i for i,d in enumerate(calendar)};left=max(0,rp-252)
    fast=[r for r in labels if r['source_arm']=='N1' and r['proxy_available'] and r['label_known_date'] and
      r['label_known_date']<day and r['label_day'] in positions and left<=positions[r['label_day']]<rp]
    fk=1.;rho=mean=vreal=vpred=np.nan;sq=neff=0.;available=False
    if fast:
        age=np.array([rp-1-positions[r['label_day']] for r in fast],float)
        w=2.**(-age/20);w/=w.sum();sq=float(np.dot(w,w));neff=1/sq
        z=np.array([r['z_proxy'] for r in fast]);v=np.array([r['raw_forecast_variance'] for r in fast])
        mean=float(np.dot(w,z));vpred=float(np.dot(w,v))
        if 1-sq>0:vreal=float(np.dot(w,(z-mean)**2)/(1-sq))
        available=bool(len(fast)>=60 and np.isfinite(vreal) and vreal>0 and np.isfinite(vpred) and vpred>0)
        if available:rho=vreal/vpred;available=bool(np.isfinite(rho) and rho>0)
        if available:fk=rho
    return dict(slow_own=sk,fast_own20=fk,effective_k=max(float(common),sk,fk),slow_n=n,fast_n=len(fast),
      fast_n_eff=neff,fast_available=available,slow_sum_vr=vr,slow_sum_vf=vf,
      slow_last_label_end=max((r['label_end'] for r in slow),default=''),
      slow_last_known=max((r['label_available_date'] for r in slow),default=''),
      fast_last_label_day=max((r['label_day'] for r in fast),default=''),
      fast_last_known=max((r['label_known_date'] for r in fast),default=''),
      fast_v_real=vreal,fast_v_pred=vpred,fast_ratio=rho,fast_weighted_mean_z=mean,fast_sum_w_squared=sq,
      slow_windows_with_unknown_legs=sum(r['unknown_leg_days']>0 for r in slow),
      slow_unknown_abs_weight_day_sum=sum(r['unknown_abs_weight_day_sum'] for r in slow),
      fast_labels_with_unknown_legs=sum(r['unknown_legs']>0 for r in fast))


def run():
    if OUT.exists():raise FileExistsError('Fresh audit destination required')
    OUT.mkdir(parents=True);mf=read(PUB/'manifest.json');assert mf['passed'] and mf['parent_manifest_sha256']==PARENT_PIN
    assert digest(ROOT/'scripts/build_research_v2_ownrisk.py')==mf['source_sha256']
    for f,h in mf['files_sha256'].items():assert digest(PUB/f)==h,f
    for f,h in mf['private_files_sha256'].items():assert digest(DATA/f)==h,f
    inputs=read(PUB/'inputs.json')
    for p,h in inputs['source_pins'].items():assert digest(p)==h,p
    assert digest(PARENT/'manifest.json')==PARENT_PIN and digest(RISK)==RISK_PIN
    summary=read(PARENT/'summary.json');parts=[]
    for y in range(2020,2025):
        rel=f'plans/N1/{y}/data.parquet';p=PLANS/rel
        assert digest(p)==summary['private_parts_sha256'][rel]
        parts.append(pd.read_parquet(p,columns=['trade_date','security_id','target_weight','benchmark_weight','risk_date']))
    original=pd.concat(parts,ignore_index=True).sort_values(['trade_date','security_id']).reset_index(drop=True)
    saved=pd.read_parquet(DATA/'reference_books.parquet').sort_values(['source_decision_date','security_id']).reset_index(drop=True)
    assert len(saved)==len(original)
    assert np.array_equal(saved.source_decision_date,original.trade_date) and np.array_equal(saved.security_id,original.security_id)
    for c in ['target_weight','benchmark_weight']:np.testing.assert_array_equal(saved[c],original[c])
    np.testing.assert_array_equal(saved.active_weight,original.target_weight-original.benchmark_weight)
    with RISK.open('rb') as f:ctxs=pickle.load(f)
    ids=pd.Index(saved.loc[saved.active_weight.ne(0)].security_id.unique());calendar=[];quotes={}
    for y in range(2019,2025):
        p=PANEL/f'year={y}/data.parquet';assert str(p) in inputs['source_pins']
        d=pd.read_parquet(p,columns=['trade_date']).trade_date.drop_duplicates().sort_values()
        assert d.dt.year.eq(y).all();calendar.extend(d.dt.strftime('%Y-%m-%d'))
        if y>=2020:
            q=pd.read_parquet(p,columns=['trade_date','security_id','reference_proxy_return','available_date'],filters=[('security_id','in',list(ids))])
            q.trade_date=q.trade_date.dt.strftime('%Y-%m-%d');q.available_date=q.available_date.dt.strftime('%Y-%m-%d')
            for day,g in q.groupby('trade_date'):quotes[day]=g.set_index('security_id',verify_integrity=True)
    calendar=pd.Index(calendar);assert calendar.is_unique and calendar[-1]=='2024-12-31'
    cache={};books={};raw_error=0.
    for day,g in original.groupby('trade_date'):
        a=(g.target_weight-g.benchmark_weight).to_numpy();keep=a!=0;sub=g.loc[keep];a=a[keep]
        ctx=ctxs[day];j=pd.Index(ctx['ids']).get_indexer(sub.security_id);assert (j>=0).all()
        rd=str(ctx['risk_date'])[:10];assert rd==str(calendar[calendar.get_loc(day)-1]) and g.risk_date.eq(rd).all()
        # Independently use the quadratic Gram form; generator uses norm(root@a)^2.
        root=ctx['root'][:,j];vf=float(a@(root.T@root)@a+np.dot(ctx['d'][j],a*a))
        previous=saved.loc[saved.source_decision_date.eq(day),'raw_forecast_variance']
        assert previous.nunique()==1;raw_error=max(raw_error,equal(previous.iloc[0],vf,'raw full-book covariance',atol=1e-20))
        books[day]=(pd.Index(sub.security_id),a,vf,rd)
    del ctxs
    def sample(tau,day):
        key=tau,day
        if key not in cache:
            index=calendar.get_loc(day);after=str(calendar[index+1]) if index+1<len(calendar) else ''
            ix,a,vf,rd=books[tau]
            cache[key]=independent_label(day,after,ix,a,quotes.get(day,pd.DataFrame(columns=['reference_proxy_return','available_date'])),vf,tau,rd)
        return cache[key]
    windows=[]
    for tau,(_,_,vf,rd) in sorted(books.items()):
        at=calendar.get_loc(tau);days=calendar[at+1:at+21];obs=[sample(tau,day) for day in days]
        complete=len(obs)==20;after=calendar.get_loc(days[-1])+1 if len(days) else len(calendar)
        known=max((r['label_known_date'] for r in obs),default='') if complete and after<len(calendar) else ''
        variance=float(np.var([r['z_proxy'] for r in obs],ddof=1)) if complete else np.nan
        ok=bool(complete and known and all(r['proxy_available'] for r in obs) and np.isfinite(variance) and variance>0)
        windows.append(dict(source_arm='N1',source_decision_date=tau,source_risk_date=rd,label_start=days[0] if len(days) else '',
          label_end=days[-1] if len(days) else '',label_available_date=known,forecast_variance=vf,realized_variance_proxy=variance,
          proxy_available=ok,strict_available=bool(ok and all(r['strict_available'] for r in obs)),available_sessions=len(obs),
          unknown_leg_days=sum(r['unknown_legs'] for r in obs),unknown_abs_weight_day_sum=sum(r['unknown_abs_weight'] for r in obs),
          invalid_existing_row_leg_days=sum(r['invalid_existing_row_legs'] for r in obs),missing_availability_leg_days=sum(r['missing_availability_legs'] for r in obs),right_censored=not complete))
    stored_windows=pd.read_parquet(DATA/'reference_windows.parquet').set_index('source_decision_date',verify_integrity=True)
    for r in windows:
        actual=stored_windows.loc[r['source_decision_date']]
        for key,value in r.items():
            if key=='source_decision_date':continue
            if isinstance(value,(float,np.floating)):equal(actual[key],value,'window '+key,atol=1e-20)
            else:assert actual[key]==value,(r['source_decision_date'],key)
    labels=[];source_days=np.array(sorted(books))
    for day in calendar[calendar>='2020-01-01']:
        at=source_days.searchsorted(day,side='left')-1
        if at>=0:labels.append(sample(str(source_days[at]),day))
        else:
            i=calendar.get_loc(day)
            labels.append(dict(source_arm='N1',source_decision_date='',source_risk_date='',label_day=day,label_known_date=str(calendar[i+1]),
              z_proxy=np.nan,raw_forecast_variance=np.nan,proxy_available=False,strict_available=False,unknown_legs=0,
              unknown_abs_weight=0.,unknown_signed_weight=0.,invalid_existing_row_legs=0,missing_availability_legs=0,maximum_adopted_quote_available_date=''))
    stored_labels=pd.read_parquet(DATA/'daily_labels.parquet').set_index('label_day',verify_integrity=True)
    label_error=0.
    for r in labels:
        actual=stored_labels.loc[r['label_day']]
        for key,value in r.items():
            if key=='label_day':continue
            if isinstance(value,(float,np.floating)):label_error=max(label_error,equal(actual[key],value,'daily '+key,atol=1e-20))
            else:assert actual[key]==value,(r['label_day'],key)
    q=pd.read_csv(PUB/'scales.csv',float_precision='round_trip',keep_default_na=False)
    common=pd.read_csv(PARENT/'decisions.csv',float_precision='round_trip',usecols=['trade_date','strategy','effective_k'])
    common=common.loc[common.strategy.eq('N1')].set_index('trade_date',verify_integrity=True)
    assert len(q)==len(books)==257 and set(q.trade_date)==set(books)
    coefficient_error=0.;checks=[]
    for r in q.itertuples(index=False):
        assert r.common_k==common.loc[r.trade_date,'effective_k']
        expected=independent_scale(windows,labels,calendar,r.trade_date,r.risk_date,r.common_k)
        for key,value in expected.items():
            actual=getattr(r,key)
            if isinstance(value,str):assert actual==value,(r.trade_date,key)
            elif isinstance(value,(int,bool)):assert actual==value,(r.trade_date,key)
            else:
                actual=np.nan if actual=='' else float(actual)
                coefficient_error=max(coefficient_error,equal(actual,value,'coefficient '+key))
        checks.append(dict(trade_date=r.trade_date,slow_n=expected['slow_n'],fast_n=expected['fast_n'],effective_k_error=abs(r.effective_k-expected['effective_k'])))
    # Aggregate forward diagnostics are independently rebuilt after all coefficients.
    qa=pd.read_csv(PUB/'forward_summary.csv',float_precision='round_trip').set_index(['period','model'],verify_integrity=True)
    look=q.set_index('trade_date');qa_error=0.
    for period in ['2020-2024','2021-2024']+[str(y) for y in range(2020,2025)]:
        subset=[r for r in windows if period=='2020-2024' or (period=='2021-2024' and r['source_decision_date']>='2021-01-01') or r['source_decision_date'].startswith(period)]
        valid=[r for r in subset if r['proxy_available'] and r['realized_variance_proxy']>0 and r['forecast_variance']>0]
        for model,col in [('raw',None),('common','common_k'),('ownslow','slow_own'),('ownfast20','fast_own20'),('effective','effective_k')]:
            pred=np.array([r['forecast_variance']*(look.loc[r['source_decision_date'],col] if col else 1.) for r in valid]);vr=np.array([r['realized_variance_proxy'] for r in valid])
            actual=qa.loc[period,model];assert actual.reference_windows==len(subset) and actual.paired_available_windows==len(valid)
            values=dict(forecast_sum=float(pred.sum()),realized_sum=float(vr.sum()),forecast_realized_ratio=float(pred.sum()/vr.sum()) if len(valid) else np.nan,
              mean_normalized_qlike=float(np.mean(vr/pred-np.log(vr/pred)-1)) if len(valid) else np.nan)
            for key,value in values.items():qa_error=max(qa_error,equal(actual[key],value,'QA '+key))
    pd.DataFrame(checks).to_csv(OUT/'checks.csv',index=False)
    put(OUT/'receipt.json',dict(passed=True,source_manifest_sha256=digest(PUB/'manifest.json'),audit_source_sha256=digest(Path(__file__)),
      source_parent_manifest_sha256=PARENT_PIN,raw_covariance_sha256=RISK_PIN,source_book_rows=len(original),source_decisions=257,
      daily_labels=len(labels),next20_reference_windows=len(windows),scalar_rows=len(q),forward_QA_cells=len(qa),
      maximum_raw_variance_absolute_error=raw_error,maximum_daily_label_absolute_error=label_error,maximum_scalar_absolute_error=coefficient_error,maximum_forward_QA_absolute_error=qa_error,
      independent_full_book_covariance=True,independent_quote_labels=True,independent_maturity_selection=True,independent_EWMA_math=True,
      source_private_files_sha256=mf['private_files_sha256'],models_fitted=0,economic_replays=0,post2024_accessed=False,
      limitation='Source-book proxy variance QA is not account performance, economic-return recovery, or a guarantee of actual tracking error.'))
    put(OUT/'manifest.json',dict(passed=True,source_manifest_sha256=digest(PUB/'manifest.json'),audit_source_sha256=digest(Path(__file__)),files_sha256={p.name:digest(p) for p in OUT.iterdir()}))
    print('PASS independent ownrisk audit')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--run',action='store_true');g.add_argument('--check',action='store_true');a=p.parse_args()
    if a.check:
        m=read(OUT/'manifest.json');assert m['passed'] and m['audit_source_sha256']==digest(Path(__file__))
        assert m['source_manifest_sha256']==digest(PUB/'manifest.json')
        for f,h in m['files_sha256'].items():assert digest(OUT/f)==h
        print('PASS ownrisk audit receipts')
    else:
        try:run()
        except BaseException:
            import traceback
            if OUT.exists():
                with (OUT/'failure.log').open('x') as f:f.write(traceback.format_exc())
            raise
