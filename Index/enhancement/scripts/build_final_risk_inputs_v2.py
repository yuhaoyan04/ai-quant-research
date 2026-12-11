"""Restore the frozen raw-v5 state with exact prefix checks, then append forecasts."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import pyarrow.compute as pc
import pyarrow.parquet as pq

from index_paths import ENHANCEMENT as ROOT
import build_price_only_adjusted_risk as old
from build_final_quote_supervised_features import digest,write

NAME='csi1000-final-risk-inputs-20261211-v2'
PUBLIC=ROOT/'analysis'/NAME
PRIVATE=ROOT/'data'/NAME
PANEL=ROOT/'data/csi1000-final-quote-inputs-20261211-v1'
BASKET=ROOT/'data/csi1000-final-baseline-inputs-20261211-v1/weekly_benchmark.parquet'
FREEZE=ROOT/'analysis/csi1000-final-freeze-20261211-v1/protocol.json'
FREEZE_PIN='a7f3dcec4849a8726a3d332f1e900437687cfa8655722a330205926af27871ed'
CALENDAR_ADDENDUM=FREEZE.parent/'calendar-addendum.json'
CALENDAR_PIN='fbc11930250a3e809ffca5548e19bda97c9f33df18f1038d683da63900fbb537'
OLD_PIN='70a6bd240910c72f89efb911a932225582818ba88f998c2aab077a7cd29535cc'
CUTOFF='2026-11-25'


def assert_exact(a,b,path='context'):
    if isinstance(a,dict):
        assert set(a)==set(b),(path,'keys')
        for k in a:assert_exact(a[k],b[k],path+'/'+str(k))
    elif isinstance(a,pd.Index):pd.testing.assert_index_equal(a,b,exact=True,obj=path)
    elif isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b,err_msg=path)
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):assert_exact(x,y,path+'/'+str(i))
    else:assert a==b or (isinstance(a,float) and isinstance(b,float) and np.isnan(a) and np.isnan(b)),(path,a,b)


def extend_columns(values,old_ids,new_ids,fill):
    """Extend security-axis state while preserving every old number and order."""
    positions=pd.Index(new_ids).get_indexer(old_ids);assert (positions>=0).all()
    result=np.full((len(new_ids),*np.asarray(values).shape[1:]),fill,dtype=np.asarray(values).dtype)
    result[positions]=values
    return result


def prepare():
    if PUBLIC.exists() or PRIVATE.exists():raise FileExistsError('Fresh destinations required')
    assert digest(FREEZE)==FREEZE_PIN
    assert digest(CALENDAR_ADDENDUM)==CALENDAR_PIN
    PUBLIC.mkdir(parents=True);PRIVATE.mkdir(parents=True)
    sources=[Path(__file__),Path(old.__file__),ROOT/'scripts/build_factor_risk.py',ROOT/'scripts/build_final_quote_supervised_features.py',
             ROOT/'tests/test_final_input_continuation.py',FREEZE.parent/'authorization.json',CALENDAR_ADDENDUM]
    sources += [ROOT/'scripts/check_final_risk_inputs_v2.py',ROOT/'scripts/build_final_risk_inputs.py',ROOT/'scripts/diagnose_final_risk_prefix.py',ROOT/'analysis/csi1000-final-risk-prefix-diagnostic-20261211-v1/diagnostic.json']
    write(PUBLIC/'protocol.json',dict(final_protocol_sha256=FREEZE_PIN,calendar_addendum_sha256=CALENDAR_PIN,cutoff=CUTOFF,
      source_pins={str(p):digest(p) for p in sources},base_risk_payload_sha256=OLD_PIN,
      method='Identical raw v5 helper functions,252day factor/residual history,LW and specific shrink',
      legacy_prefix='Reconstruct2018–2024 internal state, exact compare all257 old contexts before any new forecast; keep canonical original objects',
      source_fields=['risk_date','exposure_date','instrument_id','industry','beta','size','momentum','size_observed','momentum_observed'],
      financial_value_read=False,legacy_beta_unchanged=True,numerical_correction='Only root matrix multiplication uses BLAS1thread to reproduce original bytes; all old fields still exact-gated, no financial formula changes',v1_failure_log_sha256=digest(ROOT/'data/csi1000-final-risk-inputs-20261211-v1.build.log'),exposure_policy='Same dated legacy exposures and last-known stale carry; no new source substitution',
      no_strategy_returns_or_IC=True,holdout_authorized=True))


def build():
    proto=json.loads((PUBLIC/'protocol.json').read_text())
    for p,h in proto['source_pins'].items():assert digest(Path(p))==h
    assert digest(FREEZE)==FREEZE_PIN and digest(old.PRIVATE/'risk_contexts.pkl')==OLD_PIN
    assert not list(PRIVATE.iterdir())
    pm=ROOT/'analysis/csi1000-final-quote-inputs-20261211-v1/manifest.json'
    bm=ROOT/'analysis/csi1000-final-baseline-inputs-20261211-v1/manifest.json'
    assert pm.exists() and bm.exists()
    qm=json.loads(pm.read_text());bmf=json.loads(bm.read_text())
    assert qm['passed'] and bmf['passed']
    assert qm['authorization_protocol_sha256']==bmf['authorization_protocol_sha256']==FREEZE_PIN
    assert digest(PANEL/'manifest.json')==qm['private_panel_manifest_sha256']
    assert digest(BASKET)==bmf['private_interfaces']['weekly_benchmark']['sha256']
    years=range(2018,2027)
    receipts={r['year']:r['sha256'] for r in qm['years']}
    for y in years:assert digest(PANEL/f'year={y}/data.parquet')==receipts[y]
    sources=[BASKET,pm,bm,old.PRIVATE/'risk_contexts.pkl',old.OLD/'manifest.json',ROOT/'data/inception/20261125/calendar.csv']
    sources += [PANEL/f'year={y}/data.parquet' for y in years]
    sources += [old.OLD/f'stock_risk/{y}.parquet' for y in years]
    write(PUBLIC/'inputs.json',dict(source_pins={str(p):digest(p) for p in sources},final_protocol_sha256=FREEZE_PIN))
    basket=pd.read_parquet(BASKET);decisions=sorted(basket.trade_date.unique());assert len(decisions)==355
    with (old.PRIVATE/'risk_contexts.pkl').open('rb') as f:canonical=pickle.load(f)
    assert len(canonical)==257
    # The original calendar is a source receipt, not an outcome. Bound it at the authorized cutoff.
    calendar=pd.Index(pd.read_csv(ROOT/'data/inception/20261125/calendar.csv',dtype=str).trade_date)
    calendar=calendar[calendar<=CUTOFF]
    forecast_to_decision={calendar[calendar.get_loc(d)-1]:d for d in decisions}
    # Restore the original security-axis width too: future identities must not
    # even change historical floating reduction paths during exact replay.
    ids=pd.Index(sorted(set().union(*(set(pd.read_parquet(PANEL/f'year={y}/data.parquet',columns=['security_id']).security_id) for y in range(2018,2025)))))
    n=len(ids);residual_history=[];return_history=[];factor_history=[];history_dates=[]
    last_groups=np.full(n,old.INDUSTRIES.index('UNKNOWN'),dtype=int)
    last_styles=np.zeros((n,len(old.STYLES)));last_beta_style=np.zeros(n);last_seen=np.full(n,-100000,dtype=int)
    seen=np.zeros(n,dtype=bool);instrument=old.identity_buffer(ids)
    contexts={};audits=[];coverage=[];prefix=[]
    for year in years:
        if year==2025:
            assert len(prefix)==257
            new_ids=pd.Index(sorted(set(ids).union(*(set(pd.read_parquet(PANEL/f'year={y}/data.parquet',columns=['security_id']).security_id) for y in [2025,2026]))))
            last_groups=extend_columns(last_groups,ids,new_ids,old.INDUSTRIES.index('UNKNOWN'))
            last_styles=extend_columns(last_styles,ids,new_ids,0.)
            last_beta_style=extend_columns(last_beta_style,ids,new_ids,0.)
            last_seen=extend_columns(last_seen,ids,new_ids,-100000);seen=extend_columns(seen,ids,new_ids,False)
            prior_instrument=extend_columns(instrument,ids,new_ids,None);instrument=old.identity_buffer(new_ids)
            existing=prior_instrument!=None;instrument[existing]=prior_instrument[existing]
            residual_history=[extend_columns(row,ids,new_ids,np.nan) for row in residual_history]
            return_history=[extend_columns(row,ids,new_ids,np.nan) for row in return_history]
            ids=new_ids;n=len(ids)
        prices=pd.read_parquet(PANEL/f'year={year}/data.parquet',columns=['trade_date','available_date','instrument_id','security_id','reference_proxy_return'])
        prices.trade_date=prices.trade_date.astype(str);prices=prices.loc[prices.trade_date.le(CUTOFF)]
        prices={d:g.set_index('instrument_id',verify_integrity=True) for d,g in prices.groupby('trade_date',sort=True)}
        risk=pd.read_parquet(old.OLD/f'stock_risk/{year}.parquet',columns=['risk_date','exposure_date','instrument_id','industry','beta',*old.STYLES,*[s+'_observed' for s in old.STYLES]])
        risk=risk.loc[risk.risk_date.le(CUTOFF)]
        for day,f in risk.groupby('risk_date',sort=True):
            if day not in prices:continue
            q=prices[day];index=calendar.get_loc(day)
            if not f.exposure_date.lt(day).all():raise ValueError('Noncausal legacy exposure')
            f=f.copy()
            for alias,(new,effective) in old.ALIASES.items():f.loc[f.instrument_id.eq(alias)&(day>=effective),'instrument_id']=new
            quotes=q.reindex(f.instrument_id);available=quotes.security_id.notna().to_numpy()
            f=f.loc[available].reset_index(drop=True);quotes=quotes.loc[available].reset_index(drop=True)
            stock_ids=pd.Index(quotes.security_id);pos=ids.get_indexer(stock_ids)
            assert (pos>=0).all() and stock_ids.is_unique
            groups=pd.Categorical(f.industry,categories=old.INDUSTRIES).codes;assert (groups>=0).all()
            values=f[old.STYLES].to_numpy(float);assert np.isfinite(values).all()
            last_groups[pos]=groups;last_styles[pos]=values;last_beta_style[pos]=f.beta.to_numpy(float);last_seen[pos]=index;instrument[pos]=f.instrument_id;seen[pos]=True
            if day in forecast_to_decision:
                decision=forecast_to_decision[day]
                if decision>='2025-01-01':assert len(prefix)==257,'Must pass every frozen forecast before append'
                selected=np.flatnonzero(seen);hist=np.asarray(factor_history[-252:]);res=np.asarray(residual_history[-252:])[:,selected]
                cov,covroot,shrink=old.shrink_factor(hist);age=index-last_seen[selected]
                d,counts,uncertain=old.specific_shrink(res,last_groups[selected],age)
                beta,bn=old.raw_beta(np.asarray(return_history[-252:])[:,selected],hist[:,0])
                beta_new,beta_stale,beta_standardization=old.price_beta_style(beta,bn,age)
                h=last_groups[selected,None]==np.arange(len(old.INDUSTRIES))[None,:]
                b=np.column_stack([np.ones(len(selected)),h,last_styles[selected]])
                with threadpool_limits(limits=1,user_api='blas'):root=covroot@b.T
                ctx=dict(ids=ids[selected],instrument_ids=pd.Index(instrument[selected]),root=root,d=d,beta=beta,beta_raw=beta,beta_style=last_beta_style[selected].copy(),beta_style_new=beta_new,beta_style_legacy=last_beta_style[selected].copy(),beta_style_stale=age>0,beta_style_new_stale=beta_stale,beta_style_legacy_stale=age>0,beta_standardization=beta_standardization,h=h,industry_names=old.INDUSTRIES,
                  risk_date=day,signal_date=history_dates[-1],stale=uncertain,exposure_stale=age>0,exposure_stale_sessions=age,history_n=counts,beta_history_n=bn,
                  factor_names=old.NAMES,factor_covariance=cov,coverage=dict(securities=len(selected),uncertain=int(uncertain.sum()),shrinkage=shrink))
                assert np.isfinite(root).all() and np.isfinite(d).all() and (d>0).all()
                assert len(pd.Index(basket.loc[basket.trade_date.eq(decision)].security_id).difference(ids[selected]))==0
                if decision in canonical:
                    assert_exact(canonical[decision],ctx,decision);contexts[decision]=canonical[decision];prefix.append(decision)
                else:contexts[decision]=ctx
                coverage.append(dict(trade_date=decision,risk_date=day,signal_date=history_dates[-1],securities=len(selected),uncertain=int(uncertain.sum()),stale=int((age>0).sum()),minimum_specific_variance=float(d.min()),prefix_exact=decision in canonical))
            y=quotes.reference_proxy_return.to_numpy(float)
            model=old.fit_cross_section(y,groups,values,f[[s+'_observed' for s in old.STYLES]].to_numpy(bool),np.ones(len(f)),np.ones(len(f),dtype=bool))
            if model is None:raise ValueError('Cross section unidentified '+day)
            factors,residual,fit,active_industry,r2=model
            rrow=np.full(n,np.nan);yrow=np.full(n,np.nan);rrow[pos]=residual;yrow[pos]=y
            residual_history.append(rrow);return_history.append(yrow);factor_history.append(factors);history_dates.append(day)
            if len(residual_history)>252:residual_history.pop(0);return_history.pop(0)
            audits.append(dict(trade_date=day,rows=int(fit.sum()),industry_count=int(active_industry.sum()),exposure_source_date_max=f.exposure_date.max()))
        print('RISK_YEAR',year,'contexts',len(contexts),'exactprefix',len(prefix),flush=True)
    assert len(prefix)==257 and len(contexts)==355 and set(contexts)==set(decisions)
    for key,value in canonical.items():assert_exact(value,contexts[key],key)
    with (PRIVATE/'risk_contexts.pkl').open('xb') as f:pickle.dump(contexts,f,protocol=pickle.HIGHEST_PROTOCOL)
    with (PRIVATE/'continuation_state.pkl').open('xb') as f:pickle.dump(dict(ids=ids,last_groups=last_groups,last_styles=last_styles,last_beta_style=last_beta_style,last_seen=last_seen,seen=seen,instrument=instrument,residual_history=residual_history,return_history=return_history,factor_history=factor_history[-252:],history_dates=history_dates[-252:]),f,protocol=pickle.HIGHEST_PROTOCOL)
    pd.DataFrame(factor_history,columns=old.NAMES).assign(trade_date=history_dates).to_csv(PRIVATE/'factor_returns.csv',index=False)
    pd.DataFrame(coverage).to_csv(PUBLIC/'coverage.csv',index=False);pd.DataFrame(audits).to_csv(PUBLIC/'source_clock.csv',index=False)
    receipt=dict(passed=True,old_contexts_exact=257,new_contexts=98,contexts=355,value_PB_read=False,legacy_beta_retained=True,final_protocol_sha256=FREEZE_PIN,no_strategy_returns_or_IC=True)
    write(PUBLIC/'receipt.json',receipt)
    write(PUBLIC/'manifest.json',dict(**receipt,factor_names=old.NAMES,financial_value_exposure_excluded=True,private_interfaces={'risk_contexts':dict(path=str(PRIVATE/'risk_contexts.pkl'),sha256=digest(PRIVATE/'risk_contexts.pkl'))},private_files_sha256={p.name:digest(p) for p in PRIVATE.iterdir() if p.is_file()},files_sha256={p.name:digest(p) for p in PUBLIC.iterdir() if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');a=p.parse_args()
    if a.prepare:prepare()
    else:build()
