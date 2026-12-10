"""Re-estimate price/share-proxy factor risk without unverified financial value exposures."""
import argparse
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from index_paths import ENHANCEMENT as PROJECT
from index_build.sources import digest
from build_factor_risk import INDUSTRIES, fit_cross_section

STYLES=['size','momentum']
NAMES=['market',*[f'industry_{i}' for i in INDUSTRIES],*STYLES]
OLD=PROJECT/'data/risk/csi1000-factor-with_beta-v2'
PANEL=PROJECT/'data/causal-adjusted-quotes-20261210-v1'
BASKET=PROJECT/'data/csi1000-adjusted-baseline-20261210-v7/weekly_benchmark.parquet'
PUBLIC=PROJECT/'analysis/fresh-adjusted-risk-20261210-v5'
PRIVATE=PROJECT/'data/fresh-adjusted-risk-20261210-v5'
ALIASES={'sz.000043':('sz.001914','2019-12-16'),'sz.000022':('sz.001872','2018-12-26')}

def write(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def shrink_factor(history):
    x=np.asarray(history,float)
    if len(x)<120 or not np.isfinite(x).all():raise ValueError('Insufficient finite factor history')
    scale=x.std(axis=0,ddof=1)
    nonzero=scale>1e-12
    covariance=np.zeros((x.shape[1],x.shape[1]))
    model=LedoitWolf().fit(x[:,nonzero]/scale[nonzero])
    covariance[np.ix_(nonzero,nonzero)]=model.covariance_*np.outer(scale[nonzero],scale[nonzero])
    eigen,vector=np.linalg.eigh(covariance)
    if eigen.min() < -1e-12:raise ValueError('Non-PSD covariance')
    return covariance,np.sqrt(eigen.clip(0))[:,None]*vector.T,float(model.shrinkage_)

def specific_shrink(residual,groups,stale_age):
    n=np.isfinite(residual).sum(axis=0)
    with np.errstate(invalid='ignore',divide='ignore'):
        mean=np.nansum(residual,axis=0)/np.maximum(n,1)
        variance=np.nansum((residual-mean)**2,axis=0)/np.maximum(n-1,1)
    usable=(n>=60)&np.isfinite(variance)&(variance>1e-10)
    if not usable.any():raise ValueError('No usable specific history')
    prior=np.full(len(n),np.median(variance[usable]))
    for group in np.unique(groups):
        peer=usable&(groups==group)
        if peer.sum()>=5:prior[groups==group]=np.median(variance[peer])
    weight=np.where(usable,n/(n+60.),0.)
    d=weight*variance+(1-weight)*prior
    uncertain=(~usable)|(stale_age>20)
    d[uncertain]=np.maximum(d[uncertain],prior[uncertain])*2
    return np.maximum(d,1e-8),n,uncertain

def raw_beta(history,market):
    x=np.asarray(history,float);m=np.asarray(market,float)
    valid=np.isfinite(x)&np.isfinite(m[:,None]);n=valid.sum(axis=0)
    y=np.where(valid,x,0);z=np.where(valid,m[:,None],0)
    sx=y.sum(axis=0);sm=z.sum(axis=0)
    cov=(y*z).sum(axis=0)-sx*sm/np.maximum(n,1)
    var=(z*z).sum(axis=0)-sm**2/np.maximum(n,1)
    estimate=np.divide(cov,var,out=np.ones(len(n)),where=(n>=60)&(var>1e-12))
    weight=np.where(n>=60,n/(n+60.),0.)
    return weight*estimate+(1-weight),n

def price_beta_style(beta,history_n,exposure_age):
    beta=np.asarray(beta,float);history_n=np.asarray(history_n);exposure_age=np.asarray(exposure_age)
    valid=np.isfinite(beta)&(history_n>=60)&(exposure_age==0)
    if valid.sum()<100:raise ValueError('Insufficient contemporaneous price-beta cross section')
    lo,hi=np.quantile(beta[valid],[.01,.99])
    clipped=np.clip(beta,lo,hi);center=clipped[valid].mean();scale=clipped[valid].std()
    if not scale>1e-12:raise ValueError('Price beta cross section has no dispersion')
    return (clipped-center)/scale,~valid,dict(winsor_low=float(lo),winsor_high=float(hi),mean=float(center),std=float(scale),eligible=int(valid.sum()))

def identity_buffer(ids):
    return ids.to_numpy(dtype=object,copy=True)

def load_risk_contexts(path):
    with (Path(path)/'risk_contexts.pkl').open('rb') as f:return pickle.load(f)

def build(public,private,continue_unpublished=False):
    if public.exists() or private.exists():
        if not (continue_unpublished and public.exists() and private.exists() and
            {p.name for p in public.iterdir()}=={'protocol.json'} and not list(private.iterdir())):
            raise ValueError('Choose fresh immutable output paths')
        (public/'interrupted_initial_protocol.json').write_bytes((public/'protocol.json').read_bytes())
        write(public/'initial_attempt_status.json',dict(status='interrupted_before_publication',return_backtest_performed=False,reason='SIGTERM after 2020 factor fits; no risk payload or final manifest produced'))
    public.mkdir(parents=True,exist_ok=continue_unpublished);private.mkdir(parents=True,exist_ok=continue_unpublished)
    basket=pd.read_parquet(BASKET);decisions=sorted(basket.trade_date.unique())
    calendar=pd.Index(pd.read_csv(PROJECT/'data/inception/20261125/calendar.csv',dtype=str).trade_date)
    forecast_to_decision={calendar[calendar.get_loc(d)-1]:d for d in decisions}
    years=range(2018,2025)
    sources=[BASKET,PANEL/'manifest.json',OLD/'manifest.json',Path(__file__)]
    sources += [PANEL/f'year={y}/data.parquet' for y in years]
    sources += [OLD/f'stock_risk/{y}.parquet' for y in years]
    write(public/'protocol.json',dict(scope='conditional_retrospective_fresh_risk',first_decision=decisions[0],last_decision=decisions[-1],holdout_accessed=False,formal_trading_admission=False,
      return_basis='frozen reference_proxy_return, not physical shareholder total return',
      exposures='prior-session legacy industry and standardized size/momentum only; financial book-to-price/value is excluded from both regressions and exported loadings',
      financial_value_exposure_excluded=True,source_correction_reason='book_to_price_mrq financial PIT not individually certified; removal corrects a potential data availability channel, not a return-driven factor selection',
      size_source='date-checked legacy log-float-market-cap proxy using estimated historical float shares and historical prices; not exact historical index adjusted share certification',
      momentum_source='date-checked legacy 20-day price momentum; reused source feature, not recomputed from finalized adjusted quotes',
      beta_style_legacy_source='legacy standardized market_beta_60d uses CSI300 price-return covariance/variance, not the value-containing risk-model market factor; retained for legacy controls',
      regression='equal-weight cross-sectional OLS; weighted-zero industry-return identification constraint',
      horizon=252,minimum_factor_days=120,factor_covariance='Ledoit-Wolf shrinkage of standardized factor returns, rescaled to daily covariance',
      specific_risk='252-day residual variance, >=60 observations; n/(n+60) stock weight to industry median, fallback market median; uncertain/stale>20 sessions variance floor 2x peer prior',
      primary_constraint_beta='legacy standardized CSI300 price-history beta retained unchanged across all six arms; fresh price-only raw beta standardization is an additional diagnostic, not a main constraint',
      legacy_beta_source_evidence=dict(risk_mapping='Index/enhancement/scripts/build_factor_risk.py STYLE_VARIANTS with_beta beta=market_beta_60d; independent column clipping/standardization in exposures()',price_beta_implementation='A-Share/src/quant_research/daily_factors_v2.py:93-100 cov(stock price returns, CSI300 price returns)/var(CSI300), rolling60; BENCHMARK=sh.000300 line30; load_market uses index close/pre_close lines151-168',old_risk_factor_market_not_used=True,financial_value_not_used_for_legacy_beta=True),
      beta='raw time-series market beta from new returns, n/(n+60) shrinkage to one; NOT old standardized beta exposure',
      lag='decision-1 archived forecast exposures, factor and residual returns strictly before decision-1 (through decision-2)',
      no_parameter_search=True,stale_policy='retain last known exposures for every previously seen security; mark uncertain, never silently drop basket-external holdings',
      sources_sha256={str(p):digest(p) for p in sources},
      primary_references=['https://www.econ.uzh.ch/dam/jcr:ffffffff-961c-1dd9-ffff-ffffceb83f14/wellCond.pdf','https://www.msci.com/documents/10199/ed6e42a3-c1fa-4430-89ba-efd5a5b52558']))
    ids=pd.Index(sorted(set().union(*(set(pd.read_parquet(PANEL/f'year={y}/data.parquet',columns=['security_id']).security_id) for y in years))))
    locations={s:i for i,s in enumerate(ids)};n=len(ids)
    residual_history=[];return_history=[];factor_history=[];history_dates=[]
    last_groups=np.full(n,INDUSTRIES.index('UNKNOWN'),dtype=int)
    last_styles=np.zeros((n,len(STYLES)));last_beta_style=np.zeros(n);last_seen=np.full(n,-100000,dtype=int)
    seen=np.zeros(n,dtype=bool);instrument=identity_buffer(ids)
    contexts={};diagnostics=[];coverage=[];snapshots=[]
    for year in years:
        prices=pd.read_parquet(PANEL/f'year={year}/data.parquet',columns=['trade_date','available_date','instrument_id','security_id','reference_proxy_return'])
        prices.trade_date=prices.trade_date.astype(str);prices=prices.loc[prices.trade_date.le('2024-12-31')]
        prices={d:g.set_index('instrument_id',verify_integrity=True) for d,g in prices.groupby('trade_date',sort=True)}
        risk=pd.read_parquet(OLD/f'stock_risk/{year}.parquet',columns=['risk_date','exposure_date','instrument_id','industry','beta',*STYLES,*[s+'_observed' for s in STYLES]])
        risk=risk.loc[risk.risk_date.le('2024-12-31')]
        for day,f in risk.groupby('risk_date',sort=True):
            if day not in prices:continue
            q=prices[day];index=calendar.get_loc(day)
            if not f.exposure_date.lt(day).all():raise ValueError('Noncausal exposure')
            f=f.copy()
            for old,(new,effective) in ALIASES.items():
                f.loc[f.instrument_id.eq(old)&(day>=effective),'instrument_id']=new
            quotes=q.reindex(f.instrument_id)
            available=quotes.security_id.notna().to_numpy()
            f=f.loc[available].reset_index(drop=True);quotes=quotes.loc[available].reset_index(drop=True)
            stock_ids=pd.Index(quotes.security_id);pos=ids.get_indexer(stock_ids)
            if (pos<0).any() or not stock_ids.is_unique:raise ValueError('Invalid stable ID mapping')
            groups=pd.Categorical(f.industry,categories=INDUSTRIES).codes
            if (groups<0).any():raise ValueError('Unknown industry')
            values=f[STYLES].to_numpy(float)
            if not np.isfinite(values).all():raise ValueError('Nonfinite historical exposure')
            last_groups[pos]=groups;last_styles[pos]=values;last_beta_style[pos]=f.beta.to_numpy(float);last_seen[pos]=index;instrument[pos]=f.instrument_id
            # Only identities/exposures already available before the decision are exposed.
            seen[pos]=True
            if day in forecast_to_decision:
                decision=forecast_to_decision[day];selected=np.flatnonzero(seen)
                hist=np.asarray(factor_history[-252:]);res=np.asarray(residual_history[-252:])[:,selected]
                cov,covroot,shrink=shrink_factor(hist)
                age=index-last_seen[selected]
                d,counts,uncertain=specific_shrink(res,last_groups[selected],age)
                beta,bn=raw_beta(np.asarray(return_history[-252:])[:,selected],hist[:,0])
                beta_new,beta_stale,beta_standardization=price_beta_style(beta,bn,age)
                h=last_groups[selected,None]==np.arange(len(INDUSTRIES))[None,:]
                b=np.column_stack([np.ones(len(selected)),h,last_styles[selected]])
                root=covroot@b.T
                if not (np.isfinite(root).all() and np.isfinite(d).all() and (d>0).all()):raise ValueError('Invalid exported risk')
                contexts[decision]=dict(ids=ids[selected],instrument_ids=pd.Index(instrument[selected]),root=root,d=d,beta=beta,beta_raw=beta,beta_style=last_beta_style[selected].copy(),beta_style_new=beta_new,beta_style_legacy=last_beta_style[selected].copy(),beta_style_stale=age>0,beta_style_new_stale=beta_stale,beta_style_legacy_stale=age>0,beta_standardization=beta_standardization,h=h,industry_names=INDUSTRIES,
                  risk_date=day,signal_date=history_dates[-1],stale=uncertain,exposure_stale=age>0,exposure_stale_sessions=age,history_n=counts,beta_history_n=bn,
                  factor_names=NAMES,factor_covariance=cov,coverage=dict(securities=len(selected),uncertain=int(uncertain.sum()),shrinkage=shrink))
                current=pd.Index(basket.loc[basket.trade_date.eq(decision)].security_id)
                missing=current.difference(ids[selected])
                if len(missing):raise ValueError(f'Missing benchmark risks {decision}: {list(missing)}')
                coverage.append(dict(trade_date=decision,risk_date=day,last_return_date=history_dates[-1],securities=len(selected),uncertain=int(uncertain.sum()),exposure_stale=int((age>0).sum()),current_basket_missing=len(missing),factor_history=len(hist),factor_shrinkage=shrink,minimum_specific_variance=d.min()))
                snapshots.append(dict(trade_date=decision,**{f'factor_{i}':v for i,v in enumerate(cov.diagonal())}))
            y=quotes.reference_proxy_return.to_numpy(float)
            model=fit_cross_section(y,groups,values,f[[s+'_observed' for s in STYLES]].to_numpy(bool),np.ones(len(f)),np.ones(len(f),dtype=bool))
            if model is None:raise ValueError(f'Cross section cannot be identified {day}')
            factors,residual,fit,active_industry,r2=model
            rrow=np.full(n,np.nan);yrow=np.full(n,np.nan);rrow[pos]=residual;yrow[pos]=y
            residual_history.append(rrow);return_history.append(yrow);factor_history.append(factors);history_dates.append(day)
            if len(residual_history)>252:residual_history.pop(0);return_history.pop(0)
            diagnostics.append(dict(trade_date=day,fit_rows=int(fit.sum()),r_squared=float(r2),industries=int(active_industry.sum()),industry_constraint_error=float(np.bincount(groups[fit],minlength=len(INDUSTRIES))/fit.sum()@factors[1:1+len(INDUSTRIES)])))
        print(f'Completed fresh factor fits {year}; exported {len(contexts)} decisions',flush=True)
    if set(contexts)!=set(decisions):raise ValueError('Decision coverage incomplete')
    with (private/'risk_contexts.pkl').open('wb') as f:pickle.dump(contexts,f,protocol=pickle.HIGHEST_PROTOCOL)
    pd.DataFrame(diagnostics).to_csv(public/'fit_diagnostics.csv',index=False)
    pd.DataFrame(coverage).to_csv(public/'coverage.csv',index=False)
    pd.DataFrame(factor_history,columns=NAMES).assign(trade_date=history_dates).to_csv(private/'fresh_factor_returns.csv',index=False)
    write(public/'manifest.json',dict(protocol='price_only_adjusted_risk_v5',holdout_accessed=False,formal_trading_admission=False,first_decision=decisions[0],last_decision=decisions[-1],decisions=len(contexts),
      covariance_units='daily decimal variance; annualization=252',beta_units='beta/beta_raw are raw price-only market beta; beta_style=beta_style_legacy is old standardized CSI300 price beta for all main constraints; beta_style_new is standardized fresh price beta diagnostic only',private_interfaces={'risk_contexts':dict(path=str(private/'risk_contexts.pkl'),sha256=digest(private/'risk_contexts.pkl'))},
      files_sha256={p.name:digest(p) for p in public.glob('*') if p.is_file()}))
    print('Fresh risk manifest:',public/'manifest.json',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=PUBLIC);p.add_argument('--private',type=Path,default=PRIVATE);p.add_argument('--continue-unpublished',action='store_true')
    a=p.parse_args();build(a.output,a.private,a.continue_unpublished)
