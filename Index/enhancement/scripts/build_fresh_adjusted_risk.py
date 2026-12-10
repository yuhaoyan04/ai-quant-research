"""Re-estimate causal factor and specific risk from the frozen reference-return panel."""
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

STYLES=['size','value','momentum']
NAMES=['market',*[f'industry_{i}' for i in INDUSTRIES],*STYLES]
OLD=PROJECT/'data/risk/csi1000-factor-with_beta-v2'
PANEL=PROJECT/'data/causal-adjusted-quotes-20261210-v1'
BASKET=PROJECT/'data/csi1000-adjusted-baseline-20261210-v7/weekly_benchmark.parquet'
PUBLIC=PROJECT/'analysis/fresh-adjusted-risk-20261210-v4'
PRIVATE=PROJECT/'data/fresh-adjusted-risk-20261210-v4'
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

def identity_buffer(ids):
    return ids.to_numpy(dtype=object,copy=True)

def load_risk_contexts(path):
    with (Path(path)/'risk_contexts.pkl').open('rb') as f:return pickle.load(f)

def build(public,private):
    if public.exists() or private.exists():raise ValueError('Choose fresh immutable output paths')
    public.mkdir(parents=True);private.mkdir(parents=True)
    basket=pd.read_parquet(BASKET);decisions=sorted(basket.trade_date.unique())
    calendar=pd.Index(pd.read_csv(PROJECT/'data/inception/20261125/calendar.csv',dtype=str).trade_date)
    forecast_to_decision={calendar[calendar.get_loc(d)-1]:d for d in decisions}
    years=range(2018,2025)
    sources=[BASKET,PANEL/'manifest.json',OLD/'manifest.json',Path(__file__)]
    sources += [PANEL/f'year={y}/data.parquet' for y in years]
    sources += [OLD/f'stock_risk/{y}.parquet' for y in years]
    write(public/'protocol.json',dict(scope='conditional_retrospective_fresh_risk',first_decision=decisions[0],last_decision=decisions[-1],holdout_accessed=False,formal_trading_admission=False,
      return_basis='frozen reference_proxy_return, not physical shareholder total return',
      exposures='legacy prior-day industry and standardized size/value/momentum; not recomputed from new prices',
      regression='equal-weight cross-sectional OLS; weighted-zero industry-return identification constraint',
      horizon=252,minimum_factor_days=120,factor_covariance='Ledoit-Wolf shrinkage of standardized factor returns, rescaled to daily covariance',
      specific_risk='252-day residual variance, >=60 observations; n/(n+60) stock weight to industry median, fallback market median; uncertain/stale>20 sessions variance floor 2x peer prior',
      primary_constraint_beta='legacy standardized beta style, retained last-known and explicitly stale; raw beta is additional diagnostic only',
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
                h=last_groups[selected,None]==np.arange(len(INDUSTRIES))[None,:]
                b=np.column_stack([np.ones(len(selected)),h,last_styles[selected]])
                root=covroot@b.T
                if not (np.isfinite(root).all() and np.isfinite(d).all() and (d>0).all()):raise ValueError('Invalid exported risk')
                contexts[decision]=dict(ids=ids[selected],instrument_ids=pd.Index(instrument[selected]),root=root,d=d,beta=beta,beta_raw=beta,beta_style=last_beta_style[selected].copy(),beta_style_stale=age>0,h=h,industry_names=INDUSTRIES,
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
    write(public/'manifest.json',dict(protocol='fresh_adjusted_risk_v1',holdout_accessed=False,formal_trading_admission=False,first_decision=decisions[0],last_decision=decisions[-1],decisions=len(contexts),
      covariance_units='daily decimal variance; annualization=252',beta_units='beta and beta_raw are raw market beta; beta_style is standardized legacy constraint exposure',private_interfaces={'risk_contexts':dict(path=str(private/'risk_contexts.pkl'),sha256=digest(private/'risk_contexts.pkl'))},
      files_sha256={p.name:digest(p) for p in public.glob('*') if p.is_file()}))
    print('Fresh risk manifest:',public/'manifest.json',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=PUBLIC);p.add_argument('--private',type=Path,default=PRIVATE)
    a=p.parse_args();build(a.output,a.private)
