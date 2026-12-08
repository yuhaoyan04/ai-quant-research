"""Bind reconstructed baskets, causal risk and execution quotes to one native release."""

import argparse
import json
from pathlib import Path
from shutil import copy2

import numpy as np
import pandas as pd

from index_build.sources import digest
from index_paths import ENHANCEMENT
from build_clean_features import SOURCE,CALENDAR,daily_features,write
from export_factor_covariance import loadings
from study_index_execution import market_data
from study_retrospective_enhancement import delisting_valuation_policy


def checked_manifest(folder):
    m=json.loads((folder/'manifest.json').read_text())
    if m['holdout_accessed']:raise ValueError('Reserved outcomes are forbidden')
    for name,expected in m['files'].items():
        if digest(folder/name)!=expected:raise ValueError(f'Changed component {folder/name}')
    return m


def build(root,output):
    if output.exists():raise ValueError('Use a new immutable binding directory')
    features=root/'features';risk=root/'risk-v2';benchmark=root/'benchmark-v3'
    manifests={name:checked_manifest(folder) for name,folder in [('features',features),('risk',risk),('benchmark',benchmark)]}
    for key in ['source_release_sha256','raw_source_manifest_sha256']:
        if len({m[key] for m in manifests.values()})!=1:raise ValueError('Mixed source releases')
    if 'value' in manifests['risk']['styles']:raise ValueError('Unverified financial style cannot enter the clean release')
    output.mkdir(parents=True);basket=pd.read_parquet(benchmark/'weekly_benchmark.parquet')
    calendar=pd.Index(pd.read_csv(CALENDAR,dtype=str).trade_date);calendar=calendar[calendar<'2025-01-01']
    with np.load(risk/'factor_covariances.npz') as f:
        factor_names=f['factors'].tolist();dates=f['risk_dates'].tolist();cov=f['covariance_daily'][:,list(f['half_lives']).index(120)]
    covariance=dict(zip(dates,cov,strict=True));panels=[];coverage=[]
    year_cache={};feature_cache={};point_cache={}
    for day,part in basket.groupby('trade_date',sort=True):
        risk_date=calendar[calendar.get_loc(day)-1];signal=calendar[calendar.get_loc(day)-2]
        if risk_date[:4] not in year_cache:
            year_cache={risk_date[:4]:pd.read_parquet(risk/'stock_risk'/f'{risk_date[:4]}.parquet')}
        rows=year_cache[risk_date[:4]];rows=rows.loc[rows.risk_date.eq(risk_date)].set_index('instrument_id',verify_integrity=True)
        rows=rows.reindex(part.instrument_id)
        if rows.security_id.isna().any() or not rows.specific_variance_daily.gt(0).all():raise ValueError(f'Missing target risk {day}')
        if not rows.exposure_date.lt(risk_date).all() or not rows.latest_factor_return_date.lt(risk_date).all():
            raise ValueError('Risk forecast contains an unavailable exposure or return')
        if signal[:4] not in feature_cache:
            feature_cache={signal[:4]:pd.read_parquet(features/f'{signal[:4]}.parquet',columns=['security_id','trade_date','available_date'])}
            point_cache={signal[:4]:daily_features(int(signal[:4]),columns=['security_id','trade_date','available_date','market_beta_60d'])}
        full=feature_cache[signal[:4]];eligible=full.loc[full.trade_date.eq(signal)&full.available_date.lt(day)].security_id
        minimum=float(rows.security_id.isin(eligible).mean())
        points=point_cache[signal[:4]];points=points.loc[points.trade_date.eq(signal)&points.available_date.lt(day)].set_index('security_id',verify_integrity=True)
        beta=points.market_beta_60d.reindex(rows.security_id);missing=int(beta.isna().sum())
        beta=beta.fillna(beta.median()).fillna(1.).to_numpy()
        b=part.benchmark_weight.to_numpy();ids=rows.security_id.to_numpy()
        if len(ids)!=1000 or len(set(ids))!=1000 or not np.all(b>0) or abs(b.sum()-1)>1e-10:raise ValueError('Invalid dated basket')
        frame=pd.DataFrame(dict(trade_date=day,security_id=ids,instrument_id=part.instrument_id.to_numpy(),
            benchmark_weight=b,raw_beta=beta,industry=rows.industry.to_numpy(),
            specific_variance=rows.specific_variance_daily.to_numpy(),
            size=rows['size'].to_numpy(),momentum=rows.momentum.to_numpy(),beta=rows.beta.to_numpy()))
        eigen,vector=np.linalg.eigh(covariance[risk_date])
        root_factor=(np.sqrt(eigen.clip(0))[:,None]*vector.T)@loadings(rows,factor_names).T
        for i,values in enumerate(root_factor):frame[f'slow_root_{i}']=values
        panels.append(frame)
        coverage.append(dict(trade_date=day,signal_date=signal,risk_date=risk_date,
            maximum_exposure_date=rows.exposure_date.max(),latest_factor_return_date=rows.latest_factor_return_date.max(),
            minimum_feature_coverage=minimum,raw_beta_imputed=missing))
    context=pd.concat(panels,ignore_index=True);context.to_parquet(output/'contexts.parquet',index=False)
    pd.DataFrame(coverage).to_csv(output/'coverage.csv',index=False)
    stub=context[['trade_date','security_id','benchmark_weight']].rename(columns={'benchmark_weight':'target_weight'}).assign(strategy='passive_weekly')
    market=market_data(stub,opening_only=True,audited_history=SOURCE/'history.parquet',calendar=calendar)
    pd.concat(market.values(),ignore_index=True).to_parquet(output/'market.parquet',index=False)
    _,delistings=delisting_valuation_policy(market);delistings.to_csv(output/'delistings.csv',index=False)
    official=ENHANCEMENT/'data/csi1000-stability-inputs-v2/official.csv'
    off=pd.read_csv(official)
    if off.trade_date.max()>'2024-12-31':raise ValueError('Official development reference crosses the boundary')
    copy2(official,output/'official.csv')
    audit=[]
    for day,part in context.groupby('trade_date'):
        q=market[day].set_index('security_id').reindex(part.security_id)
        valid=q.qfq_status.eq('linked')|(q.qfq_status.eq('no_trade')&q.trade_status.eq(0))
        if not valid.all():raise ValueError(f'Unverified target quote {day}')
        audit.append(dict(trade_date=day,target_rows=len(q),unverified_target_quotes=int((~valid).sum()),
            unavailable_execution_inputs=int((~(q.prior_adv.gt(0)&np.isfinite(q.prior_volatility)&q.prior_volatility.ge(0))).sum()),
            confirmed_halted_targets=int(q.qfq_status.eq('no_trade').sum())))
    pd.DataFrame(audit).to_csv(output/'market_quote_audit.csv',index=False)
    write(output/'manifest.json',dict(scope='native_v60_basket_risk_execution_binding',holdout_accessed=False,
        first=context.trade_date.min(),last='2024-12-31',factor_names=factor_names,
        source_release_sha256=manifests['features']['source_release_sha256'],
        raw_source_manifest_sha256=manifests['features']['raw_source_manifest_sha256'],
        component_manifests={name:digest(folder/'manifest.json') for name,folder in [('features',features),('risk',risk),('benchmark',benchmark)]},
        official_reference_sha256=digest(official),implementation_sha256=digest(Path(__file__)),
        market_builder_sha256=digest(Path(__import__('study_index_execution').__file__)),
        formal_trading_admission=False,files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print(f'Native binding: {len(context):,} target stock rows; feature coverage min {pd.DataFrame(coverage).minimum_feature_coverage.min():.3%}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();build(a.root,a.output)
