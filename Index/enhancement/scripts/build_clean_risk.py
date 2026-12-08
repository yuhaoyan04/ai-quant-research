"""Rebuild F and D from the same native release as X/Y; no strategy outcomes are read."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.clean_inputs import known_industries
from index_build.sources import digest
from index_paths import INDEX,ENHANCEMENT
from build_clean_features import SOURCE,SPEC,checked_release,daily_features,write
from build_factor_risk import (STYLE_VARIANTS,INDUSTRIES,FactorCovariance,SpecificRisk,
                               exposures,fit_cross_section,write_daily)


INDUSTRY_SOURCE=INDEX.parent/'A-Share/data/processed/daily_qfq_amount_verified_v1'


def build(output,spec_path=ENHANCEMENT/'config/data-integrity-price-risk-20261208.json'):
    if output.exists():raise ValueError('Use a new immutable risk directory')
    release=checked_release();cfg=json.loads(spec_path.read_text());output.mkdir(parents=True)
    style={k:v for k,v in STYLE_VARIANTS['with_beta'].items() if k in cfg['risk']['styles']}
    factors=['market',*[f'industry_{i}' for i in INDUSTRIES],*style]
    # Future-listed IDs may reserve empty slots; only the current dated exposure rows enter a fit.
    ids=pd.read_parquet(SOURCE/'history.parquet',columns=['security_id','exchange'],
                        filters=[('canonical_security_day','=',True),('exchange','in',['sh','sz'])]).security_id
    ids=pd.Index(sorted(ids.unique()));estimators={h:FactorCovariance(h,len(factors)) for h in [60,120,252]}
    specific=SpecificRisk(120,ids);writers={};returns=[];diagnostics=[];covariance=[];dates=[];quality=[];hashes={}
    last_factor_date='';previous=None

    def process(day,prior,current):
        nonlocal last_factor_date
        frame,groups,values,valid=exposures(prior,day,style)
        if frame.empty:raise ValueError(f'No dated exposures {day}')
        stamp=str(day);exposure=str(prior.trade_date.iloc[0])
        if not exposure<stamp:raise ValueError('Exposure clock is not strictly causal')
        if stamp>='2019-01-01' and min(e.count for e in estimators.values())>=120:
            d,source,count=specific.estimate(frame.index,groups,40)
            if not np.isfinite(d).all() or (d<=0).any():raise ValueError('Missing positive specific risk')
            matrices=np.stack([e.covariance() for e in estimators.values()])
            if not np.isfinite(matrices).all() or np.linalg.eigvalsh(matrices).min() < -1e-12:
                raise ValueError('Invalid factor covariance')
            if not last_factor_date<stamp:raise ValueError('Risk includes a future return')
            risk=pd.DataFrame(values,columns=list(style)).assign(risk_date=stamp,exposure_date=exposure,
                instrument_id=frame.instrument_id.to_numpy(),security_id=frame.index.to_numpy(),
                industry=np.asarray(INDUSTRIES)[groups],specific_variance_daily=d,
                specific_volatility_annual=np.sqrt(252*d),specific_source=source,residual_observations=count,
                latest_factor_return_date=last_factor_date)
            for j,name in enumerate(style):risk[f'{name}_observed']=valid[:,j]
            write_daily(output/'stock_risk',stamp,risk,writers)
            covariance.append(matrices);dates.append(stamp)
        y=current.set_index('security_id').qfq_return_1d.reindex(frame.index).to_numpy(dtype=float)
        model=fit_cross_section(y,groups,values,valid,frame.float_mcap_est.to_numpy(dtype=float),frame.is_st.eq(0).to_numpy())
        if model is None:
            for estimator in estimators.values():estimator.update(None)
            specific.update(frame.index[:0],np.empty(0));diagnostics.append(dict(trade_date=stamp,fit_rows=0));return
        fitted,residual,used,active_industries,r2=model
        returns.append(dict(trade_date=stamp,**dict(zip(factors,fitted,strict=True))))
        diagnostics.append(dict(trade_date=stamp,fit_rows=int(used.sum()),r_squared=r2,
            industry_count=int(active_industries.sum()),residual_rows=int(np.isfinite(residual).sum())))
        good=np.isfinite(residual);keys=frame.index[good]
        if stamp>='2019-01-01':
            write_daily(output/'realized_residuals',stamp,pd.DataFrame(dict(trade_date=stamp,security_id=keys,
                instrument_id=frame.loc[keys,'instrument_id'].to_numpy(),residual_return=residual[good],used_in_fit=used[good])),writers)
        for estimator in estimators.values():estimator.update(fitted)
        specific.update(keys,residual[good]);last_factor_date=stamp

    try:
        for year in range(2010,2025):
            frame=daily_features(year,release=release,columns=['trade_date','security_id','instrument_id','available_date',
                'exchange','canonical_security_day','observed_trade','is_st','qfq_return_1d','qfq_status',
                'float_mcap_est',*style.values()])
            frame=frame.loc[frame.exchange.isin(['sh','sz'])&frame.canonical_security_day].copy()
            path=INDUSTRY_SOURCE/f'daily/year={year}/data.parquet';hashes[str(path)]=digest(path)
            meta=pd.read_parquet(path,columns=['trade_date','security_id','industry_snapshot_date',
                'industry_update_date','industry_broad_code'],filters=[('canonical_security_day','=',True),('exchange','in',['sh','sz'])])
            meta.trade_date=meta.trade_date.astype(str)
            frame=frame.merge(meta,on=['trade_date','security_id'],how='left',validate='one_to_one')
            frame['industry_broad_code'],known=known_industries(frame)
            if not frame.industry_broad_code.isin(INDUSTRIES).all():raise ValueError('Unrecognized industry code')
            good=frame.observed_trade&frame.qfq_status.eq('linked')&frame.qfq_return_1d.gt(-1)
            frame['qfq_return_1d']=frame.qfq_return_1d.where(good)
            quality.append(dict(year=year,rows=len(frame),industry_unverified_rows=int((~known).sum()),
                linked_observed_return_rows=int(good.sum()),unknown_returns_excluded_from_fits=int((~good).sum()),
                native_style_and_return_source='v60'))
            for day,current in frame.groupby('trade_date',sort=True):
                if previous is not None:process(day,previous,current)
                previous=current
            print(f'Native risk {year}: {len(frame):,} rows; {len(dates):,} dated forecasts',flush=True)
    finally:
        for writer in writers.values():writer.close()
    pd.DataFrame(returns).to_csv(output/'factor_returns.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(output/'fit_diagnostics.csv',index=False)
    pd.DataFrame(quality).to_csv(output/'input_quality.csv',index=False)
    np.savez_compressed(output/'factor_covariances.npz',risk_dates=dates,factors=factors,
                        half_lives=[60,120,252],covariance_daily=np.stack(covariance))
    write(output/'manifest.json',dict(scope='native_v60_causal_factor_risk',holdout_accessed=False,
        source_release_sha256=digest(SOURCE/'release.json'),raw_source_manifest_sha256=digest(SOURCE/'manifest.json'),
        implementation_sha256=digest(Path(__file__)),spec_sha256=digest(spec_path),
        inherited_algorithm_sha256=digest(Path(__import__('build_factor_risk').__file__)),
        industry_metadata_sha256=hashes,factors=factors,styles=style,factor_half_life=120,specific_half_life=120,
        first_risk_date=dates[0],last_risk_date=dates[-1],forecast_sessions=len(dates),formal_trading_admission=False,
        files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    build(p.parse_args().output)
