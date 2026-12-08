"""Independently audit native X, endpoint Y, dated F/D and their binding before sealing."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from shutil import copy2

import numpy as np
import pandas as pd

from index_build.sources import digest
from index_build.training_clock import training_mask
from index_paths import ENHANCEMENT
from bind_clean_inputs import checked_manifest
from build_clean_features import SOURCE,daily_features,checked_release,write


def verify(root,public,seal=False):
    if public.exists():raise ValueError('Use a new immutable audit directory')
    public.mkdir(parents=True);source=checked_release()
    folders={'features':root/'features','risk':root/'risk-v2','benchmark':root/'benchmark-v3','portfolio':root/'portfolio-inputs'}
    manifests={key:checked_manifest(folder) for key,folder in folders.items()}
    for path,expected in manifests['risk']['industry_metadata_sha256'].items():
        if digest(Path(path))!=expected:raise ValueError('Historical industry metadata changed')
    for path,expected in manifests['benchmark']['inputs_sha256'].items():
        if digest(Path(path))!=expected:raise ValueError('Reference reconstruction evidence changed')
    if len({m['source_release_sha256'] for m in manifests.values()})!=1:raise ValueError('Mixed source releases')
    if len({m['raw_source_manifest_sha256'] for m in manifests.values()})!=1:raise ValueError('Mixed native histories')
    if 'value' in manifests['risk']['styles'] or len(manifests['risk']['styles'])!=3:
        raise ValueError('The clean candidate must exclude unsupported financial exposures')
    if any('v24' in k for k in manifests['portfolio'].get('component_manifests',{})):
        raise ValueError('Legacy transformed features cannot enter the clean candidate')
    cfg=json.loads((folders['features']/'protocol.json').read_text());features=cfg['features']
    calendar=pd.Index(pd.read_csv(folders['features']/'price_calendar.csv').trade_date)
    if calendar.max()>'2024-12-31':raise ValueError('Calendar crosses the declared boundary')
    label_checks=[];rank_checks=[];training=[];retained={}
    for year in range(2017,2025):
        f=pd.read_parquet(folders['features']/f'{year}.parquet')
        if (f.duplicated(['trade_date','security_id']).any() or f.trade_date.max()>'2024-12-31'
                or not f.available_date.gt(f.trade_date).all() or not np.isfinite(f[features]).all(axis=None)):
            raise ValueError(f'Invalid feature matrix {year}')
        if np.abs(f[features].to_numpy()).max()>1+1e-7:raise ValueError('Feature rank outside its declared units')
        native=daily_features(year,columns=['security_id','trade_date',*features]).set_index(['trade_date','security_id'])
        raw=native.reindex(pd.MultiIndex.from_frame(f[['trade_date','security_id']])).reset_index()
        if np.isinf(raw[features]).any(axis=None):raise ValueError('Unrepaired infinite native factor')
        x=raw[features].fillna(raw.groupby('trade_date')[features].transform('median')).fillna(0.)
        ranks=x.groupby(raw.trade_date).rank(pct=True);ranks=2*(ranks-ranks.groupby(raw.trade_date).transform('mean'))
        rank_error=float(np.abs(ranks.to_numpy()-f[features].to_numpy()).max())
        if rank_error>1e-7:raise ValueError(f'Native rank reconstruction differs: {year} {rank_error}')
        rank_checks.append(dict(year=year,rows=len(f),cells=len(f)*len(features),maximum_rank_error=rank_error))
        # Independent endpoint ratio through the forward historical scale, rather than reusing the label builder.
        start=f'{year}-01-01';end=min(f'{year+1}-01-20','2025-01-01')
        prices=pd.read_parquet(SOURCE/'history.parquet',columns=['security_id','trade_date','open','close','qfq_log_scale'],
            filters=[('canonical_security_day','=',True),('trade_date','>=',datetime.fromisoformat(start)),
                     ('trade_date','<',datetime.fromisoformat(end))])
        prices.trade_date=prices.trade_date.astype(str);prices=prices.set_index(['trade_date','security_id'],verify_integrity=True)
        good=f.label.notna()&f.close_label.notna();usable=f.loc[good]
        entry=prices.reindex(pd.MultiIndex.from_arrays([usable.entry_date,usable.security_id]))
        exit_=prices.reindex(pd.MultiIndex.from_arrays([usable.label_end,usable.security_id]))
        multiplier=np.exp(exit_.qfq_log_scale.to_numpy()-entry.qfq_log_scale.to_numpy())
        opening=exit_.open.to_numpy()/entry.open.to_numpy()*multiplier-1
        closing=exit_.close.to_numpy()/entry.close.to_numpy()*multiplier-1
        open_error=float(np.abs(opening-usable.label.to_numpy()).max())
        close_error=float(np.abs(closing-usable.close_label.to_numpy()).max())
        if (not np.isfinite(opening).all() or not np.isfinite(closing).all()
                or max(open_error,close_error)>1e-8):
            raise ValueError(f'Independent label reconstruction differs: {year}, {open_error}, {close_error}')
        ordered=(usable.available_date.lt(usable.entry_date)&usable.trade_date.lt(usable.entry_date)
            &usable.entry_date.lt(usable.label_end)&usable.label_end.lt(usable.label_known_date)
            &usable.label_known_date.lt('2025-01-01'))
        if not ordered.all():raise ValueError('Label clock crosses an information boundary')
        signal_pos=calendar.get_indexer(usable.trade_date);known_pos=calendar.get_indexer(usable.label_known_date)
        if not np.all(known_pos-signal_pos==8):raise ValueError('Unexpected label horizon')
        label_checks.append(dict(year=year,paired_labels=int(good.sum()),maximum_open_error=open_error,
            maximum_close_error=close_error,maturity_cross_year_labels=int(usable.label_known_date.str[:4].gt(str(year)).sum()),
            clock_violations=int((~ordered).sum())))
        retained[year]=f[['trade_date','available_date','entry_date','label_known_date','rank_label']]
        if year==2019:
            recovered=f.loc[f.security_id.eq('sh.600387')]
            if len(recovered)!=244:raise ValueError('Recovered 600387 history has disappeared from the cohort')
            recovered[['security_id','trade_date','available_date','entry_date','label_end','label_known_date']].head(3).to_csv(public/'recovered_security_examples.csv',index=False)
        print(f'Independent native audit {year}: {len(f):,} X rows, {good.sum():,} paired Y',flush=True)
    for year in range(2020,2025):
        fit=f'{year}-01-01';f=pd.concat([retained[y] for y in range(year-3,year)],ignore_index=True)
        use=training_mask(f.trade_date,f.label_known_date,f.available_date,f.entry_date,fit)&f.rank_label.notna().to_numpy()
        used=f.loc[use]
        if not used.label_known_date.lt(fit).all():raise ValueError('Unmatured label enters a fit')
        training.append(dict(fit_date=fit,rows=len(used),last_label_known=used.label_known_date.max(),
                             last_feature=used.trade_date.max(),maturity_violations=0))
    with np.load(folders['risk']/'factor_covariances.npz') as data:
        matrices=data['covariance_daily'];risk_dates=data['risk_dates'];names=data['factors'].tolist()
    minimum_eigenvalue=float(np.linalg.eigvalsh(matrices).min())
    if ('value' in names or not np.isfinite(matrices).all() or minimum_eigenvalue < -1e-12
            or max(risk_dates)>'2024-12-31' or len(risk_dates)!=len(set(risk_dates))):raise ValueError('Invalid F matrix/time scope')
    risk_checks=[]
    for year in range(2019,2025):
        f=pd.read_parquet(folders['risk']/'stock_risk'/f'{year}.parquet')
        valid=(f.exposure_date.lt(f.risk_date)&f.latest_factor_return_date.lt(f.risk_date)
               &f.specific_variance_daily.gt(0)&np.isfinite(f.specific_variance_daily))
        if not valid.all() or f.duplicated(['risk_date','security_id']).any():raise ValueError('Invalid D matrix or risk clock')
        risk_checks.append(dict(year=year,rows=len(f),risk_dates=int(f.risk_date.nunique()),violations=int((~valid).sum()),
            empirical_specific_rows=int(f.specific_source.eq('stock_residuals').sum()),
            explicit_specific_prior_rows=int(f.specific_source.isin(['industry_median','market_median']).sum())))
    coverage=pd.read_csv(folders['portfolio']/'coverage.csv');quotes=pd.read_csv(folders['portfolio']/'market_quote_audit.csv')
    if (len(coverage)!=257 or not coverage.signal_date.lt(coverage.risk_date).all()
            or not coverage.maximum_exposure_date.lt(coverage.risk_date).all()
            or not coverage.latest_factor_return_date.lt(coverage.risk_date).all()
            or not coverage.risk_date.lt(coverage.trade_date).all() or quotes.unverified_target_quotes.sum()!=0):
        raise ValueError('Portfolio binding has missing or noncausal inputs')
    if coverage.minimum_feature_coverage.min()<.8:raise ValueError('Some target dates lack the prespecified feature coverage')
    official=folders['portfolio']/'official.csv';old=ENHANCEMENT/'data/csi1000-stability-inputs-v2'
    if digest(official)!=json.loads((old/'manifest.json').read_text())['files']['official.csv']:
        raise ValueError('The official reference changed')
    for label,records in [('native_rank_audit.csv',rank_checks),('independent_label_audit.csv',label_checks),
                          ('training_cutoff_audit.csv',training),('risk_clock_audit.csv',risk_checks)]:
        pd.DataFrame(records).to_csv(public/label,index=False)
    for key,name in [('features','label_audit.csv'),('features','cross_year_audit.csv'),('features','missing_label_reasons.csv'),
                     ('risk','input_quality.csv'),('portfolio','coverage.csv'),('portfolio','market_quote_audit.csv'),
                     ('benchmark','legacy_weight_difference.csv')]:copy2(folders[key]/name,public/f'{key}_{name}')
    receipt=dict(scope='static_conditional_research_input_release',research_inputs_sealed=True,
        formal_trading_admission=False,production_approved=False,holdout_accessed=False,strategy_outcomes_read=False,
        test_data_remain_sealed=True,source_release_sha256=digest(SOURCE/'release.json'),
        component_manifests={key:digest(folder/'manifest.json') for key,folder in folders.items()},
        feature_rows=sum(r['rows'] for r in rank_checks),paired_labels=sum(r['paired_labels'] for r in label_checks),
        factor_count=len(names),minimum_factor_eigenvalue=minimum_eigenvalue,
        risk_stock_rows=sum(r['rows'] for r in risk_checks),target_stock_rows=257000,
        unverified_required_benchmark_prices=manifests['benchmark']['unverified_required_prices'],
        minimum_feature_coverage=float(coverage.minimum_feature_coverage.min()),
        source_unconfirmed_connections_retained=source['acceptance']['unconfirmed_connections'],
        value_style_excluded_for_missing_PIT_proof=True,
        legacy_results_are_current_validation=False,fresh_models_required=True,
        frozen_strategy_valuation_coverage_verified=False,
        final_strategy_test_allowed=False,
        remaining_before_final_strategy_test=['retrain on this sealed version','verify frozen orders and carried-position valuations',
            'pass development strategy acceptance','freeze final protocol and follow reserved-period access policy'],
        source_accounting_basis=source['corporate_action_basis'],
        checker_sha256=digest(Path(__file__)))
    write(public/'receipt.json',receipt)
    write(public/'manifest.json',dict(scope='public_derived_data_integrity_evidence',holdout_accessed=False,
        files={p.name:digest(p) for p in public.iterdir() if p.is_file()}))
    if seal:
        if (root/'release.json').exists():raise ValueError('A sealed release cannot be overwritten')
        write(root/'release.json',{**receipt,'public_evidence_manifest_sha256':digest(public/'manifest.json')})
    print(json.dumps({k:receipt[k] for k in ['research_inputs_sealed','feature_rows','paired_labels','target_stock_rows','final_strategy_test_allowed']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--public-output',type=Path,required=True);p.add_argument('--seal',action='store_true')
    a=p.parse_args();verify(a.root,a.public_output,a.seal)
