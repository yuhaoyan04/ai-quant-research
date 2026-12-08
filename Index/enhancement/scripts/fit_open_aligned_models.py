"""Fit execution-aligned price models using point-in-time all-market training cohorts."""

import argparse
import json
from pathlib import Path
from shutil import copy2
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from index_build.sources import digest
from index_build.online_blend import open_horizon_return
from index_build.signal_transforms import centered_ranks
from index_build.training_clock import training_mask,verified_price_history
from index_build.data_release import require_native_release
from enhancement_families import active_weights,exposures_capped
from index_paths import INDEX,ENHANCEMENT


STOCKS=INDEX.parent/'A-Share/data/processed'
PREPARED=STOCKS/'a_share_seasoned_inputs_repaired_v24'
HISTORY=STOCKS/'a_share_audited_research_v60/history.parquet'
FEATURES=['momentum_5d','momentum_20d','momentum_60d','momentum_120d','momentum_252d_skip21d',
    'momentum_accel_20_60d','volatility_20d','volatility_60d','downside_volatility_60d',
    'market_beta_60d','market_residual_vol_60d','max_return_20d','amihud_20d','amount_mean_20d',
    'turnover_surprise_20d','reversal_overnight_1d','reversal_intraday_1d','momentum_quality_60d']


def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def source_manifest():
    m=json.loads((PREPARED/'manifest.json').read_text())
    frozen=json.loads((STOCKS/'a_share_framework_transfer_scores_repaired_v24/manifest.json').read_text())
    if (m['holdout_materialized'] or any(int(y)>=2025 for y in m['partitions'])
            or digest(PREPARED/'manifest.json')!=frozen['prepared_manifest_sha256']):
        raise ValueError('Expected the unchanged, seasoned pre-2025 feature cohort')
    return m


def feature_path(m,year):
    info=m['partitions'][str(year)]['files']['rankx'];p=PREPARED/info['path']
    if digest(p)!=info['sha256']:raise ValueError(f'Changed point-in-time features: {year}')
    return p


def prepare(output):
    if output.exists():raise ValueError('Use a new label cache directory')
    output.mkdir(parents=True);m=source_manifest()
    release=HISTORY.with_name('release.json');r=json.loads(release.read_text())
    expected=r['files']['data/processed/a_share_audited_research_v60/history.parquet']
    if digest(HISTORY)!=expected:raise ValueError('Audited history changed')
    from sweep_index_enhancement import PANEL
    calendar=pd.Index(pd.read_csv(PANEL/'calendar.csv',dtype=str).trade_date)
    calendar=calendar[(calendar>='2015-01-01')&(calendar<='2024-12-31')]
    events=pd.read_parquet(HISTORY,columns=['security_id','trade_date','qfq_status'],filters=[
        ('trade_date','>=',datetime(2015,1,1)),('trade_date','<',datetime(2025,1,1)),
        ('canonical_security_day','=',True),('qfq_status','=','unconfirmed_action_break')])
    events['trade_date']=events.trade_date.astype(str).str[:10]
    events.to_csv(output/'price_link_events.csv',index=False)
    pd.DataFrame({'trade_date':calendar}).to_csv(output/'price_calendar.csv',index=False)
    counts=[];sources={str(PREPARED/'manifest.json'):digest(PREPARED/'manifest.json'),str(release):digest(release)}
    for year in range(2017,2024):
        path=feature_path(m,year);sources[str(path)]=digest(path)
        frame=pd.read_parquet(path,columns=['security_id','trade_date','available_date',*FEATURES])
        frame['trade_date']=frame.trade_date.astype(str);frame['available_date']=frame.available_date.astype(str)
        source_rows=len(frame)
        verified=verified_price_history(frame.security_id,frame.trade_date,events,calendar,252)
        frame=frame.loc[verified].copy()
        # Original daily ranks preserve ordering among verified rows. Rerank the
        # verified current cohort before inspecting any forward-label availability.
        ranks=frame.groupby('trade_date')[FEATURES].rank(pct=True)
        frame[FEATURES]=2*(ranks-ranks.groupby(frame.trade_date).transform('mean'))
        days=calendar[(calendar>=f'{year}-01-01')&(calendar<f'{year+1}-01-01')]
        raw=pd.read_parquet(HISTORY,columns=['security_id','trade_date','qfq_return_1d','qfq_status',
            'trade_status','observed_trade','open','pre_close'],filters=[('trade_date','>=',datetime(year,1,1)),
                ('trade_date','<',datetime(year+1,1,1)),('canonical_security_day','=',True)])
        raw['trade_date']=raw.trade_date.astype(str).str[:10]
        wide={c:raw.pivot(index='trade_date',columns='security_id',values=c).reindex(days)
              for c in ['qfq_return_1d','qfq_status','trade_status','observed_trade','open','pre_close']}
        halted=wide['qfq_status'].eq('no_trade')&wide['trade_status'].eq(0)
        valid=(wide['qfq_status'].eq('linked')&np.isfinite(wide['qfq_return_1d']))|halted
        matrices=[(1+wide['qfq_return_1d']).where(~halted,1.).to_numpy(),
                  (wide['open']/wide['pre_close']).to_numpy(),valid.to_numpy(),wide['observed_trade'].eq(True).to_numpy()]
        label=np.full(matrices[0].shape,np.nan);entry=np.full(len(days),'',dtype=object)
        end=entry.copy();known=entry.copy()
        for i in range(len(days)-8):
            start=i+2;stop=i+8
            label[i]=open_horizon_return(*[v[start:stop] for v in matrices])
            entry[i],end[i],known[i]=days[start],days[stop-1],days[stop]
        row=days.get_indexer(frame.trade_date);col=wide['open'].columns.get_indexer(frame.security_id)
        if (row<0).any() or (col<0).any():raise ValueError('Feature keys absent from the audited year')
        frame['label']=label[row,col];frame['entry_date']=entry[row]
        frame['label_end']=end[row];frame['label_known_date']=known[row]
        frame['rank_label']=np.nan
        for _,indices in frame.groupby('trade_date',sort=False).groups.items():
            y=frame.loc[indices,'label'];good=y.notna()
            ranks=y[good].rank(pct=True);frame.loc[ranks.index,'rank_label']=2*(ranks-ranks.mean())
        if not np.isfinite(frame[FEATURES]).all(axis=None):raise ValueError('Prepared feature transformation is incomplete')
        if frame.trade_date.max()>=f'{year+1}-01-01':raise ValueError('Year boundary crossed')
        frame[FEATURES]=frame[FEATURES].astype(np.float32)
        frame.to_parquet(output/f'{year}.parquet',index=False)
        counts.append(dict(year=year,source_feature_rows=source_rows,feature_rows=len(frame),
            excluded_uncertain_history=source_rows-len(frame),securities=int(frame.security_id.nunique()),
            finite_labels=int(frame.label.notna().sum()),last_label_known=frame.label_known_date.max(),
            features_normalized_before_new_label_filter=True,training_universe='historical_all_market_not_future_index_members'))
        print(f'Prepared {year}: {len(frame):,} all-market feature rows, {frame.label.notna().sum():,} open-lag2 labels',flush=True)
    pd.DataFrame(counts).to_csv(output/'label_audit.csv',index=False)
    write(output/'manifest.json',dict(scope='all_market_development_open_lag2_labels',holdout_accessed=False,
        entry_lag_sessions=2,horizon_sessions=5,availability_lag_sessions=1,features=FEATURES,
        source_sha256=sources,files={p.name:digest(p) for p in sorted(output.glob('*')) if p.is_file()}))


def fit(dataset,inputs,output,spec,target='open'):
    if output.exists():raise ValueError('Use a new model/input directory')
    d=json.loads((dataset/'manifest.json').read_text());native=d.get('feature_value_source')=='native_v60'
    if target!='open' and not native:raise ValueError('Close labels require the sealed native paired-label dataset')
    if native:
        require_native_release(dataset,inputs)
    m=None if native else source_manifest()
    output.mkdir(parents=True)
    if d['holdout_accessed']:raise ValueError('Test data are forbidden')
    for name,expected in d['files'].items():
        if digest(dataset/name)!=expected:raise ValueError(f'Changed training cache {name}')
    cfg=json.loads(spec.read_text());parent=json.loads((inputs/'manifest.json').read_text())
    if native and any(parent.get(key)!=d.get(key) for key in ['source_release_sha256','raw_source_manifest_sha256']):
        raise ValueError('Native features, risk and execution inputs must use one release')
    if cfg['open_aligned_models']['features']!=FEATURES:raise ValueError('Configured feature order differs')
    events=pd.read_csv(dataset/'price_link_events.csv')
    price_calendar=pd.read_csv(dataset/'price_calendar.csv').trade_date.to_numpy()
    if parent['holdout_accessed'] or parent['last']>'2024-12-31':raise ValueError('Development inputs only')
    for name,expected in parent['files'].items():
        if digest(inputs/name)!=expected:raise ValueError(f'Changed research cache {name}')
        if name!='contexts.parquet':copy2(inputs/name,output/name)
    write(output/'fit_protocol.json',dict(spec_sha256=digest(spec),dataset_manifest_sha256=digest(dataset/'manifest.json'),
        prepared_manifest_sha256=digest(dataset/'manifest.json') if native else digest(PREPARED/'manifest.json'),
        native_v60_inputs=native,label_target=target,runner_sha256=digest(Path(__file__)),
        code_sha256={str(path):digest(path) for path in [
            Path(__import__('index_build.training_clock',fromlist=['x']).__file__),
            Path(__import__('index_build.signal_transforms',fromlist=['x']).__file__),
            Path(__import__('index_build.online_blend',fromlist=['x']).__file__)]},
        model_settings=cfg['open_aligned_models'],holdout_accessed=False))
    context=pd.read_parquet(inputs/'contexts.parquet');coverage=pd.read_csv(inputs/'coverage.csv')
    blocks=dict(iter(context.groupby('trade_date',sort=True)))
    train={year:pd.read_parquet(dataset/f'{year}.parquet') for year in range(2017,2024)}
    (output/'models').mkdir();forecasts={};fit_audit=[];prediction_audit=[];static={}
    for year in range(2020,2025):
        cutoff=f'{year}-01-01';past=pd.concat([train[y] for y in range(year-3,year)],ignore_index=True)
        mask=training_mask(past.trade_date,past.label_known_date,past.available_date,past.entry_date,cutoff)
        target_column='rank_label' if target=='open' else 'rank_close_label'
        mask &= past[target_column].notna().to_numpy()
        sample=past.loc[mask];x=sample[FEATURES].to_numpy(dtype=float);y=sample[target_column].to_numpy()
        weight=sample.trade_date.map(1/sample.groupby('trade_date').size()).to_numpy()
        models={'ridge':Ridge(alpha=cfg['open_aligned_models']['ridge_penalty_per_unit_weight']*weight.sum()),
                'hgb':HistGradientBoostingRegressor(**cfg['open_aligned_models']['hgb'])}
        with threadpool_limits(limits=4):
            for name,model in models.items():
                model.fit(x,y,sample_weight=weight)
                if year==2020:static[name]=model
                model_path=output/'models'/f'{name}-{year}.joblib';joblib.dump(model,model_path)
                fit_audit.append(dict(model=name,fit_date=cutoff,first_feature=sample.trade_date.min(),
                    last_feature=sample.trade_date.max(),last_label_known=sample.label_known_date.max(),
                    last_feature_available=sample.available_date.max(),rows=len(sample),
                    dates=int(sample.trade_date.nunique()),securities=int(sample.security_id.nunique()),model_sha256=digest(model_path)))
                print(f'Fitted {name} at {cutoff}: {len(sample):,} rows, last label known {sample.label_known_date.max()}',flush=True)
        requests=coverage.loc[coverage.trade_date.str.startswith(str(year))]
        feature_parts=[]
        for signal_year in sorted(requests.signal_date.str[:4].unique()):
            path=dataset/f'{signal_year}.parquet' if native else feature_path(m,int(signal_year))
            stamps=[s if native else pd.Timestamp(s).date() for s in requests.signal_date if s.startswith(signal_year)]
            feature_parts.append(pd.read_parquet(path,columns=['security_id','trade_date','available_date',*FEATURES],
                                                 filters=[('trade_date','in',stamps)]))
        features=pd.concat(feature_parts,ignore_index=True)
        features['trade_date']=features.trade_date.astype(str);features['available_date']=features.available_date.astype(str)
        if not native:
            verified=verified_price_history(features.security_id,features.trade_date,events,price_calendar,252)
            features=features.loc[verified].copy()
            ranks=features.groupby('trade_date')[FEATURES].rank(pct=True)
            features[FEATURES]=2*(ranks-ranks.groupby(features.trade_date).transform('mean'))
        for request in requests.itertuples(index=False):
            f=features.loc[features.trade_date.eq(request.signal_date)].set_index('security_id',verify_integrity=True)
            f=f.loc[f.available_date.lt(request.trade_date)]
            if not cutoff<request.trade_date:raise ValueError('Model fitting did not precede the order')
            ids=pd.Index(blocks[request.trade_date].security_id);scores={}
            with threadpool_limits(limits=4):
                for name in ['ridge','hgb']:
                    for method,model in [('static',static[name]),('rolling',models[name])]:
                        prediction=pd.Series(model.predict(f[FEATURES].to_numpy()),index=f.index)
                        scores[f'{name}_{method}']=prediction.reindex(ids).to_numpy()
            forecasts[request.trade_date]=pd.DataFrame(scores,index=ids)
            prediction_audit.append(dict(trade_date=request.trade_date,signal_date=request.signal_date,
                static_fit_date='2020-01-01',rolling_fit_date=cutoff,
                static_prediction_available_date=max('2020-01-01',f.available_date.max()),
                rolling_prediction_available_date=max(cutoff,f.available_date.max()),
                max_feature_available=f.available_date.max(),prediction_coverage=float(np.isfinite(forecasts[request.trade_date]).mean().min())))
        del x,y,past,sample
    history={};panels=[]
    for day,f in blocks.items():
        f=f.copy();q=forecasts[day].apply(lambda s:centered_ranks(s),axis=0)
        week=pd.Timestamp(day).to_period('W-SUN');earlier=[w for w in history if w<week]
        before=history[max(earlier)].reindex(q.index).fillna(0) if earlier else q
        smooth=(q.to_numpy()+before.to_numpy())/2;history.setdefault(week,q)
        b=f.benchmark_weight.to_numpy();g=f.industry.to_numpy();h=g[:,None]==np.unique(g);beta=f.raw_beta.to_numpy()
        ready=(coverage.loc[coverage.trade_date.eq(day),'minimum_feature_coverage' if native else 'minimum_score_coverage'].item()>=.8
               and np.isfinite(forecasts[day]).mean().min()>=.8)
        for i,name in enumerate(q.columns):
            value=smooth[:,i];tail=np.sign(value)*np.maximum(np.abs(value)-.6,0.)
            aim=exposures_capped(active_weights(tail,b,g),h,beta) if ready else np.zeros(len(b))
            f[f'aim_{target}_{name}']=aim
            if name.endswith('rolling') and not native:
                f[f'aim_ensemble_open_{name}']=exposures_capped((f.aim_equal_four.to_numpy()+aim)/2,h,beta)
        panels.append(f)
    pd.concat(panels,ignore_index=True).to_parquet(output/'contexts.parquet',index=False)
    pd.DataFrame(fit_audit).to_csv(output/'annual_fit_audit.csv',index=False)
    pd.DataFrame(prediction_audit).to_csv(output/'prediction_audit.csv',index=False)
    copy2(dataset/'label_audit.csv',output/'open_label_audit.csv')
    model_hashes={str(p.relative_to(output)):digest(p) for p in (output/'models').glob('*')}
    write(output/'manifest.json',{**parent,'scope':f'{target}_lag2_annual_price_models','label_target':target,'holdout_accessed':False,
        'parent_manifest_sha256':digest(inputs/'manifest.json'),'training_dataset_sha256':digest(dataset/'manifest.json'),
        'models':model_hashes,'files':{p.name:digest(p) for p in sorted(output.glob('*')) if p.is_file()}})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true')
    p.add_argument('--dataset',type=Path);p.add_argument('--inputs',type=Path);p.add_argument('--spec',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--target',choices=['open','close'],default='open');a=p.parse_args()
    if a.prepare:prepare(a.output)
    else:fit(a.dataset,a.inputs,a.output,a.spec,a.target)
