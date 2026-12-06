"""Prepare only the frozen recipe's X, causal risk, endpoint labels and scores."""
import argparse,json
from pathlib import Path
import joblib,numpy as np,pandas as pd,pyarrow as pa,yaml
from scipy.stats import rankdata
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
from quant_research.holdout_authorization import evaluation_scope
from quant_research.close1d_preprocessing import screen_signal_rows,impute_screened_day,transform_day
from quant_research.close1d_baselines import daily_slices
from quant_research.execution_timeline import scheduled_returns
from quant_research.listing_status import read_listing_notices,restrictions_at
from fit_rich_factor_study import write_json
P=ROOT/'data/processed/a_share_final_holdout_v66'
CONFIG=ROOT/'config/final_holdout_v66.yaml'


def prepare():
    evaluation_scope(CONFIG,'2025-01-02','2026-11-25')
    d=P/'daily';manifest=json.loads((d/'final_manifest.json').read_text())
    for name,sha in manifest['files'].items():assert digest(d/name)==sha
    dest=P/'inputs';dest.mkdir(exist_ok=True)
    if (dest/'manifest.json').exists():return
    names=yaml.safe_load((ROOT/'config/final_factor_columns_v32.yaml').read_text())['factor_columns']
    f=pd.concat([pd.read_parquet(d/f'year={y}/data.parquet') for y in [2024,2025,2026]],ignore_index=True).sort_values(['security_id','session_id'])
    f['sigma']=f.groupby('security_id',sort=False).volatility_60d.transform(lambda x:x.ffill().shift()).fillna(.02)
    f['adv']=f.groupby('security_id',sort=False).amount.transform(lambda x:x.fillna(0).rolling(20,min_periods=1).mean().shift())
    f['valuation_close']=f.close.where(f.observed_trade).groupby(f.security_id,sort=False).ffill().fillna(f.close)
    f=f.loc[f.trade_date.ge('2025-01-01')].copy()
    windows=pd.read_parquet(P/'windows/raw_windows.parquet')
    fields=['security_id','trade_date','decision_quote','low','high','shares','amount','quote_valid','trades_valid','prefix_zero']
    w=windows.loc[windows.clock.eq('close'),fields+['close']].rename(columns={'close':'preclose1455'})
    opening=windows.loc[windows.clock.eq('open'),fields].copy()
    # Daily closes remain official NAV marks; window prices are never substituted.
    raw=f.drop(columns=list(names)).rename(columns={'low':'daily_low','high':'daily_high','amount':'daily_amount','close':'raw_close'})
    raw['close']=raw.valuation_close
    first=pd.read_parquet(ROOT/'data/a_share_full/instrument_coverage.parquet',columns=['instrument_id','first_trade_date']).set_index('instrument_id').first_trade_date
    raw['first_trade_date']=pd.to_datetime(raw.instrument_id.map(first))
    markets=[]
    for clock,win in [('close',w),('open',opening)]:
        a=raw.merge(win,on=['security_id','trade_date'],how='left',validate='one_to_one')
        if clock=='open':a.decision_quote=a.pre_close;a.prefix_zero=False
        else:a.prefix_zero=a.prefix_zero.fillna(False)
        for col in ('quote_valid','trades_valid'):a[col]=a[col].fillna(False)
        a['clock']=clock;markets.append(a)
    market=pd.concat(markets,ignore_index=True).sort_values(['clock','trade_date','security_id'])
    market.to_parquet(P/'market.parquet',index=False)
    # Endpoint labels use one causal scale on daily and minute observations.
    label_source=f[['security_id','trade_date','observed_trade','open','close','qfq_log_scale','qfq_segment_start_session']].merge(
        windows.loc[windows.clock.eq('close'),['security_id','trade_date','close','shares','amount','quote_valid','trades_valid']],
        on=['security_id','trade_date'],how='left',suffixes=('_official','_tail'),validate='one_to_one')
    scale=np.exp(label_source.qfq_log_scale)
    ok=label_source.quote_valid.fillna(False)&label_source.trades_valid.fillna(False)&label_source.shares.gt(0)&label_source.amount.gt(0)
    label_source['official_close']=label_source.close_official*scale
    label_source['open']=label_source.open*scale
    label_source['close']=(label_source.close_tail*scale).where(ok)
    label_source['vwap']=(label_source.amount/label_source.shares*scale).where(ok)
    label_source['segment']=label_source.qfq_segment_start_session
    cal=pd.read_parquet(ROOT/'data/a_share_full/calendar.parquet',columns=['cal_date','is_open'])
    days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(str).eq('1'),'cal_date'])).sort_values()
    labels=scheduled_returns(label_source,days,end_exclusive='2026-11-26')
    labels.to_parquet(P/'labels.parquet',index=False)
    notices=read_listing_notices(P/'sources/notices/listing_notices.csv',pd.Timestamp('2026-11-25').date())
    blocked={day:restrictions_at(notices,day).no_buy for day in pd.to_datetime(f.available_date).dt.date.unique()}
    keep,audit=screen_signal_rows(pa.Table.from_pandas(f),blocked,pd.Timestamp('2026-11-26').date(),
        require_signal_trade=True,first_trade_dates=pd.to_datetime(first),minimum_listing_age_days=30)
    g=f.loc[keep].sort_values(['trade_date','security_id']).copy();n=len(g)
    xraw=np.lib.format.open_memmap(dest/'raw.npy',mode='w+',dtype='float32',shape=(n,61))
    xrank=np.lib.format.open_memmap(dest/'rank.npy',mode='w+',dtype='float32',shape=(n,61));stats=[]
    values=g[names].to_numpy(dtype=float,copy=True)
    for sl in daily_slices(g.trade_date.to_numpy()):
        a=values[sl];missing=int(np.isnan(a).sum());inf=int(np.isinf(a).sum())
        impute_screened_day(a);r,_=transform_day(a);assert np.isfinite(r).all()
        assert not np.isinf(a).any(),'Original v60 raw-risk interface has no infinite inputs; inspect any new domain issue'
        xraw[sl]=a;xrank[sl]=r
        stats.append(dict(trade_date=str(g.trade_date.iloc[sl.start].date()),rows=len(a),missing=missing,infinities=inf))
    xraw.flush();xrank.flush()
    keys=g[['security_id','instrument_id','trade_date','available_date']].merge(labels,on=['security_id','trade_date'],how='left',validate='one_to_one')
    keys.to_parquet(dest/'keys.parquet',index=False);pd.DataFrame(stats).to_csv(dest/'preparation.csv',index=False)
    freeze_plan(dest/'manifest.json',dict(rows=n,factor_columns=names,screening=audit,source_sha256=digest(__file__),holdout_accessed=True,
        daily_release_sha256=digest(d/'final_manifest.json'),window_release_sha256=digest(P/'windows/manifest.json'),
        files={name:digest(dest/name) for name in ['keys.parquet','raw.npy','rank.npy','preparation.csv']},
        market_sha256=digest(P/'market.parquet'),labels_sha256=digest(P/'labels.parquet'),
        missing_targets_filled=False,training_rows_modified=False))
    print('Prepared fixed heldout inputs',n,flush=True)


def predict():
    dest=P/'inputs';m=json.loads((dest/'manifest.json').read_text())
    k=pd.read_parquet(dest/'keys.parquet');x=np.load(dest/'rank.npy',mmap_mode='r')
    slices=list(daily_slices(k.trade_date.to_numpy()));out=P/'predictions';out.mkdir(exist_ok=True)
    if (out/'manifest.json').exists():return
    fit_acceptance=json.loads((P/'fit_acceptance.json').read_text());assert fit_acceptance['models_fitted']==4
    files={}
    for label in ['close5d','open5d']:
        predictions=[]
        for model in ['rf','extratrees']:
            folder=P/'fits'/f'{label}__{model}';r=json.loads((folder/'receipt.json').read_text())
            assert r['last_label_known']<'2025-01-01' and not r['holdout_labels_used']
            assert digest(folder/'model.joblib')==r['model_sha256']
            fit=joblib.load(folder/'model.joblib');pred=fit.predict(x).astype('float32');assert np.isfinite(pred).all()
            np.save(out/f'{label}__{model}.npy',pred);files[f'{label}__{model}.npy']=digest(out/f'{label}__{model}.npy')
            predictions.append(pred)
        ensemble=np.zeros(len(k),dtype='float32')
        for sl in slices:
            ensemble[sl]=np.mean([2*(rankdata(a[sl])-1)/max(1,sl.stop-sl.start-1)-1 for a in predictions],axis=0)
        np.save(out/f'{label}__forest_rank.npy',ensemble);files[f'{label}__forest_rank.npy']=digest(out/f'{label}__forest_rank.npy')
    freeze_plan(out/'manifest.json',dict(files=files,protocol_sha256=digest(CONFIG),fit_acceptance_sha256=digest(P/'fit_acceptance.json'),
        inputs_sha256=digest(dest/'manifest.json'),source_sha256=digest(__file__),holdout_accessed=True,heldout_labels_used=False,
        weights_updated_during_holdout=False))
    print('Frozen four-model forecasts saved',len(k),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','predict']);a=p.parse_args();globals()[a.stage]()
