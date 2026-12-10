"""Freeze all-share, past-only quote features and separately matured five-open outcomes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from index_paths import ENHANCEMENT

NAME='final-quote-supervised-features-20261210-v1'
PANEL=ENHANCEMENT/'data/causal-adjusted-quotes-20261210-v1'
PUB=ENHANCEMENT/'analysis'/NAME
OUT=ENHANCEMENT/'data'/NAME
PIN='23da6adfcc5e1d41458c0a63fe21807c4b9f6da1170d2ab52db40604c366c42d'
NAMES=['minus_log_C_C5','log_C_C20','log_C_C60','log_C20_C120','log_C_C252',
       'std_return20','std_return60','std_return120','downside_rms60','mean_range_over_close20',
       'signed_path_efficiency60','mean_log_close_open5','mean_log_open_previous_mark20',
       'log_ADV20_CNY','log_ADV20_ADV60','mean_Amihud20','close_over_max252_minus_one','vol20_over_120']
COLS=[f'x{i:02d}' for i in range(1,19)]
FIELDS=['security_id','trade_date','available_date','adjusted_mark_close','adjusted_open','adjusted_high','adjusted_low',
        'adjusted_close','amount','reference_proxy_return','adjustment_segment','adjustment_linked','is_st',
        'observed_trade','execution_eligible','price_treatment']
PROTOCOL=dict(scope='All share identifiers in the frozen adjusted 2014–2024 source. Output 2016–2024; 2014–2015 for lookback.',
    features=dict(zip(COLS,NAMES)),clock='Feature is the prior exchange close. Every observation in X must have available_date <= the following exchange session. Length gate requires 253 consecutive positive marks and 252 comparable reference links all in one segment.',
    eligibility='Security must have a source row at the feature close. Current ST unknown/positive, delayed receipt, disputed price, incomplete history or broken segment excludes X. Older disputed observations invalidate the continuous history. Older ST status does not exclude its otherwise valid price history. Include all eligible securities independently of future trading.',
    missing='Finite, eligible observations ranked separately by date and feature with average tie rank and 2*(rank-1)/(n-1)-1. Singleton, missing and constant ranks are neutral zero. Ineligible X fields are null. A bitmask records original feature availability. No cross-date fill.',
    definitions='C is adjusted mark close. Price ratios and trend path use natural logs. Volatility is sample SD of daily simple proxy returns; downside rms averages min(return,0)^2 over all 60 sessions. Intraday and range use observed eligible adjusted OHLC only. ADV uses disclosed nonnegative CNY traded amount; zero amount makes the Amihud observation undefined. Every rolling window requires all observations; zero denominator yields missing.',
    anchors='Train on first exchange session of each W-SUN week. Predict on all frozen 2020–2024 benchmark decision dates. The partial inception week 2020-01-02 and midweek 2024-08-07 are prediction-only. Feature universe is based solely on preceding session rows.',
    labels='Five exchange sessions strictly after entry, adjusted_open(exit)/adjusted_open(entry)-1. Both endpoints require true observed/executable quotes from same segment with timely receipts. Known on next session after exit. Unknown or beyond 2024 boundary is missing. Y never screens X. Only training anchors with known raw label and eligible X receive target; clip to linear cross-sectional 1%/99% and subtract clipped sample mean. Fit requires label_known < fit date.',
    units='CNY and dimensionless returns. The price-only reference proxy is not actual dividend-reinvested portfolio wealth.',
    holdout_accessed=False)


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def write(path,obj):
    with path.open('x') as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')


def clock(dates):
    dates=pd.DatetimeIndex(dates)
    anchors=dates[~dates.to_period('W-SUN').duplicated()]
    pred=set(anchors[anchors.year>=2020])|{pd.Timestamp('2020-01-02'),pd.Timestamp('2024-08-07')}
    return set(anchors),pred


def calculate(t,idx,ids,decision,anchors,pred):
    # Dense matrices exist only for this date window and security batch.
    d=idx.get_indexer(pd.DatetimeIndex(t['trade_date'].to_numpy()))
    s=ids.get_indexer(t['security_id'].to_pylist())
    assert (d>=0).all() and (s>=0).all()
    dimensions=(len(idx),len(ids))
    offsets=d*len(ids)+s
    assert np.unique(offsets).size==len(offsets)
    def grid(values):
        z=np.full(dimensions,np.nan);z[d,s]=values
        return pd.DataFrame(z)
    def field(key):return grid(t[key].to_numpy(zero_copy_only=False))
    original=field('adjusted_mark_close')
    present=grid(np.ones(len(t))).notna()
    available=pd.DatetimeIndex(t['available_date'].to_numpy())
    timely=grid((d+1<len(idx))&(available<=idx[np.minimum(d+1,len(idx)-1)])).eq(1)
    disputed=grid(pc.starts_with(t['price_treatment'],'disputed').to_numpy(zero_copy_only=False)).eq(1)
    seg=field('adjustment_segment')
    mark=original.where(timely & ~disputed & original.gt(0))
    ret=field('reference_proxy_return').where(timely & ~disputed)
    linked=field('adjustment_linked').eq(1)&seg.eq(seg.shift())&ret.gt(-1)&np.isfinite(ret)
    st=field('is_st')
    history=mark.rolling(253).count().eq(253)&linked.rolling(252).sum().eq(252)
    good=timely & ~disputed & st.eq(0) & history
    real=field('observed_trade').eq(1)&field('execution_eligible').eq(1)&timely&~disputed
    o=field('adjusted_open').where(real);o=o.where(o>0)
    c=field('adjusted_close').where(real);hi=field('adjusted_high').where(real);lo=field('adjusted_low').where(real)
    amount=field('amount').where(timely&~disputed);amount=amount.where(amount.ge(0))
    ret=ret.where(linked)
    logr=np.log1p(ret);lm=np.log(mark);v20=ret.rolling(20).std();v120=ret.rolling(120).std()
    adv20=amount.rolling(20).mean();adv60=amount.rolling(60).mean()
    safe_log=lambda x:np.log(x.where(x>0))
    def sample(x,positions):return x.to_numpy()[positions].flatten()
    entry=idx.get_indexer(decision);f=entry-1
    assert (f>=0).all()
    raw=[-(lm-lm.shift(5)),lm-lm.shift(20),lm-lm.shift(60),lm.shift(20)-lm.shift(120),
         lm-lm.shift(252),v20,ret.rolling(60).std(),v120,np.sqrt(ret.clip(upper=0).pow(2).rolling(60).mean()),
         ((hi-lo)/c).rolling(20).mean(),logr.rolling(60).sum()/logr.abs().rolling(60).sum(),
         safe_log(c/o).rolling(5).mean(),safe_log(o/mark.shift()).rolling(20).mean(),safe_log(adv20),
         safe_log(adv20/adv60),(ret.abs()/amount.where(amount.gt(0))).rolling(20).mean(),
         mark/mark.rolling(252).max()-1,v20/v120]
    day=np.repeat(decision.strftime('%Y-%m-%d'),len(ids))
    result=pd.DataFrame({'trade_date':day,'feature_date':np.repeat(idx[f].strftime('%Y-%m-%d'),len(ids)),
        'security_id':np.tile(ids,len(entry)),'is_train_anchor':np.repeat(decision.isin(anchors),len(ids)),
        'is_prediction_decision':np.repeat(decision.isin(pred),len(ids)),'x_eligible':sample(good,f)})
    result['x_reason']=np.select([~sample(timely,f),sample(disputed,f),np.isnan(sample(st,f)),sample(st,f)!=0,
        ~sample(history,f)],['delayed_quote','disputed_quote','unknown_ST','ST','insufficient_comparable_history'],default='eligible')
    for name,val in zip(COLS,raw):
        result[name]=sample(val,f)
    # Endpoints are independent from signal eligibility. No forward fields enter rank or eligibility.
    exitidx=entry+5;known=entry+6;bounded=known<len(idx)
    clipped=np.minimum(exitidx,len(idx)-1)
    entry_open=sample(o,entry);exit_open=sample(o,clipped)
    se=sample(seg,entry);sx=sample(seg,clipped)
    result['entry_observed']=sample(real,entry)&np.isfinite(entry_open)
    result['exit_observed']=np.repeat(exitidx<len(idx),len(ids))&sample(real,clipped)&np.isfinite(exit_open)
    result['label_exit']=np.repeat([idx[i].date().isoformat() if i<len(idx) else None for i in exitidx],len(ids))
    result['label_known']=np.repeat([idx[i].date().isoformat() if i<len(idx) else None for i in known],len(ids))
    result['label_reason']=np.select([~np.repeat(bounded,len(ids)),~result.entry_observed,~result.exit_observed,
           ~np.isfinite(se)|(sx!=se)],['right_censored','entry_unavailable','exit_unavailable','segment_break'],default='complete')
    result['open5d']=np.where(result.label_reason.eq('complete'),exit_open/entry_open-1,np.nan)
    result.loc[result.open5d.isna(),'label_known']=None
    return result.loc[sample(present,f)].reset_index(drop=True)


def rank_and_label(frame):
    g=frame.x_eligible
    valid=frame.loc[g,COLS].replace([np.inf,-np.inf],np.nan)
    flags=valid.notna()
    frame['feature_valid_mask']=np.uint32(0)
    frame.loc[g,'feature_valid_mask']=(flags.to_numpy(np.uint32)@(1<<np.arange(18,dtype=np.uint32)))
    groups=valid.groupby(frame.loc[g,'trade_date'])
    rank=2*(groups.rank(method='average')-1)/(groups.transform('count')-1)-1
    frame[COLS]=np.nan
    frame.loc[g,COLS]=rank.fillna(0)
    y=frame.x_eligible & frame.is_train_anchor & frame.open5d.notna()
    Y=frame.loc[y,'open5d'];dates=frame.loc[y,'trade_date']
    quant=Y.groupby(dates).quantile([.01,.99]).unstack()
    clipped=Y.clip(dates.map(quant[.01]),dates.map(quant[.99]))
    frame['target']=np.nan;frame.loc[y,'target']=clipped-clipped.groupby(dates).transform('mean')
    return frame,flags.sum().astype(int).to_dict()


def build():
    if PUB.exists() or OUT.exists():raise FileExistsError('Fresh output required')
    PUB.mkdir(parents=True);OUT.mkdir(parents=True)
    write(PUB/'protocol.json',PROTOCOL)
    manifest_path=PANEL/'manifest.json'
    if digest(manifest_path)!=PIN:raise ValueError('Changed quote manifest')
    mf=json.loads(manifest_path.read_text())
    src={i['year']:i['sha256'] for i in mf['years'] if 2014<=i['year']<=2024}
    assert set(src)==set(range(2014,2025))
    paths={year:PANEL/f'year={year}/data.parquet' for year in src}
    sessions=[]
    for year,path in paths.items():
        assert digest(path)==src[year]
        dates=pc.unique(pq.ParquetFile(path).read(columns=['trade_date'])['trade_date'])
        assert all(v.year==year for v in dates.to_pylist())
        sessions.extend(dates.to_pylist())
    calendar=pd.DatetimeIndex(sorted(sessions))
    assert calendar.is_unique and calendar.max()==pd.Timestamp('2024-12-31')
    anchors,pred=clock(calendar)
    assert len(pred)==257 and pred-anchors=={pd.Timestamp('2020-01-02'),pd.Timestamp('2024-08-07')}
    decisions=pd.DatetimeIndex(sorted(a for a in anchors|pred if a.year>=2016))
    sources={};audits=[];cover=[];outpins={};cache={}
    for year in range(2016,2025):
        entry=decisions[decisions.year==year]
        index=calendar[calendar.get_loc(entry[0])-253:calendar.get_loc(entry[-1])+7]
        cache={k:v for k,v in cache.items() if k in index.year}
        for y in np.unique(index.year):
            if y not in cache:cache[y]=pq.ParquetFile(paths[y]).read(columns=FIELDS)
        tab=pa.concat_tables([cache[y] for y in sorted(cache)])
        window=pc.and_(pc.greater_equal(tab['trade_date'],index[0].to_pydatetime()),pc.less_equal(tab['trade_date'],index[-1].to_pydatetime()))
        tab=tab.filter(window)
        ids=pd.Index(sorted(pc.unique(tab['security_id']).to_pylist()))
        # Sort once by stable ID so each batch is a contiguous Arrow slice.
        tab=tab.sort_by([('security_id','ascending')])
        counts=pc.value_counts(tab['security_id'])
        byid=dict(zip(counts.field('values').to_pylist(),counts.field('counts').to_pylist()))
        ends=np.r_[0,np.cumsum([byid[key] for key in ids])]
        batches=[]
        for start in range(0,len(ids),128):
            stop=min(start+128,len(ids))
            batches.append(calculate(tab.slice(int(ends[start]),int(ends[stop]-ends[start])),index,ids[start:stop],entry,anchors,pred))
        frame,coverage=rank_and_label(pd.concat(batches,ignore_index=True))
        frame=frame.sort_values(['trade_date','security_id'],ignore_index=True)
        assert not frame.duplicated(['trade_date','security_id']).any()
        assert frame.feature_date.lt(frame.trade_date).all() and frame.x_reason.eq('eligible').equals(frame.x_eligible)
        observed=frame.open5d.notna()
        assert frame.loc[observed,'label_known'].gt(frame.loc[observed,'label_exit']).all()
        assert frame.loc[observed,'label_known'].le('2024-12-31').all()
        assert frame.loc[frame.x_eligible,COLS].abs().max().max()<=1 and frame.loc[~frame.x_eligible,COLS].isna().all(axis=None)
        assert frame.loc[frame.x_eligible,COLS].notna().all(axis=None)
        assert frame.groupby('trade_date').target.mean().abs().max()<1e-12
        out=OUT/f'year={year}/part.parquet';out.parent.mkdir()
        frame.to_parquet(out,index=False,compression='zstd')
        outpins[str(out.relative_to(OUT))]=digest(out)
        for day,g in frame.groupby('trade_date'):
            audits.append(dict(trade_date=day,feature_date=g.feature_date.iat[0],rows=len(g),eligible=int(g.x_eligible.sum()),
                labels=int(g.open5d.notna().sum()),train_targets=int(g.target.notna().sum()),
                train_anchor=bool(g.is_train_anchor.iat[0]),prediction=bool(g.is_prediction_decision.iat[0]),
                **{'x_'+k:int(v) for k,v in g.x_reason.value_counts().items()},
                **{'y_'+k:int(v) for k,v in g.label_reason.value_counts().items()}))
        cover.append(dict(year=year,eligible=int(frame.x_eligible.sum()),**coverage))
        print(year,len(frame),'rows',coverage,flush=True)
        del batches,tab,frame
    quality=pd.DataFrame(audits).fillna(0)
    quality.to_csv(PUB/'decision_quality.csv',index=False)
    pd.DataFrame(cover).to_csv(PUB/'feature_coverage.csv',index=False)
    public={p.name:digest(p) for p in sorted(PUB.iterdir())}
    write(PUB/'manifest.json',dict(protocol='final_quote_supervised_features_v1',passed=True,holdout_accessed=False,
        first=quality.trade_date.min(),last=quality.trade_date.max(),rows=int(quality.rows.sum()),x_eligible=int(quality.eligible.sum()),
        train_targets=int(quality.train_targets.sum()),decisions=len(quality),training_anchors=int(quality.train_anchor.sum()),
        prediction_decisions=int(quality.prediction.sum()),feature_columns=COLS,files_sha256=public,private_files_sha256=outpins,
        source_manifest_sha256=PIN,source_years_sha256=src,code_sha256=digest(Path(__file__))))
    check()


def check():
    m=json.loads((PUB/'manifest.json').read_text())
    assert m['source_manifest_sha256']==PIN and m['prediction_decisions']==257 and not m['holdout_accessed']
    assert m['code_sha256']==digest(Path(__file__))
    for n,h in m['files_sha256'].items():assert digest(PUB/n)==h
    quality=pd.read_csv(PUB/'decision_quality.csv')
    assert quality.rows.sum()==m['rows'] and quality.eligible.sum()==m['x_eligible'] and quality.train_targets.sum()==m['train_targets']
    for day in ['2020-01-02','2024-08-07']:
        row=quality.set_index('trade_date').loc[day]
        assert row.prediction and not row.train_anchor and row.train_targets==0
    assert set(m['source_years_sha256'])==set(map(str,range(2014,2025)))
    print('PASS',m['rows'],m['training_anchors'],m['prediction_decisions'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    if parser.parse_args().check:check()
    else:build()
