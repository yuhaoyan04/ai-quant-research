"""Frozen industry-relative stock selection for three prespecified CSI 1000 scores."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from index_build.sources import digest
from index_paths import ENHANCEMENT

NAME = 'csi1000-industry-subsets-20261210-v1'
ALPHA = 'csi1000-causal-alpha-20261210-v1'
RISK = 'fresh-adjusted-risk-20261210-v5'
PANEL = 'causal-adjusted-quotes-20261210-v1'
PINS = {ALPHA:'d3bc713688cf083451a1c45460e8d5f1e5adca9c92c22b29d9cbfbbae6149c81',
        RISK:'78a509419820f9e782db76b5749ae2b88d42012cd9b38f8e0ff96303aae4779f',
        PANEL:'23da6adfcc5e1d41458c0a63fe21807c4b9f6da1170d2ab52db40604c366c42d'}
PROTOCOL = dict(scope='Frozen membership and score input, 2020–2024 retrospective development.',
    candidates=['momentum','trend','causal'],
    momentum='Rank the frozen rank_momentum from the existing alpha release inside the current industry.',
    trend='Signed 60-session sum of log(1 + adjusted reference return) divided by the sum of absolute log returns over the same 60 sessions. All 60 returns, their preceding mark, unchanged segment, and a positive denominator are required.',
    causal='Preserve the exact frozen causal_blend score. Use its raw ordering within the current industry to choose names.',
    ranks='Momentum and trend score = (average ascending rank − 0.5)/n_valid − 0.5, centered within each decision-day industry. A singleton ranks at zero.',
    masks='Among finite raw signals in each decision-day industry take ceil(n_valid/5), with a minimum of one if n_valid>0. Break equal scores by ascending stable security_id; missing values are ineligible. Rank and select before warmup neutralization.',
    timing='Use the frozen prior-close signals, same-day frozen reconstructed basket and v5 prior-session industry. For the trend every daily return must have available_date on or before the immediately following exchange session, and the signal close strictly precedes the decision. Date receipts do not establish a time within the opening session.',
    warmup='Use the first 15 decisions from frozen causal calibration. Momentum and trend output zero in warmup (missing source remains null); score_causal stays bit-exact throughout. The consuming strategy sets all three forecasts to zero on warmup. Diagnostic masks are computed every decision.',
    boundaries=['If n_valid=0 select zero; n_valid=1 selects one; n_valid=5 selects one; n_valid=6 selects two.',
                'At a cutoff tie, the earlier stable security ID is selected. Missing source values do not win a tie.'],
    sources='2019 development history is used only for signal lookbacks. All any-year joins are date-specific. No outcomes, reserved market files, or strategy P&L are read.',
    search=False,reserved_partitions_opened=0)


def write(path,obj):
    with path.open('x') as f:
        json.dump(obj,f,indent=2,ensure_ascii=False)
        f.write('\n')


def checked(path,sha):
    if digest(path)!=sha:
        raise ValueError(f'Source hash mismatch: {path}')
    return path


def sector_rank_and_mask(raw,industry):
    if raw.index.has_duplicates or not raw.index.equals(industry.index) or industry.isna().any():
        raise ValueError('A unique stable ID and known industry are required')
    raw=raw.where(np.isfinite(raw))
    groups=raw.groupby(industry)
    n=groups.transform('count')
    centered=(groups.rank(method='average')-.5)/n.where(n>0)-.5
    ordered=pd.DataFrame(dict(raw=raw.to_numpy(),industry=industry.to_numpy(),security_id=raw.index.to_numpy()),index=range(len(raw)))
    ordered=ordered.dropna(subset='raw').sort_values(['industry','raw','security_id'],ascending=[True,False,True])
    numbered=ordered.groupby('industry',sort=False)
    eligible=(numbered.cumcount() < ((numbered.raw.transform('count')+4)//5))
    mask=pd.Series(raw.index.isin(ordered.loc[eligible,'security_id']),index=raw.index)
    return centered,mask


def efficiency(returns,segments,available):
    dates=pd.DatetimeIndex(returns.index)
    next_session=pd.Series(dates[1:].append(pd.DatetimeIndex([pd.NaT])),index=dates)
    accepted=available.le(next_session,axis=0)
    logret=np.log1p(returns.where(np.isfinite(returns)&returns.gt(-1)&accepted))
    numerator=logret.rolling(60,min_periods=60).sum()
    denominator=logret.abs().rolling(60,min_periods=60).sum()
    return numerator.div(denominator.where(denominator>0)).where(segments.eq(segments.shift(60)))


def build(public,private):
    if public.exists() or private.exists():
        raise FileExistsError('Fresh output paths required')
    public.mkdir(parents=True);private.mkdir(parents=True)
    write(public/'protocol.json',PROTOCOL)
    data=ENHANCEMENT/'data'; analysis=ENHANCEMENT/'analysis'
    manifests={}
    for name,pin in PINS.items():
        root=data if name==PANEL else analysis
        manifests[name]=json.loads(checked(root/name/'manifest.json',pin).read_text())
    a=manifests[ALPHA]
    alpha=pd.read_parquet(checked(data/ALPHA/'scores.parquet',a['scores_sha256']),
                          columns=['trade_date','signal_date','security_id','rank_momentum','causal_blend','score_coverage'])
    cal_weights=checked(analysis/ALPHA/'causal_weights.csv',a['files']['causal_weights.csv'])
    warmup=pd.read_csv(cal_weights).set_index('trade_date').training_weeks.lt(13)
    if warmup.sum()!=15 or not warmup.iloc[:15].all():
        raise ValueError('Warmup differs from frozen controls')
    risk_path=checked(data/RISK/'risk_contexts.pkl',manifests[RISK]['private_interfaces']['risk_contexts']['sha256'])
    with risk_path.open('rb') as f:risk=pickle.load(f)
    ids=alpha.security_id.unique().tolist()
    tables=[];input_years={}
    for r in manifests[PANEL]['years']:
        year=r['year']
        if not 2019<=year<=2024: continue
        p=checked(data/PANEL/f'year={year}/data.parquet',r['sha256'])
        tab=pd.read_parquet(p,columns=['trade_date','available_date','security_id','adjustment_segment','reference_proxy_return'],
                            filters=[('security_id','in',ids)])
        if not tab.trade_date.dt.year.eq(year).all() or tab.trade_date.nunique()!=r['sessions']:
            raise ValueError('Unexpected quote sessions')
        tables.append(tab);input_years[str(year)]=r['sha256']
    bars=pd.concat(tables,ignore_index=True)
    def wide(c):return bars.pivot(index='trade_date',columns='security_id',values=c).sort_index()
    trend=efficiency(wide('reference_proxy_return'),wide('adjustment_segment'),wide('available_date'))
    del bars,tables
    out=[];counts=[]
    for day,block in alpha.groupby('trade_date',sort=True):
        block=block.set_index('security_id',verify_integrity=True).sort_index()
        d=pd.Timestamp(day);stamp=trend.index[trend.index.get_loc(d)-1]
        if len(block)!=1000 or not block.signal_date.eq(str(stamp.date())).all():raise ValueError('Mismatched alpha decision')
        context=risk[day]
        if context['risk_date']!=str(stamp.date()) or context['signal_date']>=context['risk_date']:
            raise ValueError('Mismatched prior industry date')
        ix=pd.Index(context['ids']).get_indexer(block.index)
        if min(ix)<0 or not np.all(context['h'][ix].sum(axis=1)==1):raise ValueError('Unknown industry')
        industry=pd.Series(np.asarray(context['industry_names'])[context['h'][ix].argmax(axis=1)],index=block.index)
        res=pd.DataFrame(dict(trade_date=day,signal_date=str(stamp.date()),industry=industry,warmup=bool(warmup[day])),index=block.index)
        raw_signals=dict(momentum=block.rank_momentum,trend=trend.loc[stamp,block.index],causal=block.causal_blend.where(block.score_coverage.gt(0)))
        for name,raw in raw_signals.items():
            centered,mask=sector_rank_and_mask(raw,industry)
            if name=='causal':
                res['score_causal']=block.causal_blend
            else:
                res['score_'+name]=centered*0 if warmup[day] else centered
            res['selected_'+name]=mask
            grouped=pd.DataFrame(dict(industry=industry,valid=raw.notna(),selected=mask)).groupby('industry').sum()
            if not grouped.selected.eq((grouped.valid+4)//5).all():raise ValueError('Quota mismatch')
            for sector,row in grouped.iterrows():
                counts.append(dict(trade_date=day,industry=sector,signal=name,valid=int(row.valid),selected=int(row.selected)))
        out.append(res.reset_index())
    scores=pd.concat(out,ignore_index=True)
    if not scores.groupby('trade_date').size().eq(1000).all() or scores.duplicated(['trade_date','security_id']).any():
        raise ValueError('Invalid final score keys')
    path=private/'scores.parquet'
    scores.to_parquet(path,index=False,compression='zstd')
    actual=pd.read_parquet(path,columns=['trade_date','security_id','score_causal'])
    original=alpha[['trade_date','security_id','causal_blend']].merge(actual,validate='one_to_one')
    if len(original)!=len(alpha) or not np.array_equal(original.causal_blend.to_numpy(),original.score_causal.to_numpy()):
        raise ValueError('Frozen causal score changed')
    receipt=pd.DataFrame(counts);receipt.to_csv(public/'industry_counts.csv',index=False)
    totals=receipt.groupby(['trade_date','signal'])[['valid','selected']].sum().reset_index()
    totals.to_csv(public/'decision_counts.csv',index=False)
    manifest=dict(protocol='industry_relative_stock_subsets_v1',rows=len(scores),decisions=len(out),warmup_decisions=int(warmup.sum()),
                  no_reserved_access=True,source_protocol_sha256=PINS,quote_partitions_sha256=input_years,score_source_sha256=a['scores_sha256'],
                  industry_source_sha256=digest(risk_path),builder_sha256=digest(Path(__file__)),scores_sha256=digest(path),
                  output_columns=list(scores),public_files={p.name:digest(p) for p in sorted(public.iterdir())},
                  selected_range=totals.groupby('signal').selected.agg(['min','max']).to_dict('index'))
    write(public/'manifest.json',manifest)
    print(manifest['scores_sha256'],manifest['selected_range'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public',type=Path,default=ENHANCEMENT/'analysis'/NAME)
    parser.add_argument('--private',type=Path,default=ENHANCEMENT/'data'/NAME)
    args=parser.parse_args()
    build(args.public,args.private)
