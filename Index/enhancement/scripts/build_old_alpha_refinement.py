"""Half current, half last standard-week score in the frozen old CSI 1000 basket."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_paths import ENHANCEMENT


NAME='old-alpha-refinement-20261210-v1'
SOURCE='csi1000-causal-alpha-20261210-v1'
SOURCE_MANIFEST='d3bc713688cf083451a1c45460e8d5f1e5adca9c92c22b29d9cbfbbae6149c81'
CALENDAR_PIN='7250a6330cb2794a057105c8a26bb28abaa398966d1f67dffcfb3947f5c78f2e'
PROTOCOL=dict(scope='Fixed old-alpha refinement on the existing 257 development decisions, with no further grid search.',
    formula='rawold is the original frozen legacy_blend, the equally weighted cross-sectional momentum, reversal and low-volatility ranks with original neutral handling. smoothed=0.5*rawold+0.5*previous_standard_rawold for the same stable security ID.',
    fallback='At initialization and whenever the security was absent from the previous standard-week basket, use its current rawold exactly. No searching behind a missed standard week.',
    calendar='Standard decisions are first exchange sessions of W-SUN weeks on a continuous trading calendar including the end of 2019. 2020-01-02 is a partial initial week and 2024-08-07 a midweek event; neither advances stored standard-week state. Midweek decisions can use the immediately preceding standard decision, including one earlier in their calendar week.',
    timing='Current score uses the original prior-close signal date, strictly before the decision. Save and use the prior standard decision only after the current output is assembled.',
    scale='alpha_old=0.0025*rawold; alpha_smooth=0.0025*smoothed. Scale and coverage are allowed to change. No rescaling, reranking or 15-decision warmup. Report within-decision sample standard deviations of both scores and expected alphas.',
    outputs='Private security-level scores, public decision-level counts, fallback rates and scale diagnostics. No new outcomes, fitted weights or optimizer calls.',
    reserved_data_opened=False,first='2020-01-02',last='2024-12-30')


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def save(path,payload):
    with path.open('x') as f:
        json.dump(payload,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')


def standard_dates(calendar,first,last):
    sessions=pd.DatetimeIndex(calendar)
    if sessions.has_duplicates or not sessions.is_monotonic_increasing or sessions[0]>=pd.Timestamp(first):
        raise ValueError('Continuous ordered calendar must cover the preceding partial week')
    anchors=sessions[~sessions.to_period('W-SUN').duplicated()]
    return set(anchors[(anchors>=pd.Timestamp(first))&(anchors<=pd.Timestamp(last))].strftime('%Y-%m-%d'))


def refine(source,standard):
    if source.duplicated(['trade_date','security_id']).any() or not np.isfinite(source.legacy_blend).all():
        raise ValueError('Invalid frozen scores')
    previous=None;prev_date=None;parts=[];stats=[]
    for day,block in source.groupby('trade_date',sort=True):
        b=block.set_index('security_id',verify_integrity=True).sort_index()
        if b.signal_date.nunique()!=1 or b.signal_date.iat[0]>=day or prev_date and prev_date>=day:
            raise ValueError('Noncausal score date')
        raw=b.legacy_blend
        old=previous.reindex(raw.index) if previous is not None else pd.Series(np.nan,index=raw.index)
        fallback=old.isna()
        smooth=((old+raw)*.5).where(~fallback,raw)
        frame=b[['signal_date']].assign(trade_date=day,previous_standard_decision=prev_date,
            standard_week=day in standard,fallback_current=fallback,rawold=raw,smoothed=smooth,
            alpha_old=.0025*raw,alpha_smooth=.0025*smooth)
        parts.append(frame.reset_index())
        stats.append(dict(trade_date=day,signal_date=b.signal_date.iat[0],previous_standard_decision=prev_date,
            standard_week=day in standard,securities=len(raw),fallback_count=int(fallback.sum()),fallback_fraction=float(fallback.mean()),
            rawold_std=float(raw.std()),smoothed_std=float(smooth.std()),alpha_old_std=float(frame.alpha_old.std()),
            alpha_smooth_std=float(frame.alpha_smooth.std()),cross_section_correlation=float(raw.corr(smooth))))
        if day in standard:
            previous=raw.copy();prev_date=day
    return pd.concat(parts,ignore_index=True),pd.DataFrame(stats)


def build(public,private):
    if public.exists() or private.exists():raise FileExistsError('Fresh output paths required')
    public.mkdir(parents=True);private.mkdir(parents=True)
    save(public/'protocol.json',PROTOCOL)
    source_manifest=ENHANCEMENT/'analysis'/SOURCE/'manifest.json'
    if digest(source_manifest)!=SOURCE_MANIFEST:raise ValueError('Changed frozen alpha manifest')
    manifest=json.loads(source_manifest.read_text())
    scores=ENHANCEMENT/'data'/SOURCE/'scores.parquet'
    if digest(scores)!=manifest['scores_sha256']:raise ValueError('Changed frozen scores')
    cols=['trade_date','signal_date','security_id','legacy_blend','rank_momentum','rank_reversal','rank_lowvol']
    src=pd.read_parquet(scores,columns=cols,filters=[('trade_date','>=',PROTOCOL['first']),('trade_date','<=',PROTOCOL['last'])])
    if (len(src)!=257000 or src.trade_date.nunique()!=257 or not src.groupby('trade_date').size().eq(1000).all()
            or not np.array_equal(src[cols[-3:]].fillna(0).mean(axis=1).to_numpy(),src.legacy_blend.to_numpy())):
        raise ValueError('Frozen score definition or coverage changed')
    path=ENHANCEMENT/'data/inception/20261125/calendar.csv'
    if digest(path)!=CALENDAR_PIN:raise ValueError('Changed calendar')
    dates=[]
    with path.open() as f:
        for r in csv.DictReader(f):
            if r['trade_date']>='2019-12-23':dates.append(r['trade_date'])
            if r['trade_date']==PROTOCOL['last']:break
    std=standard_dates(dates,PROTOCOL['first'],PROTOCOL['last'])
    if len(std)!=255 or set(src.trade_date.unique())-std!={'2020-01-02','2024-08-07'}:
        raise ValueError('Standard weekly clock differs')
    output,stats=refine(src,std)
    if (stats.set_index('trade_date').loc['2024-08-12','previous_standard_decision']!='2024-08-05'
            or stats.set_index('trade_date').loc['2024-08-07','previous_standard_decision']!='2024-08-05'):
        raise ValueError('Midweek event changed the weekly state')
    out=private/'scores.parquet'
    output.to_parquet(out,index=False,compression='zstd')
    stats.to_csv(public/'decisionstats.csv',index=False)
    audit=dict(protocol='old_alpha_refinement_v1',rows=len(output),decisions=len(stats),standard_decisions=len(std),
               first=stats.trade_date.iat[0],last=stats.trade_date.iat[-1],reserved_partitions_opened=0,
               total_fallback_rows=int(stats.fallback_count.sum()),mean_rawold_std=float(stats.rawold_std.mean()),
               mean_smoothed_std=float(stats.smoothed_std.mean()),source_manifest_sha256=SOURCE_MANIFEST,
               source_scores_sha256=manifest['scores_sha256'],basket_source_sha256=manifest['basket_source_sha256'],
               calendar_sha256=CALENDAR_PIN,builder_sha256=digest(Path(__file__)),scores_sha256=digest(out),
               output_columns=list(output),files_sha256={p.name:digest(p) for p in sorted(public.iterdir())})
    save(public/'manifest.json',audit)
    print(audit)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public',type=Path,default=ENHANCEMENT/'analysis'/NAME)
    parser.add_argument('--private',type=Path,default=ENHANCEMENT/'data'/NAME)
    args=parser.parse_args();build(args.public,args.private)
