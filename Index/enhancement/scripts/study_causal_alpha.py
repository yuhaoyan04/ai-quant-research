"""Dated cross-sectional CSI 1000 alpha diagnostics and an expanding-availability forecast."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from index_paths import ENHANCEMENT
from index_build.sources import digest
from study_adjusted_weekly import features
from verify_causal_adjustment_release import verify as verify_quotes

DATA = ENHANCEMENT / 'data'
NAME = 'csi1000-causal-alpha-20261210-v1'
QUOTES = DATA / 'causal-adjusted-quotes-20261210-v1'
BASKET = DATA / 'csi1000-adjusted-baseline-20261210-v7/weekly_benchmark.parquet'
INDUSTRY = DATA / 'risk/csi1000-factor-with_beta-v2/stock_risk'
BASE = ['rank_momentum','rank_reversal','rank_lowvol']
LEGS = ['residual_reversal','risk_adjusted_momentum','rank_lowvol']
SCORES = BASE + LEGS[:2] + ['legacy_blend','equal_new_blend','causal_blend','expected_alpha']
PROTOCOL = dict(
    scope='Conditional retrospective 2020–2024 development; previously observed interval',
    universe='At each decision, rank only the 1,000 securities in its reconstructed reference basket.',
    signal='Prior session close, quote available by decision date. No intraday availability claim.',
    component_definition={
        'rank_momentum':'Legacy centered percentile rank of adjusted close[t-20]/close[t-120]-1.',
        'rank_reversal':'Legacy centered percentile rank of minus trailing five-session adjusted return.',
        'rank_lowvol':'Legacy centered percentile rank of minus trailing 60-session standard deviation.',
        'residual_reversal':'Centered percentile rank of five-session reversal within the point-in-time industry, minimum five observed peers.',
        'risk_adjusted_momentum':'Centered percentile rank of skipped-month momentum divided by prior 60-session daily volatility.'},
    calibration='Use up to 52 prior regular weekly open5d cross-sections whose last endpoint availability date is <= the prior signal close. Minimum 13. Direction is prespecified positive. For each leg compute precision = max(0, mean rank IC / lag-1 HAC standard error − 1). Weight proportional to 1+precision. Zero or undefined standard errors contribute zero precision. Mean weekly univariate return-on-rank slope (weekly labels clipped to their 1st/99th percentiles) floored at zero and multiplied by n/(n+26). Expected alpha=sum(weight*shrunken_slope*score); short history uses equal rank weights and zero expected return. Missing scores contribute neutral 0.',
    calibration_return='Open-to-open relative to equal-weight valid same-basket names, in decimal returns; each weekly regression includes intercept.',
    labels='Fixed open5d is decision open to opening quote five exchange sessions later; next_week_open is decision open to first trading session of next calendar trading week. Entry and exit observed execution-eligible adjusted opens and equal segment required. No stale-open fill or holiday padding. Timing uses max actually paired endpoint availability. Quote observations do not certify auction fills.',
    selection='Two new component definitions, one prespecified blend. All fixed signals and both labels reported. No choice based on 2022–2024 results.',
    literature={'intra_industry_reversal':'https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/abs/industries-and-stock-return-reversals/92B5101FBEA7B40717D46DB60913BF41',
                'momentum_risk_motivation':'https://novaresearch.unl.pt/en/publications/momentum-has-its-moments/'},
    interpretation='Literature motivates design; the security-level scaling and sampling intervals are research choices.',
    reserved_partitions_opened=0, reserved_returns_computed=0)


def rank(values):
    ranks = values.rank(pct=True)
    return 2*(ranks-ranks.mean())


def forecast(history, stamp):
    known = [h for h in history if h['known_date'] <= stamp][-52:]
    weight = np.ones(len(LEGS))
    slope = np.zeros(len(LEGS))
    n = len(known)
    if n >= 13:
        for j,k in enumerate(LEGS):
            ic = np.array([h[k][0] for h in known])
            errors = ic - ic.mean()
            variance = (errors @ errors + errors[:-1] @ errors[1:]) / n
            se = np.sqrt(max(variance,0.) / n)
            if se > 1e-12:
                weight[j] += max(ic.mean()/se-1., 0.)
            slope[j] = max(np.mean([h[k][1] for h in known]),0.)*n/(n+26)
    return weight/weight.sum(), slope, n, max((h['known_date'] for h in known), default='')


def label(entry, exit_, same, available_entry, available_exit):
    ok = (entry.gt(0) & exit_.gt(0) & same & np.isfinite(entry) & np.isfinite(exit_)
          & available_entry.notna() & available_exit.notna())
    value = (exit_/entry-1).where(ok)
    known = max(available_entry[ok].max(),available_exit[ok].max()) if ok.any() else None
    return value, known


def profile(scores, y):
    valid = scores.notna() & y.notna()
    x, r = scores[valid], y[valid]
    ans = dict(pairs=len(r), label_observed=int(y.notna().sum()), signal_observed=int(scores.notna().sum()),
               rank_ic=np.nan, slope=np.nan, **{f'q{i}':np.nan for i in range(1,6)})
    if len(x) < 20 or x.nunique()<5 or r.nunique()<2:
        return ans
    ans['rank_ic'] = x.rank().corr(r.rank())
    clipped = r.clip(*r.quantile([.01,.99]))
    ans['slope'] = x.cov(clipped)/x.var()
    # Keep equal scores together. Groups are approximate quintiles when scores tie.
    groups = np.ceil(5*x.rank(pct=True,method='average')).astype(int)
    for group, val in r.groupby(groups).mean().items():
        ans[f'q{group}'] = val
    return ans


def sources(ids):
    verify_quotes()
    manifest = json.loads((QUOTES/'manifest.json').read_text())
    calendar, chunks, hashes = [], [], {}
    columns = ['trade_date','available_date','security_id','adjustment_segment','adjusted_mark_close',
               'reference_proxy_return','adjusted_open','execution_eligible']
    for receipt in manifest['years']:
        year = receipt['year']
        if year not in range(2019,2025):
            continue
        path = QUOTES/f'year={year}/data.parquet'
        sha = digest(path)
        if sha!=receipt['sha256']:
            raise ValueError(f'Quote hash mismatch in {year}')
        hashes[str(path.relative_to(ENHANCEMENT))] = sha
        part = pd.read_parquet(path,columns=columns,filters=[('security_id','in',ids.tolist())])
        if not part.trade_date.dt.year.eq(year).all() or part.trade_date.nunique()!=receipt['sessions']:
            raise ValueError('Development calendar does not cover every source session')
        calendar.extend(sorted(part.trade_date.unique()))
        chunks.append(part)
    data = pd.concat(chunks,ignore_index=True)
    del chunks
    dates = pd.DatetimeIndex(calendar)
    def grid(k):
        return data.pivot(index='trade_date',columns='security_id',values=k).reindex(dates)
    available = grid('available_date')
    following = pd.Series(dates[1:].append(pd.DatetimeIndex([pd.NaT])),index=dates)
    gate = available.le(following,axis=0)
    segment = grid('adjustment_segment')
    close = grid('adjusted_mark_close').where(gate)
    returns = grid('reference_proxy_return').where(gate)
    gated_segment = segment.where(gate)
    # Identical legacy definitions; the feature helper also returns ADV, unused here.
    raw = features(close,gated_segment,returns,returns)
    return dates,raw,segment,grid('adjusted_open').where(grid('execution_eligible').eq(True)),available,hashes


def industry_panels(stamps,hashes):
    parts = []
    for year in sorted(set(t.year for t in stamps)):
        path = INDUSTRY/f'{year}.parquet'
        hashes[str(path.relative_to(ENHANCEMENT))] = digest(path)
        days = [t.strftime('%Y-%m-%d') for t in stamps if t.year==year]
        p = pd.read_parquet(path,columns=['risk_date','exposure_date','security_id','industry'],
                            filters=[('risk_date','in',days)])
        if not p.exposure_date.lt(p.risk_date).all():
            raise ValueError('Industry exposure was not strictly lagged')
        parts.append(p)
    q = pd.concat(parts,ignore_index=True)
    return {day:g.set_index('security_id',verify_integrity=True).industry for day,g in q.groupby('risk_date')}


def study(public,private):
    if public.exists() or private.exists():
        raise FileExistsError('Both output paths must be fresh')
    public.mkdir(parents=True)
    private.mkdir(parents=True)
    (public/'protocol.json').write_text(json.dumps(PROTOCOL,indent=2,ensure_ascii=False)+'\n')
    if digest(BASKET)!='76f19ec7d0cc099e0ac05b50afa923913e328c0dfdaeaa30e24a5d8260de4f6a':
        raise ValueError('Expected frozen v7 basket')
    basket = pd.read_parquet(BASKET,columns=['trade_date','security_id'])
    decisions = pd.DatetimeIndex(sorted(pd.to_datetime(basket.trade_date.unique())))
    if decisions[0].year!=2020 or decisions[-1].year!=2024:
        raise ValueError('Unexpected decision years')
    dates,raw,segments,opens,avail,hashes = sources(pd.Index(basket.security_id.unique()))
    positions = dates.get_indexer(decisions)
    if min(positions)<1:
        raise ValueError('No strictly earlier signal session')
    industries = industry_panels(dates[positions-1],hashes)
    weekly = dates[~dates.to_period('W-SUN').duplicated()]
    weekly = weekly[weekly>=decisions[0]]
    if not weekly.isin(decisions).all():
        raise ValueError('Missing weekly basket')
    next_week = dict(zip(weekly[:-1],weekly[1:]))
    notes,frames,weights,history = [],[],[],[]
    for day,position in zip(decisions,positions,strict=True):
        stamp = dates[position-1]
        ids = pd.Index(sorted(basket.loc[basket.trade_date.eq(str(day.date())),'security_id']))
        if ids.has_duplicates or len(ids)!=1000:
            raise ValueError('Invalid decision basket')
        k = {name:tab.loc[stamp,ids] for name,tab in raw.items() if name in ['momentum','reversal','lowvol','volatility']}
        s = pd.DataFrame({name:rank(k[old]) for name,old in zip(BASE,['momentum','reversal','lowvol'])})
        industry = industries[str(stamp.date())].reindex(ids)
        if industry.isna().any():
            raise ValueError('Missing basket industry')
        grouped = k['reversal'].groupby(industry)
        s['residual_reversal'] = grouped.transform(rank).where(grouped.transform('count')>=5)
        s['risk_adjusted_momentum'] = rank(k['momentum']/k['volatility'].where(k['volatility']>0))
        s['legacy_blend'] = s[BASE].fillna(0).mean(axis=1)
        s['equal_new_blend'] = s[LEGS].fillna(0).mean(axis=1)
        w, beta, n, cut = forecast(history, stamp)
        x = s[LEGS].fillna(0)
        s['causal_blend'] = x @ w
        s['expected_alpha'] = x @ (w*beta)
        s['score_coverage'] = s[LEGS].notna().mean(axis=1)
        weights.append(dict(trade_date=str(day.date()),signal_date=str(stamp.date()),training_weeks=n,
                            last_label_available_date=str(cut.date()) if cut else '',
                            **{'weight_'+k:v for k,v in zip(LEGS,w)}, **{'slope_'+k:v for k,v in zip(LEGS,beta)}))
        frames.append(s.assign(trade_date=str(day.date()),signal_date=str(stamp.date())).rename_axis('security_id').reset_index())
        if day not in weekly:
            continue
        for horizon, end in [('open5d', dates[position+5] if position+5<len(dates) else None),
                             ('next_week_open',next_week.get(day))]:
            if end is None:
                continue
            y, known = label(opens.loc[day,ids],opens.loc[end,ids],segments.loc[day,ids].eq(segments.loc[end,ids]),
                             avail.loc[day,ids],avail.loc[end,ids])
            receipt = dict(entry_date=str(day.date()),exit_date=str(end.date()),horizon=horizon,universe=len(ids),
                           sessions=int(dates.get_loc(end)-position),known_date=str(known.date()) if known is not None else '')
            train = {}
            for key in SCORES:
                profile_ = profile(s[key],y)
                notes.append(dict(**receipt,signal=key,**profile_))
                if key in LEGS:
                    train[key] = (profile_['rank_ic'],profile_['slope'])
            if horizon=='open5d' and known is not None and np.isfinite(list(train.values())).all():
                history.append(dict(known_date=known,**train))
    scores = pd.concat(frames,ignore_index=True)
    scores.to_parquet(private/'scores.parquet',index=False,compression='zstd')
    weekly_frame = pd.DataFrame(notes)
    weekly_frame['q5_minus_q1'] = weekly_frame.q5-weekly_frame.q1
    weekly_frame.to_csv(public/'weekly_diagnostics.csv',index=False)
    weights_frame = pd.DataFrame(weights)
    weights_frame.to_csv(public/'causal_weights.csv',index=False)
    all_periods = pd.concat([weekly_frame.assign(period=weekly_frame.entry_date.str[:4]),weekly_frame.assign(period='2020-2024')])
    def summarize(g):
        ic = g.rank_ic.dropna()
        return pd.Series(dict(weeks=len(g), informative_weeks=len(ic), mean_rank_ic=ic.mean(),
                             ic_std=ic.std(), positive_ic_share=ic.gt(0).mean(),mean_pairs=g.pairs.mean(),
                             coverage=g.pairs.sum()/g.universe.sum(),mean_quintile_spread=g.q5_minus_q1.mean(),
                             **{f'mean_q{i}':g[f'q{i}'].mean() for i in range(1,6)}))
    agg = all_periods.groupby(['period','horizon','signal']).apply(summarize,include_groups=False).reset_index()
    agg.to_csv(public/'stability.csv',index=False)
    hashes['basket_v7'] = digest(BASKET)
    hashes['adjusted_manifest'] = digest(QUOTES/'manifest.json')
    hashes['study_source'] = digest(Path(__file__))
    hashes['legacy_feature_source'] = digest(Path(__file__).with_name('study_adjusted_weekly.py'))
    summary = dict(protocol='csi1000_causal_alpha_v1',rows=len(scores),decisions=len(decisions),weekly_decisions=len(weekly),
                   features_first='2019-01-02',last_observed_session=str(dates[-1].date()),
                   labels_scope='weekly decision anchors only; terminal right-censoring stays missing',
                   reserved_partitions_opened=0,score_columns=SCORES,training_minimum_weeks=13,
                   basket_source_sha256=hashes['basket_v7'],inputs_sha256=hashes,
                   scores_sha256=digest(private/'scores.parquet'),
                   files={p.name:digest(p) for p in sorted(public.iterdir()) if p.is_file()})
    (public/'manifest.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary['rows'], summary['scores_sha256'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public',type=Path,default=ENHANCEMENT/'analysis'/NAME)
    parser.add_argument('--private',type=Path,default=DATA/NAME)
    args=parser.parse_args()
    study(args.public,args.private)
