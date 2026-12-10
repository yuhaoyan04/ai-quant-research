"""Reconcile published alpha diagnostics, standard weeks, calibration timing and scores."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.sources import digest
from index_paths import ENHANCEMENT
from study_causal_alpha import LEGS,NAME,forecast


def verify():
    public = ENHANCEMENT/'analysis'/NAME
    manifest = json.loads((public/'manifest.json').read_text())
    for name,sha in manifest['files'].items():
        if digest(public/name)!=sha:
            raise ValueError(f'Public artifact changed: {name}')
    path = ENHANCEMENT/'data'/NAME/'scores.parquet'
    if digest(path)!=manifest['scores_sha256']:
        raise ValueError('Private score content differs')
    score = pd.read_parquet(path)
    if score.duplicated(['trade_date','security_id']).any() or not score.groupby('trade_date').size().eq(1000).all():
        raise ValueError('Invalid score keys')
    q = pd.read_csv(public/'weekly_diagnostics.csv')
    w = pd.read_csv(public/'causal_weights.csv').fillna({'last_label_available_date':''})
    calendar = pd.read_csv(ENHANCEMENT/'data/inception/20261125/calendar.csv',usecols=['trade_date']).trade_date
    calendar = pd.DatetimeIndex(calendar[(calendar>='2019-12-23') & (calendar<='2024-12-31')])
    standard = calendar[~calendar.to_period('W-SUN').duplicated()]
    standard = standard[standard>=pd.Timestamp('2020-01-01')]
    ends = dict(zip(standard[:-1],standard[1:]))
    if q.duplicated(['entry_date','signal','horizon']).any():
        raise ValueError('Duplicate diagnostic labels')
    fixed_last = None
    overlap = 0
    for horizon,g in q.groupby('horizon'):
        pairs = g[['entry_date','exit_date']].drop_duplicates().sort_values('entry_date')
        expected = []
        for d in standard:
            pos = calendar.get_loc(d)
            end = ends.get(d) if horizon=='next_week_open' else (calendar[pos+5] if pos+5 <len(calendar) else None)
            if end is not None:
                expected.append((str(d.date()),str(end.date())))
            if horizon=='open5d' and end is not None:
                overlap += int(fixed_last is not None and d<fixed_last)
                fixed_last=end
        if pairs.to_records(index=False).tolist()!=expected:
            raise ValueError('Event date entered weekly sample or label endpoint is misaligned')
    history = []
    weekly = q[q.horizon.eq('open5d') & q.signal.isin(LEGS)]
    for day,g in weekly.groupby('entry_date',sort=True):
        if not g.signal.is_unique or len(g)!=len(LEGS):
            raise ValueError('Incomplete calibration IC panel')
        history.append(dict(known_date=pd.Timestamp(g.known_date.iat[0]),
                            **{r.signal:(r.rank_ic,r.slope) for r in g.itertuples()}))
    groups = dict(tuple(score.groupby('trade_date')))
    for row in w.itertuples():
        date = pd.Timestamp(row.signal_date)
        # Supply even future data; forecast itself must reject every unavailable observation.
        weights,slopes,n,last = forecast(history,date)
        if date>=pd.Timestamp(row.trade_date) or n!=row.training_weeks or (last and str(last.date())!=row.last_label_available_date):
            raise ValueError('Temporal calibration mismatch')
        g=groups[row.trade_date]
        x=g[LEGS].fillna(0)
        np.testing.assert_allclose(x@weights,g.causal_blend,rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(x@(weights*slopes),g.expected_alpha,rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(g[['rank_momentum','rank_reversal','rank_lowvol']].fillna(0).mean(axis=1),
                                   g.legacy_blend,rtol=1e-12,atol=1e-15)
    summary = []
    for scope,start in [('full_development','2020-01-01'),('common_2021_2024','2021-01-01')]:
        for (horizon,k),g in q[q.entry_date>=start].groupby(['horizon','signal']):
            summary.append(dict(scope=scope,horizon=horizon,signal=k,weeks=len(g),
                                informative_weeks=int(g.rank_ic.notna().sum()),mean_ic=g.rank_ic.mean(),
                                mean_q5_minus_q1=g.q5_minus_q1.mean(),coverage=g.pairs.sum()/g.universe.sum()))
    evidence = ENHANCEMENT/'analysis'/(NAME+'-audit')
    evidence.mkdir(exist_ok=True)
    windows = evidence/'common_windows.csv'
    content = pd.DataFrame(summary).to_csv(index=False).encode()
    if windows.exists():
        if windows.read_bytes()!=content:
            raise ValueError('Common-window evidence differs from the recomputation')
    else:
        with windows.open('xb') as out:
            out.write(content)
    known = w[w.training_weeks.ge(13)]
    report = dict(manifest_sha256=digest(public/'manifest.json'),verifier_sha256=digest(Path(__file__)),
                  score_sha256=manifest['scores_sha256'],passed=True,regular_week_anchors=len(standard),
                  total_decisions=len(w),initial_partial_week_decision='2020-01-02',
                  additional_nonweekly_decisions=sorted(set(w.trade_date)-{str(t.date()) for t in standard}-{'2020-01-02'}),open5d_overlapping_adjacent_weeks=overlap,
                  full_horizon_notes='Fixed five-exchange-session labels can overlap on short weeks. Next-week-open labels are nonoverlapping.',
                  first_calibrated_date=known.trade_date.iat[0],warmup_decisions=len(w)-len(known),
                  input_bounds='2019–2024 market and dated industry evidence only',
                  common_windows_sha256=digest(evidence/'common_windows.csv'))
    receipt = evidence/'audit.json'
    if receipt.exists():
        archived = json.loads(receipt.read_text())
        # Preserve the exact historical verifier hash when rechecking a published receipt.
        if {k:v for k,v in archived.items() if k!='verifier_sha256'} != {k:v for k,v in report.items() if k!='verifier_sha256'}:
            raise ValueError('Published temporal audit differs from recomputation')
    else:
        with receipt.open('x') as out:
            out.write(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    verify()
