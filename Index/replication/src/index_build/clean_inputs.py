"""Bounded calendar labels and causal preprocessing of native factor observations."""

import numpy as np
import pandas as pd

from .online_blend import open_horizon_return


def rank_native_features(frame, columns):
    """The caller supplies the eligible current cohort, never forward-label eligibility."""
    if frame.empty or frame.duplicated(['trade_date','security_id']).any():
        raise ValueError('Unique nonempty feature cohort required')
    raw=frame[columns].astype(float)
    if np.isinf(raw.to_numpy()).any():raise ValueError('Infinite native factors require repair, not silent imputation')
    median=raw.groupby(frame.trade_date,sort=False).transform('median')
    missing=raw.isna();no_donor=missing&median.isna()
    imputed=raw.fillna(median).fillna(0.)
    ranks=imputed.groupby(frame.trade_date,sort=False).rank(pct=True,method='average')
    ranks=2*(ranks-ranks.groupby(frame.trade_date,sort=False).transform('mean'))
    audit=pd.concat([missing.groupby(frame.trade_date).sum().stack().rename('imputed_rows'),
                     no_donor.groupby(frame.trade_date).sum().stack().rename('neutral_no_donor_rows')],axis=1).reset_index()
    audit.columns=['trade_date','feature','imputed_rows','neutral_no_donor_rows']
    return ranks,audit


def label_positions(calendar, signals, entry_lag=2, horizon=5, known_lag=1):
    calendar=np.asarray(calendar,dtype=str);signals=np.asarray(signals,dtype=str)
    if (not len(calendar) or np.any(calendar[1:]<=calendar[:-1])
            or min(entry_lag,horizon,known_lag)<1):raise ValueError('Sorted unique sessions and positive lags required')
    at=np.searchsorted(calendar,signals)
    if (at>=len(calendar)).any() or not np.array_equal(calendar[at],signals):raise ValueError('Signal is not a session')
    entry=at+entry_lag;end=entry+horizon;known=end+known_lag
    return entry,end,known,known<len(calendar)


def paired_open_close_labels(gross, overnight, valid, observed):
    """Paired h-session endpoints; the opening label never uses exit-day close P&L."""
    gross,overnight,valid,observed=map(np.asarray,(gross,overnight,valid,observed))
    opening=open_horizon_return(gross,overnight,valid,observed)
    usable=(valid.all(axis=0)&observed[0]&observed[-1]
            &np.isfinite(gross[1:]).all(axis=0)&(gross[1:]>0).all(axis=0))
    closing=np.full(gross.shape[1],np.nan)
    closing[usable]=np.prod(gross[1:,usable],axis=0)-1
    return opening,closing


def known_industries(frame):
    dates=pd.to_datetime(frame.trade_date)
    snapshot=pd.to_datetime(frame.industry_snapshot_date)
    update=pd.to_datetime(frame.industry_update_date)
    valid=snapshot.notna()&update.notna()&snapshot.le(dates)&update.le(dates)
    return frame.industry_broad_code.where(valid,'UNKNOWN').fillna('UNKNOWN'),valid
