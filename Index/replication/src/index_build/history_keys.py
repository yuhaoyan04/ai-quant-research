"""Normalize operational identity keys before comparing heterogeneous Parquet sources."""

import pandas as pd


KEYS=['instrument_id','security_id','trade_date']


def normalized_keys(frame):
    out=frame[KEYS].copy()
    if out.isna().any(axis=None):raise ValueError('Missing operational identity/date key')
    out['trade_date']=pd.to_datetime(out.trade_date,format='mixed',errors='raise').dt.strftime('%Y-%m-%d')
    for name in KEYS[:2]:out[name]=out[name].astype(str)
    return out


def key_differences(raw,processed):
    a=normalized_keys(raw).groupby(KEYS,observed=True,dropna=False).size().rename('raw_rows')
    b=normalized_keys(processed).groupby(KEYS,observed=True,dropna=False).size().rename('processed_rows')
    joined=pd.concat([a,b],axis=1).fillna(0).astype('int64')
    return joined.loc[joined.raw_rows.ne(joined.processed_rows)].reset_index()
