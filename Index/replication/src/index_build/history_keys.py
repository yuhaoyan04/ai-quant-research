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


def canonicalize_code_history(frame,links):
    """Retain pre-change provider aliases in a sidecar, never as a second stock.

    An alias can be removed from the calculation panel only with a dated primary
    code-change certificate and an existing, exactly matching old-code OHLC row.
    Conflicting volumes are retained for inspection; legal code validity decides
    identity, never a price-fit score or the current stock name.
    """
    f=frame.copy();shadow=[]
    for row in links.itertuples(index=False):
        if not row.primary_code_change_verified or not row.pdf_sha256:raise ValueError('Unproved code change')
        mask=f.instrument_id.eq(row.new_instrument_id)&f.trade_date.lt(pd.Timestamp(row.effective_date))
        duplicate=f.loc[mask].copy()
        if duplicate.empty:continue
        old=f.loc[f.instrument_id.eq(row.prior_instrument_id)].set_index('trade_date')
        if not duplicate.trade_date.isin(old.index).all():raise ValueError('Alias has no original-code counterpart')
        counterpart=old.loc[duplicate.trade_date]
        for name in ['open','high','low','close']:
            import numpy as np
            if not np.array_equal(duplicate[name].to_numpy(),counterpart[name].to_numpy(),equal_nan=True):
                raise ValueError('Alias OHLC conflicts with canonical stock')
        duplicate['canonical_security_id']=row.prior_instrument_id
        duplicate['identity_evidence_pdf_sha256']=row.pdf_sha256
        duplicate['identity_disposition']='pre_effective_provider_alias_duplicate'
        shadow.append(duplicate);f=f.loc[~mask].copy()
    rejected=pd.concat(shadow,ignore_index=True) if shadow else frame.iloc[:0].copy()
    if f.duplicated(['security_id','trade_date']).any():raise ValueError('Canonical identity collision')
    return f.sort_values(['security_id','session_id']).reset_index(drop=True),rejected
