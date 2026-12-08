"""Apply keyed, source-certified bar corrections while retaining reported fields."""
import numpy as np
import pandas as pd


BAR_COLUMNS=['open','high','low','close','volume','amount','pre_close','pct_chg','observed_trade','trade_status']


def apply_certified_bars(frame,repairs,links):
    f=frame.copy();patch=repairs.copy()
    if patch.duplicated(['security_id','trade_date']).any():raise ValueError('Duplicate certified bar keys')
    patch['provider_instrument_id']=patch.instrument_id
    for row in links.itertuples(index=False):
        if not row.primary_code_change_verified:raise ValueError('Unproved provider-alias mapping')
        mask=patch.instrument_id.eq(row.new_instrument_id)&patch.trade_date.lt(row.effective_date)
        patch.loc[mask,'instrument_id']=row.prior_instrument_id
        patch.loc[mask,'security_id']=row.prior_instrument_id
    if patch.duplicated(['security_id','trade_date']).any():raise ValueError('Duplicate canonical bar repair')
    days=pd.to_datetime(patch.trade_date)
    keys=pd.MultiIndex.from_frame(f[['security_id','trade_date']])
    target=pd.MultiIndex.from_arrays([patch.security_id,days]);positions=keys.get_indexer(target)
    if (positions<0).any():raise ValueError('Missing original bar repair target')
    for name in BAR_COLUMNS:
        reported='reported_'+name
        if reported not in f:f[reported]=f[name]
        old=f.loc[positions,reported].to_numpy(dtype=float,na_value=np.nan)
        expected=patch['old_'+name].to_numpy(dtype=float,na_value=np.nan)
        if not np.array_equal(old,expected,equal_nan=True):raise ValueError('Original '+name+' differs from certificate')
        f.loc[positions,name]=patch['new_'+name].to_numpy()
    f['bar_provenance']='source_reported';f.loc[positions,'bar_provenance']=patch.kind.to_numpy()
    restored=~patch.old_observed_trade&patch.new_observed_trade
    f.loc[positions[restored],'action_evidence']=patch.loc[restored,'kind'].to_numpy()
    # A restored daily volume does not identify its historical float denominator
    # or create an executable opening auction or an intraday endpoint.
    for name in ['turn','turnover_ratio']:
        if name in f:
            if 'reported_'+name not in f:f['reported_'+name]=f[name]
            f.loc[positions[restored],name]=np.nan
    return f,patch


def reconcile_ordinary_references(frame):
    """Re-evaluate identity links after genuine preceding trades are restored."""
    f=frame.sort_values(['security_id','session_id']).reset_index(drop=True).copy()
    active=f.loc[f.observed_trade].copy();previous=active.groupby('security_id').close.shift()
    identity=active.pre_close.sub(previous).abs().le(1e-8)
    consistent=(100*(active.close/active.pre_close-1)-active.pct_chg).abs().le(.05)&active.pre_close.gt(0)
    resolve=active.action_evidence.eq('unconfirmed_break')&identity&consistent
    revoked=active.action_evidence.eq('ordinary')&previous.notna()&~identity
    ledger=active.loc[resolve|revoked,['security_id','instrument_id','trade_date','close','pre_close','action_evidence']].copy()
    ledger['preceding_actual_close']=previous.loc[ledger.index]
    ledger['new_action_evidence']=np.where(resolve.loc[ledger.index],'dated_quote_identity_reference','unconfirmed_break')
    f.loc[active.index[resolve],'action_evidence']='dated_quote_identity_reference'
    f.loc[active.index[revoked],'action_evidence']='unconfirmed_break'
    return f,ledger
