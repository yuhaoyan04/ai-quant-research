"""Rebuild reference-return segments after dated raw-reference repairs."""

import numpy as np
import pandas as pd


APPROVED={'ordinary','dividend_terms','primary_document','dated_quote_identity_reference',
          'dated_quote_and_action_terms','actual_rights_primary_document','source_schema_reference_correction','independent_ordinary_reference'}


def rebuild_reference_chain(frame):
    f=frame.sort_values(['security_id','session_id']).reset_index(drop=True).copy()
    if f.duplicated(['security_id','session_id']).any():raise ValueError('Duplicate security/session')
    same=f.security_id.eq(f.security_id.shift()).to_numpy()
    contiguous=same&f.session_id.diff().eq(1).to_numpy()
    observed=f.observed_trade.to_numpy(bool)
    invalid=~observed&f.trade_status.ne(0).to_numpy()
    epochs=np.cumsum(~contiguous|invalid)
    f['source_epoch']=epochs
    a=f.loc[observed].copy();positions=np.flatnonzero(observed)
    previous=a.close.shift().to_numpy(float);reference=a.pre_close.to_numpy(float)
    returns=a.close.to_numpy(float)/reference-1
    valid=np.isfinite(returns)&(reference>0)&(abs(returns*100-a.pct_chg.to_numpy(float))<=.05)
    first=~a.security_id.eq(a.security_id.shift()).to_numpy()
    a.loc[first,'action_evidence']='initial_observation'
    approved=a.action_evidence.isin(APPROVED).to_numpy()
    linked=(np.diff(epochs[observed],prepend=-1)==0)&valid&approved
    starts=np.maximum.accumulate(np.where(~linked,np.arange(len(a)),0))
    step=np.where(linked,reference/previous,1.)
    if not np.isfinite(step).all() or not (step>0).all():raise ValueError('Invalid adjustment step')
    logs=pd.Series(-np.log(step)).groupby(starts,sort=False).cumsum().to_numpy()
    anchor=pd.Series(logs).groupby(starts,sort=False).transform('last').to_numpy()
    values=dict(qfq_segment_start_session=a.session_id.to_numpy()[starts],qfq_log_scale=logs,
        qfq_history_multiplier=np.where(linked,step,np.nan),qfq_return_1d=np.where(linked,returns,np.nan),
        qfq_multiplier=np.exp(logs-anchor),return_reference_consistent=valid,return_1d=returns)
    for name,value in values.items():
        if name=='return_reference_consistent':
            f[name]=pd.Series(pd.NA,index=f.index,dtype='boolean');f.loc[positions,name]=value
        else:
            data=np.full(len(f),np.nan);data[positions]=value;f[name]=data
    f['qfq_status']='no_trade'
    f.loc[positions,'qfq_status']=np.where(linked,'linked',np.where(a.action_evidence.eq('unconfirmed_break'),'unconfirmed_action_break','segment_start'))
    f.loc[positions,'action_evidence']=a.action_evidence.to_numpy()
    return f
