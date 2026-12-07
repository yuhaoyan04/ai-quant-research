"""Calendar-level maturity checks for annually refreshed research predictors."""

import numpy as np


def training_mask(dates,known,feature_available,entry,fit_date,years=3):
    dates,known,available,entry=[np.asarray(x,dtype='datetime64[D]') for x in [dates,known,feature_available,entry]]
    if any(x.shape!=dates.shape for x in [known,available,entry]):raise ValueError('Aligned dates required')
    cutoff=np.datetime64(fit_date,'D');year=int(str(cutoff)[:4])
    start=np.datetime64(f'{year-years}-01-01','D')
    return ((dates>=start)&(dates<cutoff)&(known<cutoff)&(available<entry)&(dates<entry)
            &(entry<cutoff)&(known>entry)&(available>=dates)
            &~np.isnat(known)&~np.isnat(available)&~np.isnat(entry))


def verified_price_history(securities,dates,events,calendar,lookback=252):
    """Exclude only uncertain links already inside the feature's past return window."""
    securities=np.asarray(securities);dates=np.asarray(dates,dtype=str)
    calendar=np.asarray(calendar,dtype=str)
    pos=np.searchsorted(calendar,dates)
    if (pos>=len(calendar)).any() or not np.array_equal(calendar[pos],dates):
        raise ValueError('Feature dates must be in the trading calendar')
    import pandas as pd
    valid=np.ones(len(dates),dtype=bool)
    feature_groups=pd.Series(np.arange(len(dates))).groupby(securities,sort=False).indices
    event_groups={sid:rows.trade_date.to_numpy(dtype=str) for sid,rows in events.groupby('security_id',sort=False)}
    for sid,rows in feature_groups.items():
        bad=event_groups.get(sid)
        if bad is None:continue
        bad_pos=np.searchsorted(calendar,bad);bad_pos=np.sort(bad_pos)
        if (bad_pos>=len(calendar)).any() or not np.array_equal(calendar[bad_pos],np.sort(bad)):
            raise ValueError('Uncertain-link events must be trading dates')
        at=pos[rows]
        prior=np.searchsorted(bad_pos,at,side='right')-1
        has_prior=prior>=0
        last=np.full(len(rows),-lookback-1);last[has_prior]=bad_pos[prior[has_prior]]
        valid[rows]=~has_prior|(last<at-lookback+1)
    return valid
