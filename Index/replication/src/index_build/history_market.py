"""Verify historical bar units on native traded controls before restoring bars."""

from decimal import Decimal

import numpy as np
import pandas as pd


def quote_frame(rows):
    output=[]
    for row in rows:
        if len(row)<9:raise ValueError('Independent historical bar lacks amount field')
        item=dict(trade_date=row[0],open=float(row[1]),close=float(row[2]),high=float(row[3]),low=float(row[4]),
            provider_volume=float(row[5]),provider_amount=float(row[8]),
            provider_volume_text=str(row[5]),provider_amount_text=str(row[8]),
            provider_event=row[6])
        values=np.array([item[k] for k in ['open','high','low','close','provider_volume','provider_amount']])
        if not np.isfinite(values).all() or min(values[:4])<=0 or min(values[4:])<0:raise ValueError('Invalid independent historical prices or sizes')
        if item['high']<max(values[:4]) or item['low']>min(values[:4]):raise ValueError('Independent OHLC geometry invalid')
        output.append(item)
    return pd.DataFrame(output)


def unit_certificate(native,independent):
    """A conversion is identified by at least two distinct traded control dates.

    Candidate units are schema units (shares/lots and yuan/10k yuan). The allowed
    difference comes only from the source's printed decimal precision.
    """
    pairs=native.loc[native.observed_trade,['trade_date','open','high','low','close','volume','amount']].merge(
        independent,on='trade_date',suffixes=('_native',''),validate='one_to_one')
    same=np.ones(len(pairs),dtype=bool)
    for k in ['open','high','low','close']:same &= pairs[k].sub(pairs[k+'_native']).abs().le(1e-8)
    pairs=pairs.loc[same&pairs.volume.gt(0)&pairs.amount.gt(0)].copy()
    units={};counts={}
    for name,choices in [('volume',[1,100]),('amount',[1,10000])]:
        matches={}
        text=pairs['provider_'+name+'_text']
        quantum=np.array([float(Decimal(1).scaleb(Decimal(v).as_tuple().exponent)) for v in text])
        for multiplier in choices:
            error=pairs['provider_'+name].to_numpy()*multiplier-pairs[name].to_numpy()
            tolerance=.5*quantum*multiplier+1e-6
            matches[multiplier]=int((np.abs(error)<=tolerance).sum())
        eligible=[m for m,c in matches.items() if c>=2]
        units[name]=eligible[0] if len(eligible)==1 and all(c==0 for m,c in matches.items() if m!=eligible[0]) else None
        counts[name]=matches
    return dict(ohlc_matched_control_dates=len(pairs),volume_multiplier=units['volume'],amount_multiplier=units['amount'],
        control_unit_matches=counts,unit_proved=all(v is not None for v in units.values()))


def unscaled_trade_conflicts(native,independent):
    """A positive independently dated trade is detectable before proving units."""
    paired=native.merge(independent,on='trade_date',suffixes=('_native',''),validate='one_to_one')
    return paired.loc[~paired.observed_trade & paired.provider_volume.gt(0) & paired.provider_amount.gt(0)].copy()


def affine_quote_certificate(raw,adjusted):
    """Check a provider's affine adjustment without assuming proportional HFQ.

    A common H=a*P+b must fit every printed OHLC within its own rounding
    interval. This is a source-format control, not a cash/share entitlement.
    """
    from scipy.optimize import linprog
    lookup={row[0]:row for row in adjusted};constraints=[];limits=[];dates=[]
    for row in raw:
        if row[0] not in lookup:continue
        h=lookup[row[0]]
        for k in [1,2,3,4]:
            price=float(row[k]);value=float(h[k]);q=float(Decimal(1).scaleb(Decimal(str(h[k])).as_tuple().exponent))
            constraints.extend([[price,1.],[-price,-1.]])
            limits.extend([value+.5*q+1e-9,-value+.5*q+1e-9])
        dates.append(row[0])
    if len(set(dates))<2:return dict(compatible=False,reason='insufficient_distinct_dates')
    result=linprog([0.,0.],A_ub=constraints,b_ub=limits,bounds=[(1e-10,None),(None,None)],method='highs')
    return dict(compatible=bool(result.success),dates=sorted(set(dates)),
        slope=float(result.x[0]) if result.success else None,intercept=float(result.x[1]) if result.success else None,
        physical_entitlement_proved=False,price_ratio_is_not_an_adjustment_factor=True)
