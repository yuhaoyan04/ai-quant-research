"""Independent numerical contracts for the active research data, never models."""
import warnings
import numpy as np
import pandas as pd
from .strict_integrity import require


def compare(actual,expected,name,*,atol=0.,rtol=0.):
    a,b=np.asarray(actual),np.asarray(expected)
    require(a.shape==b.shape,'Shape mismatch: '+name)
    ok=np.isclose(a,b,atol=atol,rtol=rtol,equal_nan=True)
    require(bool(ok.all()),f'{name}: {int((~ok).sum())} differences; first={np.argwhere(~ok)[:3].tolist()}')
    finite=np.isfinite(a)&np.isfinite(b)
    return float(np.max(abs(a[finite]-b[finite]),initial=0.))


def imputed_transforms(raw):
    """Independent Pandas average ranks, finite-donor medians; preserve infinities."""
    x=np.asarray(raw,float).copy();missing=np.isnan(x)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        med=np.nanmedian(np.where(np.isfinite(x),x,np.nan),axis=0)
    med=np.where(np.isnan(med),0,med);x=np.where(missing,med,x)
    rank=2*(pd.DataFrame(x).rank(method='average').to_numpy()-1)/max(1,len(x)-1)-1
    if len(x)==1:rank[:]=0
    finite=np.isfinite(x);scale=np.max(np.where(finite,abs(x),0),axis=0)
    scaled=np.where(finite,x,0)/np.where(scale>0,scale,1)
    count=np.maximum(finite.sum(axis=0),1);mean=scaled.sum(axis=0)/count
    centered=np.where(finite,scaled-mean,0);sd=np.sqrt((centered**2).sum(axis=0)/count)
    z=np.divide(centered,sd,out=np.zeros_like(x),where=sd>0)
    bound=1+np.max(abs(z),axis=0);z=np.where(np.isposinf(x),bound,z);z=np.where(np.isneginf(x),-bound,z)
    return x,rank,z,dict(missing=int(missing.sum()),infinities=int(np.isinf(raw).sum()),
        zero_fallback_cells=int((missing&~np.isfinite(raw).any(axis=0)).sum()))


def target_transforms(raw):
    y=np.asarray(raw,float);valid=np.isfinite(y);out=np.full((len(y),4),np.nan)
    if valid.any():
        v=y[valid];sd=v.std(ddof=0);out[valid,0]=v;out[valid,1]=v-np.median(v)
        out[valid,2]=np.clip((v-v.mean())/sd,-3,3) if sd else 0
        out[valid,3]=2*(pd.Series(v).rank(method='average').to_numpy()-1)/max(1,len(v)-1)-1
    return out


def offset_lookup(sorted_keys,query_keys,sessions,width,offset):
    key=np.asarray(query_keys)+offset;loc=np.searchsorted(sorted_keys,key)
    loc=np.minimum(loc,len(sorted_keys)-1)
    valid=(sessions+offset>=0)&(sessions+offset<width)&(sorted_keys[loc]==key)
    return loc,valid


def calendar_return(sorted_keys,query_keys,sessions,width,horizon,price,segment,observed,signal_observed):
    a,has_a=offset_lookup(sorted_keys,query_keys,sessions,width,1)
    b,has_b=offset_lookup(sorted_keys,query_keys,sessions,width,horizon+1)
    start,end=price[a],price[b]
    valid=(has_a&has_b&(sessions+horizon+2<width)&signal_observed&observed[a]&observed[b]
           &np.isfinite(segment[a])&(segment[a]==segment[b])
           &np.isfinite(start)&np.isfinite(end)&(start>0)&(end>0))
    return np.divide(end,start,out=np.full(len(query_keys),np.nan),where=valid)-1


def validate_minute_frame(frame):
    """Independent raw geometry/time/unit classification; source anomalies retained."""
    p=frame[['open','high','low','close']].to_numpy(float)
    geometry=np.isfinite(p).all(axis=1)&(p>0).all(axis=1)&(p[:,1]>=p.max(axis=1))&(p[:,2]<=p.min(axis=1))
    times=pd.to_datetime(frame.timestamp);days=pd.to_datetime(frame.trade_date)
    grid=times.dt.minute.mod(5).eq(0)&times.dt.second.eq(0)&times.dt.normalize().eq(days)
    duplicate=frame.duplicated(['security_id','timestamp'],keep=False).to_numpy()
    quantity=np.isfinite(frame.shares)&np.isfinite(frame.amount)&frame.shares.gt(0)&frame.amount.gt(0)
    vwap=frame.amount/frame.shares.where(quantity)
    return dict(rows=len(frame),duplicates=int(duplicate.sum()),off_grid=int((~grid).sum()),
        quoted_geometry_conflicts=int((frame.quote_valid&~geometry).sum()),
        negative_quantity=int((frame.shares.lt(0)|frame.amount.lt(0)).sum()),
        quoted_without_trades=int((frame.quote_valid&~quantity).sum()),
        tradable_vwap_conflicts=int((frame.trades_valid&quantity&((vwap<frame.low-.010001)|(vwap>frame.high+.010001))).sum()))
