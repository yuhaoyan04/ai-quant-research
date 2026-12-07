"""Semantic feature removal and maturity-safe, date-equal training samples."""
import numpy as np


def price_feature_indices(names, removed):
    if len(set(names))!=len(names) or len(set(removed))!=len(removed) or not set(removed)<=set(names):
        raise ValueError('Feature names must be unique and every removed feature must exist')
    ix=[i for i,name in enumerate(names) if name not in set(removed)]
    if not ix: raise ValueError('Cannot remove every input')
    return np.asarray(ix,int)


def mature_indices(dates,known,y,start,cut):
    d,k=np.asarray(dates,dtype='datetime64[ns]'),np.asarray(known,dtype='datetime64[ns]')
    y=np.asarray(y,float)
    if d.shape!=k.shape or d.shape!=y.shape or not start<cut<'2025-01-01':
        raise ValueError('Invalid research sample boundary')
    return np.flatnonzero((d>=np.datetime64(start))&(d<np.datetime64(cut))&
                         (k<np.datetime64(cut))&np.isfinite(y))


def date_equal_weights(dates):
    d=np.asarray(dates,dtype='datetime64[ns]')
    if not len(d) or np.isnat(d).any(): raise ValueError('Missing training dates')
    days,inverse,counts=np.unique(d,return_inverse=True,return_counts=True)
    return len(d)/(len(days)*counts[inverse])
