"""Cross-sectional signal transformations with explicit missing-data treatment."""

import numpy as np
import pandas as pd


def centered_ranks(values, groups=None, eligible=None):
    values=np.asarray(values,dtype=float)
    good=np.isfinite(values)
    if eligible is not None:good &= np.asarray(eligible,dtype=bool)
    groups=np.zeros(len(values),dtype=int) if groups is None else np.asarray(groups)
    out=np.zeros(len(values))
    for group in np.unique(groups):
        take=good & (groups==group)
        if take.any():
            rank=pd.Series(values[take]).rank(pct=True).to_numpy()
            out[take]=2*(rank-rank.mean())
    return out


def weighted_industry_moments(features, response, weights, groups):
    """Benchmark-weighted within-industry regression moments, one contribution per date."""
    x,y,b,g=map(np.asarray,(features,response,weights,groups))
    if (x.ndim!=2 or any(z.shape!=(len(x),) for z in [y,b,g])
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or not np.isfinite(b).all() or (b<0).any() or b.sum()<=0):
        raise ValueError('Finite aligned features, responses and nonnegative weights required')
    x,y=x.astype(float).copy(),y.astype(float).copy()
    b=b/b.sum()
    for label in np.unique(g):
        take=g==label
        if b[take].sum()>0:
            x[take]-=np.average(x[take],axis=0,weights=b[take])
            y[take]-=np.average(y[take],weights=b[take])
    return (x.T*b)@x,x.T@(b*y)
