"""Trading-calendar total-return alignment and descriptive HAC return attribution."""
import numpy as np
import pandas as pd
from quant_research.strict_integrity import require

def align_total_return(levels,calendar,start="2010-01-01",end_exclusive="2025-01-01"):
    levels=pd.Series(levels,dtype=float).sort_index()
    levels.index=pd.DatetimeIndex(levels.index).as_unit("ns")
    cal=pd.DatetimeIndex(calendar).as_unit("ns").sort_values()
    require(levels.index.is_unique and cal.is_unique and np.isfinite(levels).all() and (levels>0).all(),"Invalid benchmark levels/calendar")
    expected=cal[(cal>=start)&(cal<end_exclusive)]
    anchor=cal[cal<start]
    require(len(anchor)>0 and len(expected)>0,"Missing benchmark anchor/calendar")
    index=pd.DatetimeIndex([anchor[-1],*expected])
    require(index.isin(levels.index).all(),"Official benchmark missing an actual trading close")
    matched=levels.reindex(index)
    # Align LEVELS first. Dropping a holiday return afterward would discard its change.
    returns=matched.pct_change().iloc[1:]
    return pd.DataFrame(dict(trade_date=expected,close=matched.iloc[1:].to_numpy(),total_return=returns.to_numpy()))

def hac_regression(y,regressors,lags=20):
    y=np.asarray(y,float);z=np.asarray(regressors,float)
    if z.ndim==1:z=z[:,None]
    require(y.ndim==1 and z.ndim==2 and len(y)==len(z) and len(y)>z.shape[1]+2 and
            np.isfinite(y).all() and np.isfinite(z).all() and isinstance(lags,int) and lags>=0,"Invalid return attribution")
    x=np.column_stack([np.ones(len(y)),z]);coef,_,rank,_=np.linalg.lstsq(x,y,rcond=1e-12)
    require(rank==x.shape[1],"Collinear attribution factors")
    residual=y-x@coef;u=x*residual[:,None]
    meat=u.T@u
    for lag in range(1,min(lags,len(y)-1)+1):
        cross=u[lag:].T@u[:-lag]
        meat+=(1-lag/(lags+1))*(cross+cross.T)
    inv=np.linalg.inv(x.T@x)
    cov=inv@meat@inv*len(y)/(len(y)-x.shape[1])
    se=np.sqrt(np.maximum(np.diag(cov),0))
    return dict(alpha_daily=float(coef[0]),alpha_annual_arithmetic=float(252*coef[0]),
                alpha_t_hac=float(coef[0]/se[0]) if se[0]>1e-14 else None,
                beta=coef[1:].tolist(),covariance=cov,observations=len(y),lags=lags,
                r2=float(1-(residual@residual)/((y-y.mean())@(y-y.mean()))) if np.var(y)>0 else None)
