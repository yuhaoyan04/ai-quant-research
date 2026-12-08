"""Independent training-contract checks; never fits a strategy model.

The loss is normalized by dates, not pooled rows. A bootstrapped forest in
sklearn 1.9.1 samples using these weights, then fits each tree to draw counts.
This is equal-date sampling in expectation, not an exact per-tree loss.
"""
import numpy as np
from scipy.stats import rankdata
from quant_research.strict_integrity import require


def training_rows(dates, known, y, start, cutoff):
    dates=np.asarray(dates,dtype='datetime64[ns]');known=np.asarray(known,dtype='datetime64[ns]');y=np.asarray(y)
    require(dates.ndim==1 and dates.shape==known.shape==y.shape,'Training array shape mismatch')
    require(start<cutoff<='2025-01-01','Research boundary violation')
    return np.flatnonzero((dates>=np.datetime64(start))&(dates<np.datetime64(cutoff))&
                         ~np.isnat(known)&(known<np.datetime64(cutoff))&np.isfinite(y))


def equal_date_weights(dates):
    d=np.asarray(dates,dtype='datetime64[ns]')
    require(d.ndim==1 and len(d)>0 and not np.isnat(d).any(),'Invalid training dates')
    _,inv,n=np.unique(d,return_inverse=True,return_counts=True)
    return len(d)/(len(n)*n[inv])


def daily_statistics(x,y,*,ic=False):
    """Central moments reconstruct augmented raw moments independently."""
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    valid=np.isfinite(y[:,0]);x=x[valid];y=y[valid];n=len(x);nf=x.shape[1]
    gram=np.zeros((nf+1,nf+1));cross=np.zeros((nf+1,4));means=np.zeros(4);ics=np.full(nf,np.nan)
    if not n:return gram,cross,means,n,ics
    require(np.isfinite(x).all() and np.isfinite(y).all(),'Invalid fitted X/Y')
    mx=x.mean(axis=0);my=y.mean(axis=0);xc=x-mx;yc=y-my
    gram[0,0]=1;gram[0,1:]=gram[1:,0]=mx
    gram[1:,1:]=xc.T@xc/n+np.outer(mx,mx)
    cross[0]=my;cross[1:]=xc.T@yc/n+np.outer(mx,my);means[:]=my
    if ic and n>=30:
        # Separate ranking implementation from the original vector helper.
        ry=rankdata(y[:,0],method='average');ry-=ry.mean();dy=ry@ry
        for j in range(nf):
            rx=rankdata(x[:,j],method='average');rx-=rx.mean();dx=rx@rx
            if dx>0 and dy>0:ics[j]=(rx@ry)/np.sqrt(dx*dy)
    return gram,cross,means,n,ics


def linear_certificate(gram,cross,coef,name,*,raw=False):
    g=np.asarray(gram,float);b=np.asarray(cross,float);coef=np.asarray(coef,float)
    centered=g[1:,1:]-np.outer(g[0,1:],g[0,1:]);rhs=b[1:]-g[0,1:]*b[0]
    scale=np.sqrt(np.maximum(np.diag(centered),0)) if raw else np.ones(len(coef)-1)
    scale[scale<1e-15]=1
    gc=centered/scale[:,None]/scale[None,:];bc=rhs/scale;w=coef[1:]*scale
    grad=gc@w-bc
    if name=='ridge':grad+=.01*w
    if name in {'lasso','elasticnet'}:
        alpha,l1=(2e-5,1.) if name=='lasso' else (4e-5,.5)
        grad+=alpha*(1-l1)*w
        residual=np.where(w!=0,np.abs(grad+alpha*l1*np.sign(w)),np.maximum(np.abs(grad)-alpha*l1,0))
    else:residual=np.abs(grad)
    intercept=abs(coef[0]+g[0,1:]@coef[1:]-b[0])
    # OLS uses a documented truncated normal-equation pseudoinverse.
    if name=='ols':
        expected=np.linalg.pinv(gc,rcond=1e-10,hermitian=True)@bc
        require(np.allclose(gc@w,gc@expected,rtol=1e-6,atol=2e-8),'OLS truncated solution mismatch')
    else:require(float(residual.max())<2e-8,'Penalized objective stationarity failure')
    require(intercept<2e-8,'Penalized/intercept normalization mismatch')
    return dict(stationarity_max=float(residual.max()),intercept_error=float(intercept),condition=float(np.linalg.cond(gc)))


def replay_bootstrap(weights,y,seed,n_draws):
    """Independent CDF sampler; no sklearn private helper calls."""
    weights=np.asarray(weights,float);y=np.asarray(y,float)
    require(len(weights)==len(y) and np.isfinite(weights).all() and (weights>0).all(),'Invalid bootstrap weights')
    p=weights/weights.sum();cdf=np.cumsum(p);cdf/=cdf[-1]
    uniforms=np.random.RandomState(seed).uniform(size=n_draws)
    draw=np.searchsorted(cdf,uniforms,side='right')
    return dict(mean=float(y[draw].mean()),unique=int(np.unique(draw).size))


def factor_weights(ic,equal):
    values=np.nan_to_num(np.nanmean(ic,axis=0))
    w=np.sign(values) if equal else values.copy()
    w/=max(np.abs(w).sum(),1e-30)
    return values,w


def stored_feature_count(model,name):
    if name=='catboost':
        # 1.2.8 __setstate__ does not restore the sklearn-compatible count.
        # Native ordered feature names survive serialization and drive predict.
        names=list(model.feature_names_)
        require(names==[str(i) for i in range(len(names))],'Unexpected CatBoost native feature schema')
        return len(names)
    return model.n_features_in_
