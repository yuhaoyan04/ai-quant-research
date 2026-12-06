"""Deterministic diagonal-risk / turnover proximal portfolio, no return search."""
import numpy as np
from scipy.stats import rankdata


def proximal_weights(scores,sigma,previous,turnover_penalty=.25):
    s=np.asarray(scores,float);sigma=np.asarray(sigma,float);p=np.asarray(previous,float)
    n=len(s)
    if not n:return np.array([])
    if n==1:return np.ones(1)
    if not np.isfinite(s).all() or not np.isfinite(sigma).all() or not np.isfinite(p).all():
        raise ValueError('Portfolio inputs must be finite and known at the signal clock')
    sigma=np.maximum(.005,sigma)
    risk=n*np.clip(sigma/np.median(sigma),.5,2)**2
    alpha=2*(rankdata(s)-1)/(n-1)-1
    p=np.maximum(p,0)
    cap=min(1.,max(1/n,3/n))
    def candidate(lam):
        center=(alpha-lam)/risk
        w=np.where(center>p+turnover_penalty/risk,center-turnover_penalty/risk,
                   np.where(center<p-turnover_penalty/risk,center+turnover_penalty/risk,p))
        return np.clip(w,0,cap)
    lo=-float(risk.max()+np.max(abs(alpha))+turnover_penalty+1)
    hi=-lo
    for _ in range(65):
        mid=(lo+hi)/2
        if candidate(mid).sum()>1:lo=mid
        else:hi=mid
    w=candidate((lo+hi)/2)
    if abs(w.sum()-1)>1e-10:raise ValueError('Proximal simplex constraint failed')
    return w
