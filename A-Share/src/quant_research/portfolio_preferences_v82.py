"""Closest feasible preference weights under the same name and beta constraints."""
import numpy as np
from quant_research.convex_risk_weights import minimum_beta

def project_preferences(preference,beta,*,name_cap=.03,beta_cap=.65):
    u=np.asarray(preference,float);b=np.asarray(beta,float)
    if u.ndim!=1 or u.shape!=b.shape or not len(u) or not np.isfinite(u).all() or not np.isfinite(b).all() or (u<0).any() or u.sum()<=0:
        raise ValueError("Invalid portfolio preferences")
    u=u/u.sum();b=np.clip(b,-1,3);cap=max(name_cap,1/len(u))
    floor=minimum_beta(b,cap);limit=max(beta_cap,floor+1e-5)
    def alloc(gamma):
        z=u-gamma*b
        lo,hi=float(z.min()-cap),float(z.max())
        for _ in range(65):
            mid=(lo+hi)/2
            if np.clip(z-mid,0,cap).sum()>1:lo=mid
            else:hi=mid
        return np.clip(z-(lo+hi)/2,0,cap)
    w=alloc(0)
    if b@w>limit:
        lo,hi=0.,1.
        for _ in range(60):
            if b@alloc(hi)<=limit:break
            hi*=2
        else:raise ValueError("Unbracketed feasible beta projection")
        for _ in range(70):
            mid=(lo+hi)/2
            if b@alloc(mid)>limit:lo=mid
            else:hi=mid
        w=alloc(hi)
    if abs(w.sum()-1)>1e-8 or w.max()>cap+1e-8 or b@w>limit+1e-7:
        raise ValueError("Portfolio projection primal failure")
    return w,dict(sum_weight=float(w.sum()),max_weight=float(w.max()),portfolio_beta=float(b@w),
       enforced_beta_cap=limit,minimum_feasible_beta=floor,beta_cap_relaxed=bool(floor>beta_cap),
       positive_names=int((w>1e-5).sum()),candidate_names=len(u),solver_status="euclidean_preference_projection")
