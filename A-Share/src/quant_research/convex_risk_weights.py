"""Fully invested one-factor risk/alpha/L1-turnover convex portfolio.

Diagonal idiosyncratic risk plus a rank-one market covariance permits a stable
nested monotone dual solve. The objective and constraints match the QP; no
portfolio hyperparameter or return is searched when resolving dual prices.
"""
import numpy as np
from scipy.stats import rankdata


def minimum_beta(beta,cap):
    beta=np.asarray(beta,float)
    if beta.ndim!=1 or not len(beta) or not np.isfinite(beta).all() or not np.isfinite(cap) or not 0<cap<=1:
        raise ValueError('Invalid beta feasibility inputs')
    remaining=1.;value=0.
    for b in np.sort(beta):
        q=min(remaining,cap);value+=q*b;remaining-=q
        if remaining<1e-12:break
    if remaining>1e-8:raise ValueError('Position cap makes full investment impossible')
    return value


def risk_weights(score,beta,residual_sigma,market_sigma,previous,*,risk_aversion=10.,alpha_scale=.002,
                 turnover_cost=.0015,beta_cap=.65,name_cap=.03):
    n=len(score)
    if not n:return np.array([]),dict()
    controls=[market_sigma,risk_aversion,alpha_scale,turnover_cost,beta_cap,name_cap]
    if not np.isfinite(controls).all() or market_sigma<0:
        raise ValueError('Nonfinite/invalid portfolio controls')
    arrays=[np.asarray(a,float) for a in (score,beta,residual_sigma,previous)]
    if not all(a.ndim==1 and len(a)==n and np.isfinite(a).all() for a in arrays):raise ValueError('Invalid known portfolio inputs')
    if risk_aversion<=0 or alpha_scale<=0 or turnover_cost<0 or not 0<name_cap<=1:
        raise ValueError('Invalid convex portfolio settings')
    s,b,r,p=arrays;b=np.clip(b,-1,3);r=np.clip(r,.005,.15);p=np.maximum(p,0)
    cap=max(name_cap,1/n);floor=minimum_beta(b,cap);limit=max(beta_cap,floor+1e-5)
    ms=float(np.clip(market_sigma,.003,.04))
    diagonal=2*risk_aversion*5*r*r
    market_coefficient=risk_aversion*5*ms*ms
    alpha=alpha_scale*(2*(rankdata(s)-1)/max(1,n-1)-1)
    tau=turnover_cost

    def at_duals(gamma,lam):
        center=(alpha-lam-gamma*b)/diagonal
        w=np.where(center>p+tau/diagonal,center-tau/diagonal,
                   np.where(center<p-tau/diagonal,center+tau/diagonal,p))
        return np.clip(w,0,cap)

    def allocation(gamma):
        bound=float(np.max(abs(alpha-gamma*b))+np.max(diagonal)*(max(cap,float(p.max()))+1)+tau+1)
        lo,hi=-bound,bound
        for _ in range(65):
            mid=(lo+hi)/2
            if at_duals(gamma,mid).sum()>1:lo=mid
            else:hi=mid
        lam=(lo+hi)/2
        return at_duals(gamma,lam),lam

    lo=2*market_coefficient*float(b.min());hi=2*market_coefficient*float(b.max())
    for _ in range(65):
        gamma=(lo+hi)/2;w,lam=allocation(gamma)
        if gamma<2*market_coefficient*float(b@w):lo=gamma
        else:hi=gamma
    gamma=(lo+hi)/2;w,lam=allocation(gamma)
    active=False
    if b@w>limit+1e-10:
        active=True;lo=2*market_coefficient*limit;hi=max(lo+.001,.01)
        for _ in range(60):
            probe,_=allocation(hi)
            if b@probe<=limit:break
            hi=2*hi+.01
        else:raise ValueError('Failed to bracket the feasible beta constraint')
        for _ in range(70):
            mid=(lo+hi)/2;probe,_=allocation(mid)
            if b@probe>limit:lo=mid
            else:hi=mid
        gamma=hi;w,lam=allocation(gamma)
    if abs(w.sum()-1)>1e-8 or w.max()>cap+1e-8 or b@w>limit+1e-7:
        raise ValueError('Convex portfolio primal constraints failed')
    eta=gamma-2*market_coefficient*float(b@w)
    if abs(eta)>1e-7 and not active:raise ValueError('Market-risk dual price is inconsistent')
    if eta<-1e-7 or abs(eta*(float(b@w)-limit))>1e-7:
        raise ValueError('Beta constraint complementary slackness failed')
    gradient=alpha-diagonal*w-gamma*b-lam
    free=(w>1e-7)&(w<cap-1e-7)
    moved=abs(w-p)>1e-7
    violation=np.where(moved,abs(gradient-tau*np.sign(w-p)),np.maximum(abs(gradient)-tau,0))
    error=float(violation[free].max()) if free.any() else 0.
    if error>1e-7:raise ValueError('Convex portfolio stationarity failed')
    info=dict(sum_weight=float(w.sum()),max_weight=float(w.max()),portfolio_beta=float(b@w),
        enforced_beta_cap=limit,minimum_feasible_beta=floor,beta_cap_relaxed=bool(floor>beta_cap),
        turnover_l1=float(abs(w-p).sum()),positive_names=int((w>1e-5).sum()),candidate_names=n,
        solver_status='monotone_dual_KKT_verified',market_sigma=ms,lambda_budget=lam,
        gamma_market=gamma,eta_beta=eta,kkt_free_max_error=error)
    return w,info
