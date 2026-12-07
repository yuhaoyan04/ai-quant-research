"""Convex L1 + square-root price-impact costs with a monotone dual solver.

Impact cost is eta*sigma*sqrt(B/D)*abs(w-p)**1.5. D is an estimated
window turnover known before the order. Negative net inventory centers remain
negative: clipping them would change this nonlinear objective.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .convex_risk_weights import risk_weights,minimum_beta


def lagged_tail_amount(frame,window=20,min_periods=5):
    f=frame[['security_id','trade_date','amount']].copy()
    f['trade_date']=pd.to_datetime(f.trade_date)
    if f.duplicated(['security_id','trade_date']).any():raise ValueError('Duplicate tail stock-day')
    f=f.sort_values(['security_id','trade_date']).reset_index(drop=True)
    f['amount']=pd.to_numeric(f.amount,errors='coerce').where(lambda s:s.ge(0))
    f['estimated_bar_amount']=f.groupby('security_id',sort=False).amount.transform(
        lambda s:s.shift(1).rolling(window,min_periods=min_periods).mean())
    f['known_date']=f.groupby('security_id',sort=False).trade_date.shift(1)
    if not (f.known_date.isna()|f.known_date.lt(f.trade_date)).all():raise ValueError('Tail estimate uses future volume')
    return f[['security_id','trade_date','estimated_bar_amount','known_date']]


def impact_weights(score,beta,residual_sigma,market_sigma,previous,trade_sigma,
                   expected_bar_amount,budget,*,eta=.5,risk_aversion=10.,alpha_scale=.002,
                   turnover_cost=.0015,beta_cap=.65,name_cap=.03):
    if eta<0 or not np.isfinite(eta) or budget<=0 or not np.isfinite(budget):raise ValueError('Invalid impact settings')
    if eta==0:
        w,info=risk_weights(score,beta,residual_sigma,market_sigma,previous,
            risk_aversion=risk_aversion,alpha_scale=alpha_scale,turnover_cost=turnover_cost,beta_cap=beta_cap,name_cap=name_cap)
        return w,dict(info,expected_impact_cost=0.,optimizer_impact_eta=0.)
    arrays=[np.asarray(a,float) for a in (score,beta,residual_sigma,previous,trade_sigma,expected_bar_amount)]
    n=len(arrays[0])
    if not n or any(a.shape!=(n,) or not np.isfinite(a).all() for a in arrays):raise ValueError('Invalid impact inputs')
    if (arrays[-1]<=0).any() or risk_aversion<=0 or alpha_scale<=0 or turnover_cost<0 or not 0<name_cap<=1:
        raise ValueError('Invalid convex settings or historical liquidity')
    s,b,r,p,sigma,amount=arrays
    b=np.clip(b,-1,3);r=np.clip(r,.005,.15);sigma=np.clip(sigma,.005,.15)
    cap=max(name_cap,1/n);floor=minimum_beta(b,cap);limit=max(beta_cap,floor+1e-5)
    ms=float(np.clip(market_sigma,.003,.04));diagonal=2*risk_aversion*5*r*r
    market_coefficient=risk_aversion*5*ms*ms
    alpha=alpha_scale*(2*(rankdata(s)-1)/max(1,n-1)-1)
    coefficient=eta*sigma*np.sqrt(budget/amount);kappa=1.5*coefficient;tau=turnover_cost

    def at_duals(gamma,lam):
        z=alpha-lam-gamma*b-diagonal*p
        rhs=np.maximum(abs(z)-tau,0)
        root=2*rhs/(kappa+np.sqrt(kappa*kappa+4*diagonal*rhs))
        return np.clip(p+np.sign(z)*root*root,0,cap)

    def allocation(gamma):
        distance=max(cap,float(abs(p).max()))+1
        bound=float(abs(alpha-gamma*b).max()+diagonal.max()*distance+kappa.max()*np.sqrt(distance)+tau+1)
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
    gamma=(lo+hi)/2;w,lam=allocation(gamma);active=False
    if b@w>limit+1e-10:
        active=True;lo=2*market_coefficient*limit;hi=max(lo+.001,.01)
        for _ in range(60):
            if b@allocation(hi)[0]<=limit:break
            hi=2*hi+.01
        else:raise ValueError('Cannot bracket impact beta constraint')
        for _ in range(70):
            mid=(lo+hi)/2
            if b@allocation(mid)[0]>limit:lo=mid
            else:hi=mid
        gamma=hi;w,lam=allocation(gamma)
    eta_beta=gamma-2*market_coefficient*float(b@w)
    if abs(w.sum()-1)>1e-8 or w.max()>cap+1e-8 or b@w>limit+1e-7:raise ValueError('Impact primal certificate failed')
    if eta_beta<-1e-7 or abs(eta_beta*(float(b@w)-limit))>1e-7 or (not active and abs(eta_beta)>1e-7):
        raise ValueError('Impact beta dual certificate failed')
    delta=w-p;gradient=alpha-diagonal*w-gamma*b-lam
    subgradient=np.sign(delta)*(tau+kappa*np.sqrt(abs(delta)))
    # sqrt(abs(delta)) has a steep derivative near zero. A small but nonzero
    # trade is not the L1 kink: treating abs(delta)<1e-7 as zero can invent a
    # residual far above 1e-7 while the analytic proximal solve is correct.
    subgradient=np.where(delta!=0,subgradient,np.clip(gradient,-tau,tau))
    residual=gradient-subgradient
    free=(w>1e-7)&(w<cap-1e-7)
    violation=np.where(w<=1e-7,np.maximum(residual,0),
                       np.where(w>=cap-1e-7,np.maximum(-residual,0),abs(residual)))
    error=float(abs(residual[free]).max()) if free.any() else 0.
    full_error=float(violation.max())
    if full_error>1e-7:raise ValueError('Impact stationarity certificate failed')
    return w,dict(sum_weight=float(w.sum()),max_weight=float(w.max()),portfolio_beta=float(b@w),
        enforced_beta_cap=limit,minimum_feasible_beta=floor,beta_cap_relaxed=bool(floor>beta_cap),
        turnover_l1=float(abs(delta).sum()),positive_names=int((w>1e-5).sum()),candidate_names=n,
        solver_status='convex_impact_monotone_dual_KKT_verified',market_sigma=ms,lambda_budget=lam,
        gamma_market=gamma,eta_beta=eta_beta,kkt_free_max_error=error,kkt_max_error=full_error,
        expected_impact_cost=float((coefficient*abs(delta)**1.5).sum()),optimizer_impact_eta=eta)
