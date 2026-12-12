"""Observed-period development: causal covariance and explicit return-unit alpha.

No price/factor/label repairs or execution relaxations occur in this module.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from quant_research.convex_risk_weights import minimum_beta


def development_scope(path, first, last):
    import yaml
    c=yaml.safe_load(Path(path).read_text()); a=c['authorization']
    if a['state']!='AUTHORIZED_DEVELOPMENT' or not a['model_selection_enabled'] or a['independent_holdout']:
        raise ValueError('Observed-period development authorization required')
    if not pd.Timestamp(c['start_inclusive'])<=pd.Timestamp(first)<=pd.Timestamp(last)<pd.Timestamp(c['end_exclusive']):
        raise ValueError('Outside development interval')
    return c


def covariance(returns, beta, residual, market_returns, market_sigma, *, shrink=.5, minimum=20):
    """PSD covariance. Missing residual observations equal their column mean.

    Columns are normalized by their *observed* centered sum of squares. Sparse
    columns receive independent, positive residual variance, not zero risk.
    The caller must slice returns at the signal close before calling.
    """
    x=np.asarray(returns,float);b=np.clip(np.asarray(beta,float),-1,3)
    r=np.clip(np.asarray(residual,float),.005,.15);m=np.asarray(market_returns,float)
    if x.ndim!=2 or x.shape!=(len(m),len(b)) or r.shape!=b.shape or not 0<=shrink<=1:
        raise ValueError('Invalid covariance inputs')
    if not np.isfinite(b).all() or not np.isfinite(r).all() or not np.isfinite(market_sigma) or market_sigma<0:
        raise ValueError('Invalid known risk exposures')
    e=x-m[:,None]*b;valid=np.isfinite(e);count=valid.sum(axis=0)
    mean=np.nansum(e,axis=0)/np.maximum(count,1)
    z=np.where(valid,e-mean,0.);norm=np.sqrt(np.sum(z*z,axis=0))
    ok=(count>=minimum)&(norm>1e-12);z[:,~ok]=0.;z/=np.where(ok,norm,1.)
    corr=z.T@z;corr[np.diag_indices(len(b))]+=~ok
    corr=(1-shrink)*corr+shrink*np.eye(len(b))
    ms=float(np.clip(market_sigma,.003,.04))
    out=corr*r[:,None]*r[None,:]+ms*ms*np.outer(b,b)
    return (out+out.T)*.5


def solve(alpha,beta,cov,previous,*,turnover=.0015,risk=50.,fraction=1.,cross=None,name_cap=.03,beta_cap=.65):
    """min risk*f*w'Cov*w + 2*risk*w'cross - alpha'w + tau*|w-p|.

    fraction=1,cross=0 gives the old per-sleeve objective. Whole-account risk
    uses actual sleeve/account fraction and Cov(candidate,other_actual)*h.
    Negative actual-net reference quantities are legal; they are not clipped.
    """
    import osqp
    a,b,p=[np.asarray(v,float) for v in [alpha,beta,previous]];b=np.clip(b,-1,3);c=np.asarray(cov,float);n=len(a)
    cross=np.zeros(n) if cross is None else np.asarray(cross,float)
    if n<1 or any(v.shape!=(n,) or not np.isfinite(v).all() for v in [a,b,p,cross]) or c.shape!=(n,n) or not np.isfinite(c).all():
        raise ValueError('Invalid portfolio inputs')
    if not 0<fraction<=1 or turnover<0 or risk<=0 or not 0<name_cap<=1:
        raise ValueError('Invalid portfolio controls')
    if np.max(abs(c-c.T))>1e-10 or np.linalg.eigvalsh(c).min()<-1e-9:
        raise ValueError('Covariance must be symmetric PSD')
    cap=max(name_cap,1/n);floor=minimum_beta(b,cap);limit=max(beta_cap,floor+1e-5)
    P=sparse.block_diag([sparse.csc_matrix(2*risk*fraction*c),sparse.csc_matrix((n,n))],format='csc')
    q=np.r_[-a+2*risk*cross,np.full(n,turnover)]
    eye=sparse.eye(n,format='csc');zero=sparse.csc_matrix((n,n))
    A=sparse.vstack([sparse.hstack([eye,zero]),sparse.hstack([eye,-eye]),sparse.hstack([-eye,-eye]),
        sparse.csc_matrix(np.r_[np.ones(n),np.zeros(n)][None,:]),sparse.csc_matrix(np.r_[b,np.zeros(n)][None,:])],format='csc')
    lo=np.r_[np.zeros(n),np.full(2*n,-np.inf),1,-np.inf];hi=np.r_[np.full(n,cap),p,-p,1,limit]
    solver=osqp.OSQP();solver.setup(P=sparse.triu(P).tocsc(),q=q,A=A,l=lo,u=hi,
        eps_abs=1e-9,eps_rel=1e-9,max_iter=50000,polishing=True,verbose=False)
    result=solver.solve(raise_error=False)
    if result.info.status_val not in [1,2] or result.x is None:raise ValueError('Portfolio QP failed: '+result.info.status)
    stationarity=float(np.max(abs(P@result.x+q+A.T@result.y)))
    ax=A@result.x;primal=max(float(np.max(lo-ax)),float(np.max(ax-hi)),0.)
    w=np.maximum(result.x[:n],0);w/=w.sum()
    if stationarity>2e-7 or primal>2e-7 or w.max()>cap+2e-7 or b@w>limit+2e-7:
        raise ValueError('Portfolio KKT/primal certificate failed')
    return w,dict(sum_weight=float(w.sum()),max_weight=float(w.max()),portfolio_beta=float(b@w),
        enforced_beta_cap=limit,minimum_feasible_beta=floor,beta_cap_relaxed=bool(floor>beta_cap),
        turnover_l1=float(abs(w-p).sum()),positive_names=int((w>1e-5).sum()),candidate_names=n,
        kkt_stationarity=stationarity,kkt_primal=primal,solver_status=result.info.status,
        alpha_min=float(a.min()),alpha_max=float(a.max()),alpha_std=float(a.std()),risk_fraction=fraction)
