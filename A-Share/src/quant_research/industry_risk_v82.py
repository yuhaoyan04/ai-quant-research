"""Long-only risk/L1 QP with dated-sector ceilings and explicit minimum feasibility slack."""
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.stats import rankdata
from quant_research.convex_risk_weights import minimum_beta

def industry_weights(score,beta,residual,market_sigma,previous,industries,benchmark,
                     *,name_cap=.03,beta_cap=.65,active_limit=.10,turnover_cost=.0015):
    import osqp
    s,b,r,p=[np.asarray(v,float) for v in [score,beta,residual,previous]]
    groups=np.asarray(industries,str);n=len(s)
    if not n or any(v.shape!=(n,) or not np.isfinite(v).all() for v in [s,b,r,p]) or groups.shape!=(n,):
        raise ValueError("Invalid causal industry QP input")
    if not np.isfinite(market_sigma) or market_sigma<0 or not 0<name_cap<=1 or active_limit<0:
        raise ValueError("Invalid industry controls")
    if any(not np.isfinite(v) or v<0 for v in benchmark.values()) or abs(sum(benchmark.values())-1)>1e-8:
        raise ValueError("Invalid contemporaneous industry benchmark")
    b=np.clip(b,-1,3);r=np.clip(r,.005,.15);p=np.maximum(p,0)
    cap=max(name_cap,1/n);limit=max(beta_cap,minimum_beta(b,cap)+1e-5)
    labels=sorted(set(groups))
    sector=np.array([groups==g for g in labels],float)
    requested=np.array([min(1,benchmark.get(g,0)+active_limit) for g in labels])
    # Find smallest COMMON added sector ceiling needed by these candidates and beta/name limits.
    lp=linprog(np.r_[np.zeros(n),1.],A_ub=np.vstack([np.c_[sector,-np.ones(len(labels))],np.r_[b,0][None,:]]),
        b_ub=np.r_[requested,limit],A_eq=np.r_[np.ones(n),0][None,:],b_eq=[1],
        bounds=[(0,cap)]*n+[(0,1)],method="highs")
    if not lp.success:raise ValueError("Industry/name/beta feasibility LP failed: "+lp.message)
    slack=max(0,float(lp.x[-1]));ceilings=np.minimum(1,requested+slack+1e-7)
    ms=np.clip(market_sigma,.003,.04)
    covariance=np.diag(r*r)+ms*ms*np.outer(b,b)
    alpha=.002*(2*(rankdata(s)-1)/max(1,n-1)-1)
    # Objective 50*w'Cov*w-alpha'w+tau*sum(z), z>=abs(w-p).
    q=np.r_[-alpha,np.full(n,turnover_cost)]
    quadratic=sparse.block_diag([sparse.csc_matrix(100*covariance),sparse.csc_matrix((n,n))],format="csc")
    eye=sparse.eye(n,format="csc");zero=sparse.csc_matrix((n,n))
    A=sparse.vstack([sparse.hstack([eye,zero]),sparse.hstack([eye,-eye]),sparse.hstack([-eye,-eye]),
        sparse.csc_matrix(np.r_[np.ones(n),np.zeros(n)][None,:]),
        sparse.csc_matrix(np.r_[b,np.zeros(n)][None,:]),
        sparse.hstack([sparse.csc_matrix(sector),sparse.csc_matrix((len(labels),n))])],format="csc")
    lo=np.r_[np.zeros(n),np.full(2*n,-np.inf),1,-np.inf,np.full(len(labels),-np.inf)]
    hi=np.r_[np.full(n,cap),p,-p,1,limit,ceilings]
    solver=osqp.OSQP()
    solver.setup(P=sparse.triu(quadratic).tocsc(),q=q,A=A,l=lo,u=hi,eps_abs=1e-9,eps_rel=1e-9,
                 max_iter=50000,polishing=True,verbose=False)
    solver.warm_start(x=np.r_[lp.x[:n],abs(lp.x[:n]-p)])
    result=solver.solve(raise_error=False)
    if result.info.status_val not in [1,2] or result.x is None:
        raise ValueError("Industry risk QP failed: "+result.info.status)
    w=np.maximum(result.x[:n],0);w/=w.sum()
    if w.max()>cap+2e-7 or b@w>limit+2e-7 or (sector@w>ceilings+2e-7).any():
        raise ValueError("Industry QP primal certificate failed")
    stationarity=np.max(abs(quadratic@result.x+q+A.T@result.y))
    if stationarity>2e-6:raise ValueError("Industry QP stationarity failed")
    return w,dict(sum_weight=float(w.sum()),max_weight=float(w.max()),portfolio_beta=float(b@w),
        enforced_beta_cap=limit,industry_minimum_common_slack=slack,industry_active_limit=active_limit,
        max_industry_weight=float((sector@w).max()),kkt_stationarity=float(stationarity),
        industry_constraints=len(labels),positive_names=int((w>1e-5).sum()),candidate_names=n,
        solver_status=result.info.status)
