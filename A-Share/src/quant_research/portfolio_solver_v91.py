"""Same economic QP; accept reduced solver status only with the full KKT certificate.

V89's ADMM failures remain archived. This changes numerical solution, not the
budget, beta feasibility, alpha, cost, risk, capacity or cash objectives.
"""
import numpy as np
from scipy import sparse
from quant_research.convex_risk_weights import minimum_beta
from quant_research.portfolio_development_v89 import covariance,development_scope


def solve(alpha,beta,cov,previous,*,turnover=.0015,risk=50.,fraction=1.,cross=None,name_cap=.03,beta_cap=.65):
    import clarabel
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
    # Removing a common alpha constant preserves the fully invested optimum.
    q=np.r_[-(a-a.mean())+2*risk*cross,np.full(n,turnover)]
    eye=sparse.eye(n,format='csc');zero=sparse.csc_matrix((n,n))
    equality=sparse.csc_matrix(np.r_[np.ones(n),np.zeros(n)][None,:])
    inequalities=sparse.vstack([sparse.hstack([-eye,zero]),sparse.hstack([eye,zero]),
        sparse.hstack([eye,-eye]),sparse.hstack([-eye,-eye]),sparse.csc_matrix(np.r_[b,np.zeros(n)][None,:])],format='csc')
    A=sparse.vstack([equality,inequalities],format='csc');bound=np.r_[1,np.zeros(n),np.full(n,cap),p,-p,limit]
    cones=[clarabel.ZeroConeT(1),clarabel.NonnegativeConeT(4*n+1)]
    settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_iter=300
    settings.tol_gap_abs=1e-11;settings.tol_gap_rel=1e-10;settings.tol_feas=1e-11
    solver=clarabel.DefaultSolver(sparse.triu(P).tocsc(),q,A,bound,cones,settings);result=solver.solve()
    if str(result.status) not in ['Solved','AlmostSolved']:raise ValueError('Interior-point QP failed: '+str(result.status))
    x=np.asarray(result.x);dual=np.asarray(result.z);slack=np.asarray(result.s)
    stationarity=float(np.max(abs(P@x+q+A.T@dual)));primal=float(np.max(abs(A@x+slack-bound)))
    complement=float(np.max(abs(dual[1:]*slack[1:])))
    w=np.maximum(x[:n],0);w/=w.sum()
    if stationarity>2e-7 or primal>2e-7 or complement>2e-7 or (slack[1:]<-2e-7).any() or (dual[1:]<-2e-7).any() or w.max()>cap+2e-7 or b@w>limit+2e-7:
        raise ValueError('Interior-point KKT/primal certificate failed')
    return w,dict(sum_weight=float(w.sum()),max_weight=float(w.max()),portfolio_beta=float(b@w),
        enforced_beta_cap=limit,minimum_feasible_beta=floor,beta_cap_relaxed=bool(floor>beta_cap),
        turnover_l1=float(abs(w-p).sum()),positive_names=int((w>1e-5).sum()),candidate_names=n,
        kkt_stationarity=stationarity,kkt_primal=primal,kkt_complementarity=complement,solver_status=str(result.status),
        alpha_min=float(a.min()),alpha_max=float(a.max()),alpha_std=float(a.std()),risk_fraction=fraction)
