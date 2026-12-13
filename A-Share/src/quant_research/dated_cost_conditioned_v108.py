"""Equivalent variable scaling for near-minimum-beta dated-cost allocations.

w = cap*z, |w-p| = cap*h and the power epigraph scales by cap**1.5.
The objective/feasible set and original-unit 2e-7 certificate are unchanged.
An independent original-objective KKT callback is mandatory.
"""
import numpy as np
from scipy import sparse
from quant_research.convex_risk_weights import minimum_beta


def solve(alpha,beta,cov,previous,buy_cost,sell_cost,*,power=None,extra_smoothing=0.,
          name_cap=.03,beta_cap=.65,risk=50.,certificate):
    import clarabel
    a,b,p,cb,cs=[np.asarray(v,float) for v in [alpha,beta,previous,buy_cost,sell_cost]]
    b=np.clip(b,-1,3);c=np.asarray(cov,float);n=len(a)
    if n<1 or any(x.shape!=(n,) or not np.isfinite(x).all() for x in [a,b,p,cb,cs]) or c.shape!=(n,n) or not np.isfinite(c).all():
        raise ValueError('Invalid conditioned allocation arrays')
    if min(cb.min(),cs.min(),extra_smoothing)<0 or risk<=0 or not 0<name_cap<=1 or abs(c-c.T).max()>1e-10 or np.linalg.eigvalsh(c).min()<-1e-9:
        raise ValueError('Invalid conditioned allocation controls')
    k=np.zeros(n) if power is None else np.asarray(power,float)
    if k.shape!=(n,) or not np.isfinite(k).all() or (k<0).any():raise ValueError('Invalid power coefficients')
    cap=max(name_cap,1/n);floor=minimum_beta(b,cap);limit=max(beta_cap,floor+1e-5)
    eye=sparse.eye(n,format='csc');zero=sparse.csc_matrix((n,n))
    P=sparse.block_diag([2*risk*cap**2*sparse.csc_matrix(c),sparse.csc_matrix((2*n,2*n))],format='csc')
    q=np.r_[-cap*(a-a.mean())+cap*(cb-cs)/2,cap*((cb+cs)/2+extra_smoothing),cap**1.5*k]
    def row(x,y):return sparse.hstack([x,y,zero],format='csc')
    A=sparse.vstack([sparse.csc_matrix(np.r_[np.ones(n),np.zeros(2*n)][None,:]),row(-eye,zero),row(eye,zero),
        row(eye,-eye),row(-eye,-eye),sparse.csc_matrix(np.r_[b,np.zeros(2*n)][None,:])],format='csc')
    bounds=np.r_[1/cap,np.zeros(n),np.ones(n),p/cap,-p/cap,limit/cap]
    rows=np.r_[3*np.arange(n),3*np.arange(n)+2];cols=np.r_[2*n+np.arange(n),np.arange(n)]
    power_rows=sparse.coo_matrix((-np.ones(2*n),(rows,cols)),shape=(3*n,3*n)).tocsc()
    A=sparse.vstack([A,power_rows],format='csc');bounds=np.r_[bounds,np.column_stack([np.zeros(n),np.ones(n),-p/cap]).ravel()]
    cones=[clarabel.ZeroConeT(1),clarabel.NonnegativeConeT(4*n+1)]+[clarabel.PowerConeT(2/3) for _ in range(n)]
    settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_iter=1200
    settings.tol_gap_abs=1e-11;settings.tol_gap_rel=1e-10;settings.tol_feas=1e-11
    failures=[]
    for scale in [1000.,10000.,100000.]:
        result=clarabel.DefaultSolver(sparse.triu(P*scale).tocsc(),q*scale,A,bounds,cones,settings).solve()
        if result.x is None:
            failures.append(dict(scale=scale,status=str(result.status),error='No primal point'));continue
        w=np.maximum(np.asarray(result.x[:n])*cap,0.)
        if not np.isfinite(w).all() or w.sum()<=0:
            failures.append(dict(scale=scale,status=str(result.status),error='Invalid weights'));continue
        w/=w.sum();delta=w-p
        feasibility=max(abs(w.sum()-1),float(w.max()-cap),float(b@w-limit))
        if feasibility>2e-7:
            failures.append(dict(scale=scale,status=str(result.status),primal_error=feasibility));continue
        halfwidth=(cb+cs)/2+extra_smoothing
        gradient=2*risk*(c@w)-a+(cb-cs)/2+1.5*k*np.sign(delta)*np.sqrt(abs(delta))
        try:
            cert=certificate(gradient,gradient,b,w,cap,max(0.,limit-b@w),delta=delta,halfwidth=halfwidth)
        except ValueError as exc:
            failures.append(dict(scale=scale,status=str(result.status),certificate_error=str(exc)));continue
        error=max(cert['epsilon'],cert['worst_stationarity'],cert['worst_complementarity'],
            cert['worst_abs_cost_complementarity'],cert['worst_dual_nonnegative_violation'])
        if error>2e-7:
            failures.append(dict(scale=scale,status=str(result.status),kkt_error=error));continue
        cost=float(cb@np.maximum(delta,0)+cs@np.maximum(-delta,0)+extra_smoothing*abs(delta).sum()+k@(abs(delta)**1.5))
        return w,dict(sum_weight=float(w.sum()),max_weight=float(w.max()),portfolio_beta=float(b@w),
            enforced_beta_cap=limit,minimum_feasible_beta=floor,beta_cap_relaxed=bool(floor>beta_cap),
            turnover_l1=float(abs(delta).sum()),candidate_names=n,positive_names=int((w>1e-5).sum()),
            solver_status=str(result.status),kkt_stationarity=cert['worst_stationarity'],kkt_primal=feasibility,
            kkt_cone=None,kkt_complementarity=max(cert['worst_complementarity'],cert['worst_abs_cost_complementarity']),
            cost_epigraph_error=None,expected_cost_fraction=cost,known_buy_cost_mean=float(cb.mean()),known_sell_cost_mean=float(cs.mean()),
            extra_smoothing=extra_smoothing,certificate_basis='independent_original_weight_KKT_LP',
            variable_scale=cap,objective_scale=scale,independent_kkt_epsilon=cert['epsilon'])
    raise ValueError('Conditioned original-unit certificate failed: '+str(failures))
