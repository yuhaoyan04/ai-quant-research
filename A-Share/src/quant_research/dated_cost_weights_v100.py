"""Long-only QP/power-cone allocation with known dated side costs.

This changes pre-trade utility only. Actual fees, fills, spread, impact and
participation remain the unchanged ledger's responsibility.
"""
from decimal import Decimal
import numpy as np
from scipy import sparse
from quant_research.convex_risk_weights import minimum_beta


def cost_rates(schedule,day,code,price,*,reference_notional=500000.,half_spread_bps=2.,half_tick=.005):
    if not np.isfinite(price) or price<=0 or reference_notional<=0:raise ValueError('Invalid known price/cost notional')
    notional=Decimal(str(reference_notional))
    spread=max(half_spread_bps/10000,half_tick/price)
    buy=float(schedule.quote(day,code,'buy',notional).total)/reference_notional+spread
    sell=float(schedule.quote(day,code,'sell',notional).total)/reference_notional+spread
    return buy,sell


def impact_coefficient(sigma,adv,budget,coefficient=.5):
    sigma,adv=np.asarray(sigma,float),np.asarray(adv,float)
    if sigma.shape!=adv.shape or not np.isfinite(sigma).all() or not np.isfinite(adv).all() or (sigma<=0).any() or (adv<=0).any() or budget<=0:
        raise ValueError('Invalid known volatility/ADV/budget')
    # Integral of c*sigma*sqrt(executed_notional/ADV); cash fraction relative to sleeve budget.
    return (2/3)*coefficient*sigma*np.sqrt(budget/adv)


def solve(alpha,beta,cov,previous,buy_cost,sell_cost,*,power=None,extra_smoothing=0.,name_cap=.03,beta_cap=.65,risk=50.):
    import clarabel
    a,b,p,cb,cs=[np.asarray(v,float) for v in [alpha,beta,previous,buy_cost,sell_cost]];b=np.clip(b,-1,3);n=len(a);c=np.asarray(cov,float)
    if n<1 or any(v.shape!=(n,) or not np.isfinite(v).all() for v in [a,b,p,cb,cs]) or c.shape!=(n,n) or not np.isfinite(c).all():
        raise ValueError('Invalid dated-cost allocation arrays')
    if (cb<0).any() or (cs<0).any() or extra_smoothing<0 or risk<=0 or not 0<name_cap<=1:raise ValueError('Invalid dated-cost controls')
    if abs(c-c.T).max()>1e-10 or np.linalg.eigvalsh(c).min()<-1e-9:raise ValueError('Covariance must be PSD')
    k=None if power is None else np.asarray(power,float)
    if k is not None and (k.shape!=(n,) or not np.isfinite(k).all() or (k<=0).any()):raise ValueError('Positive power-cost coefficients required')
    blocks=3 if k is not None else 2;dim=blocks*n;cap=max(name_cap,1/n);floor=minimum_beta(b,cap);limit=max(beta_cap,floor+1e-5)
    P=sparse.block_diag([sparse.csc_matrix(2*risk*c),sparse.csc_matrix(((blocks-1)*n,(blocks-1)*n))],format='csc')
    q=np.r_[-(a-a.mean())+(cb-cs)/2,(cb+cs)/2+extra_smoothing]
    if k is not None:q=np.r_[q,k]
    eye=sparse.eye(n,format='csc');zero=sparse.csc_matrix((n,n));tail=sparse.csc_matrix((n,n))
    def row(left,absolute):return sparse.hstack([left,absolute]+([tail] if k is not None else []),format='csc')
    equality=sparse.csc_matrix(np.r_[np.ones(n),np.zeros((blocks-1)*n)][None,:])
    inequalities=sparse.vstack([row(-eye,zero),row(eye,zero),row(eye,-eye),row(-eye,-eye),
        sparse.csc_matrix(np.r_[b,np.zeros((blocks-1)*n)][None,:])],format='csc')
    A=sparse.vstack([equality,inequalities],format='csc');bound=np.r_[1,np.zeros(n),np.full(n,cap),p,-p,limit]
    cones=[clarabel.ZeroConeT(1),clarabel.NonnegativeConeT(4*n+1)]
    if k is not None:
        # s=(u,1,w-p) in K_(2/3) implies u>=|w-p|^(3/2).
        rows=np.r_[3*np.arange(n),3*np.arange(n)+2];cols=np.r_[2*n+np.arange(n),np.arange(n)]
        power_rows=sparse.coo_matrix((-np.ones(2*n),(rows,cols)),shape=(3*n,dim)).tocsc()
        power_bound=np.column_stack([np.zeros(n),np.ones(n),-p]).ravel()
        A=sparse.vstack([A,power_rows],format='csc');bound=np.r_[bound,power_bound];cones += [clarabel.PowerConeT(2/3) for _ in range(n)]
    settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_iter=300;settings.tol_gap_abs=1e-10;settings.tol_gap_rel=1e-9;settings.tol_feas=1e-10
    result=clarabel.DefaultSolver(sparse.triu(P).tocsc(),q,A,bound,cones,settings).solve()
    if str(result.status) not in ['Solved','AlmostSolved']:raise ValueError('Dated-cost solver failed: '+str(result.status))
    x=np.asarray(result.x);z=np.asarray(result.z);slack=np.asarray(result.s);linear_end=4*n+2
    stationarity=float(np.max(abs(P@x+q+A.T@z)));primal=float(np.max(abs(A@x+slack-bound)))
    cone_error=max(0.,-float(np.min(slack[1:linear_end])),-float(np.min(z[1:linear_end])))
    complement=float(np.max(abs(slack[1:linear_end]*z[1:linear_end])))
    if k is not None:
        ps=slack[linear_end:].reshape(n,3);zs=z[linear_end:].reshape(n,3)
        cone_error=max(cone_error,float(np.max(-ps[:,:2])),float(np.max(-zs[:,:2])),
            float(np.max(abs(ps[:,2])-np.maximum(ps[:,0],0)**(2/3)*np.maximum(ps[:,1],0)**(1/3))),
            float(np.max(abs(zs[:,2])-np.maximum(zs[:,0]/(2/3),0)**(2/3)*np.maximum(zs[:,1]/(1/3),0)**(1/3))))
        complement=max(complement,float(np.max(abs(np.sum(ps*zs,axis=1)))))
    w=np.maximum(x[:n],0);w/=w.sum();delta=w-p
    true_cost=float(cb@np.maximum(delta,0)+cs@np.maximum(-delta,0)+extra_smoothing*abs(delta).sum())
    if k is not None:true_cost+=float(k@(abs(delta)**1.5))
    epi_cost=float(((cb+cs)/2+extra_smoothing)@x[n:2*n]+((cb-cs)/2)@delta)
    if k is not None:epi_cost+=float(k@x[2*n:])
    cost_gap=abs(epi_cost-true_cost)
    if max(stationarity,primal,cone_error,complement,cost_gap)>2e-7 or w.max()>cap+2e-7 or b@w>limit+2e-7:
        raise ValueError('Dated-cost independent KKT/cone certificate failed')
    return w,dict(sum_weight=float(w.sum()),max_weight=float(w.max()),portfolio_beta=float(b@w),enforced_beta_cap=limit,
        minimum_feasible_beta=floor,beta_cap_relaxed=bool(floor>beta_cap),turnover_l1=float(abs(delta).sum()),
        candidate_names=n,positive_names=int((w>1e-5).sum()),solver_status=str(result.status),kkt_stationarity=stationarity,
        kkt_primal=primal,kkt_cone=cone_error,kkt_complementarity=complement,cost_epigraph_error=cost_gap,
        expected_cost_fraction=true_cost,known_buy_cost_mean=float(cb.mean()),known_sell_cost_mean=float(cs.mean()),extra_smoothing=extra_smoothing)
