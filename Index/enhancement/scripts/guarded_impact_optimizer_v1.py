"""Prior-close whole-account allocation with funded costs and exact power-cone impact."""
import numpy as np
import clarabel
from scipy import sparse as sp


def solve_guarded(b,current,alpha,h,beta,root,d,adv,vol,nav,base_fee,stamp_fee,*,
                  outside=None,locked=None,share=.04,name=.004,beta_limit=.04,risk_cap=.0064):
    b,current,alpha,beta,d,adv,vol=map(lambda x:np.asarray(x,float),(b,current,alpha,beta,d,adv,vol))
    h=np.asarray(h,float);root=np.asarray(root,float)
    n=len(b);k=len(root);total=4*n+k
    if outside is None:outside=b==0
    if locked is None:locked=np.zeros(n,bool)
    if (not all(np.isfinite(x).all() for x in (b,current,alpha,h,beta,root,d,adv,vol))
        or abs(b.sum()-1)>1e-8 or (b<0).any() or (current<0).any() or current.sum()>1+1e-8):
        raise ValueError('Finite, normalized benchmark and funded current account required')
    a0=0;u0=n;v0=2*n;z0=3*n;t0=3*n+k
    eye=sp.eye(n,format='csc');one=sp.csc_matrix(np.ones((1,n)))
    def block(a=None,u=None,v=None,z=None,t=None,rows=None):
        values=[a,u,v,z,t];sizes=[n,n,n,k,n]
        rows=next(x.shape[0] for x in values if x is not None) if rows is None else rows
        return sp.hstack([sp.csc_matrix((rows,size)) if x is None else sp.csc_matrix(x) for x,size in zip(values,sizes)],format='csc')
    equality=block(a=-root,z=sp.eye(k))
    upper=np.minimum(np.maximum(.01,b)-b,name)
    lower=np.maximum(-b,-name)
    upper[outside]=np.minimum(upper[outside],current[outside])
    lower[locked]=np.maximum(lower[locked],current[locked]-b[locked])
    upper[locked]=np.minimum(upper[locked],current[locked]-b[locked])
    if (lower>upper+1e-10).any():return None,'locked_name_infeasible',{}
    x=current-b
    turn_limit=1. if current.sum()<1e-8 else .15
    capacity=np.maximum(0,.05*adv/nav)
    capacity[locked]=0.
    expo=np.vstack([h.T,beta]);width=np.r_[np.full(h.shape[1],.016),beta_limit]
    # t is a rescaled impact epigraph; each s_i remains strictly positive for basket exits.
    scale=np.maximum(b,.0001)
    coeff=np.divide(.5*vol*np.sqrt(nav),np.sqrt(adv),out=np.zeros(n),where=adv>0)
    impact=coeff*np.sqrt(scale)
    funding=block(a=(1-stamp_fee/2)*one,u=(base_fee+stamp_fee/2)*one,t=impact[None,:])
    limits=sp.vstack([block(a=eye),block(a=-eye),block(a=eye,u=-eye),block(a=-eye,u=-eye),
        block(a=eye,v=-eye),block(a=-eye,v=-eye),block(u=eye),
        block(a=expo),block(a=-expo),block(a=one),block(a=-one),
        block(a=-one,v=one),block(u=one),funding],format='csc')
    rhs=np.r_[upper,-lower,x,-x,np.zeros(2*n),capacity,width,width,0.,.005,2*share,2*turn_limit,-stamp_fee*x.sum()/2]
    risk=sp.vstack([block(rows=1),block(a=-sp.diags(np.sqrt(d))),block(z=-sp.eye(k))],format='csc')
    # (t_i, 100*s_i, u_i) in PowerCone(2/3), with all portfolio variables in percentage points.
    ri=np.r_[3*np.arange(n),3*np.arange(n)+2]
    ci=np.r_[t0+np.arange(n),u0+np.arange(n)]
    power=sp.csc_matrix((-np.ones(2*n),(ri,ci)),shape=(3*n,total))
    power_rhs=np.zeros(3*n);power_rhs[1::3]=scale
    matrix=sp.vstack([equality,limits,risk,power],format='csc')
    rhs=np.r_[np.zeros(k),rhs,risk_cap/np.sqrt(252),np.zeros(n+k),power_rhs]
    penalty=25.
    P=sp.diags(np.r_[2*penalty*d,np.zeros(2*n),np.full(k,2*penalty),np.zeros(n)],format='csc')
    q=np.r_[-alpha-stamp_fee/2,np.full(n,base_fee+stamp_fee/2),np.zeros(n+k),impact]
    cones=[clarabel.ZeroConeT(k),clarabel.NonnegativeConeT(limits.shape[0]),clarabel.SecondOrderConeT(1+n+k)]
    cones += [clarabel.PowerConeT(2/3) for _ in range(n)]
    settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_threads=1;settings.max_iter=160
    settings.tol_feas=1e-8;settings.tol_gap_abs=settings.tol_gap_rel=1e-7
    result=clarabel.DefaultSolver(P,q*100,matrix,rhs*100,cones,settings).solve()
    status=str(result.status)
    if status not in {'Solved','AlmostSolved'}:return None,status,{}
    a=np.asarray(result.x[:n])/100;w=b+a;trade=w-current
    expected_cost=base_fee*np.abs(trade).sum()+stamp_fee*np.maximum(-trade,0).sum()+coeff@(np.abs(trade)**1.5)
    te=np.sqrt(252*(np.square(root@a).sum()+d@a**2))
    cash=1-w.sum();active_share=(np.abs(a).sum()+cash)/2
    tol=2e-6
    if ((a>upper+tol).any() or (a<lower-tol).any() or (np.abs(trade)>capacity+tol).any()
        or (np.abs(expo@a)>width+tol).any() or cash < -tol or cash>.005+tol
        or active_share>share+tol or np.abs(trade).sum()>2*turn_limit+tol or te>risk_cap+tol
        or w.sum()+expected_cost>1+tol):return None,'constraint_audit_failed',{}
    diagnostics=dict(predicted_te=te,predicted_active_share=active_share,planned_cash=cash,expected_cost=expected_cost,
        funding_margin=1-w.sum()-expected_cost,primal_residual=float(result.r_prim),dual_residual=float(result.r_dual))
    return np.maximum(w,0),status,diagnostics
