"""Guard regression, archived finite-input invariance and independent QP oracle."""
import importlib.util,json
import numpy as np
from scipy.optimize import minimize,LinearConstraint,Bounds
from scipy.stats import rankdata
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.convex_risk_weights import risk_weights
from audit_remaining_v77 import B,save


def main():
    require(not (B/'delivery_release.json').exists(),'Optimizer audit sealed')
    source=ROOT/'scripts/legacy/v76/convex_risk_weights.py';spec=importlib.util.spec_from_file_location('prior_risk_solver',source);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    rng=np.random.default_rng(42);rows=[];invalid=0
    for key in ['market_sigma','risk_aversion','alpha_scale','turnover_cost','beta_cap','name_cap']:
        for value in [np.nan,np.inf,-np.inf]:
            args=dict(score=np.arange(40),beta=np.full(40,.5),residual_sigma=np.full(40,.02),market_sigma=.01,previous=np.full(40,.025));args[key]=value
            try:risk_weights(**args)
            except ValueError:invalid+=1
            else:raise ValueError('Nonfinite optimizer control accepted: '+key)
    for i in range(32):
        n=40 if i<24 else 80;s=rng.normal(size=n);b=rng.uniform(-.2,1.5,n);r=rng.uniform(.005,.09,n);p=rng.dirichlet(np.ones(n));ms=float(rng.uniform(.005,.03));tau=float(rng.choice([0,.0015,.005]));cap=.03;beta_cap=float(rng.choice([.1,.65,1.]))
        w,info=risk_weights(s,b,r,ms,p,turnover_cost=tau,beta_cap=beta_cap);legacy,_=old.risk_weights(s,b,r,ms,p,turnover_cost=tau,beta_cap=beta_cap)
        require(np.array_equal(w,legacy),'Valid-input optimizer behavior changed')
        cov=50*(np.diag(r*r)+ms*ms*np.outer(b,b));alpha=.002*(2*(rankdata(s)-1)/(n-1)-1)
        def fun(z):
            ww=z[:n];value=ww@cov@ww-alpha@ww+tau*z[n:].sum();jac=np.r_[2*cov@ww-alpha,np.full(n,tau)];return value,jac
        a=np.zeros((2+2*n,2*n));a[0,:n]=1;a[1,:n]=b;a[2:2+n,:n]=np.eye(n);a[2:2+n,n:]=-np.eye(n);a[2+n:,:n]=-np.eye(n);a[2+n:,n:]=-np.eye(n)
        lower=np.r_[1.,-np.inf,np.full(2*n,-np.inf)];upper=np.r_[1.,info['enforced_beta_cap'],p,-p]
        sol=minimize(fun,np.r_[w,abs(w-p)],jac=True,method='SLSQP',bounds=Bounds(np.zeros(2*n),np.r_[np.full(n,cap),np.full(n,np.inf)]),constraints=LinearConstraint(a,lower,upper),options=dict(ftol=1e-12,maxiter=2000))
        gap=fun(np.r_[w,abs(w-p)])[0]-sol.fun;require(sol.success and abs(gap)<1e-8,'Independent QP oracle discrepancy')
        rows.append(dict(case=i,n=n,objective_gap=float(gap),identical_finite_weights=True,oracle_success=bool(sol.success)))
    save(B/'optimizer_acceptance.json',dict(status='PASS',invalid_controls_rejected=invalid,finite_legacy_cases=32,independent_oracle_cases=32,cases=rows,
        historical_input_guard_checks='All saved market_sigma diagnostics and original fixed finite controls verified by account audit',source_sha256=sha256(__file__)))
    print('Optimizer guards and independent oracle PASS',flush=True)


if __name__=='__main__':main()
