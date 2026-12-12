import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata
from quant_research.industry_risk_v82 import industry_weights

def test_industry_risk_qp_matches_independent_slsqp():
    rng=np.random.default_rng(19);n=40
    s=rng.normal(size=n);b=rng.uniform(.2,.8,n);r=rng.uniform(.01,.03,n);p=np.ones(n)/n
    g=np.array(["A"]*20+["B"]*20);ms=.015
    w,info=industry_weights(s,b,r,ms,p,g,{"A":.5,"B":.5},name_cap=.08)
    cov=np.diag(r*r)+ms*ms*np.outer(b,b);alpha=.002*(2*(rankdata(s)-1)/(n-1)-1)
    # Separate formulation with explicit positive and negative changes, same objective.
    def obj(v):
        x=v[:n];return 50*x@cov@x-alpha@x+.0015*sum(v[n:])
    result=minimize(obj,np.r_[w,abs(w-p)],method="SLSQP",bounds=[(0,.08)]*n+[(0,None)]*n,
        constraints=[{"type":"eq","fun":lambda v:v[:n].sum()-1},
            {"type":"ineq","fun":lambda v:.65-b@v[:n]},
            {"type":"ineq","fun":lambda v:.6000001-v[:n][g=="A"].sum()},
            {"type":"ineq","fun":lambda v:.6000001-v[:n][g=="B"].sum()},
            {"type":"ineq","fun":lambda v:v[n:]-(v[:n]-p)},
            {"type":"ineq","fun":lambda v:v[n:]+v[:n]-p}],
        options={"maxiter":1000,"ftol":1e-13})
    assert result.success
    assert abs(obj(result.x)-obj(np.r_[w,abs(w-p)]))<2e-9
    assert info["industry_minimum_common_slack"]<1e-9

def test_sector_constraint_slack_is_disclosed():
    w,info=industry_weights(np.arange(40),np.ones(40)*.5,np.ones(40)*.02,.01,np.zeros(40),
        ["A"]*40,{"A":.1,"B":.9})
    assert info["industry_minimum_common_slack"]>.79999
    np.testing.assert_allclose(w.sum(),1)
