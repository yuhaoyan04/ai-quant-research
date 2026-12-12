"""Solver robustness at feasible beta corners and unit-consistent alpha."""
import numpy as np
from quant_research.portfolio_development_v90 import solve
from quant_research.convex_risk_weights import risk_weights
from quant_research.strategy_iteration_v83 import symmetric


def test_interior_point_matches_monotone_oracle():
    rng=np.random.default_rng(90);n=70;s=rng.normal(size=n);b=rng.uniform(-.2,1.3,n);r=rng.uniform(.008,.04,n);p=rng.uniform(0,.02,n)
    cov=np.diag(r*r)+.01**2*np.outer(b,b)
    old,_=risk_weights(s,b,r,.01,p);w,c=solve(.002*symmetric(s),b,cov,p)
    np.testing.assert_allclose(w,old,atol=2e-6,rtol=0)
    assert c['kkt_stationarity']<2e-7 and c['kkt_complementarity']<2e-7


def test_nearly_minimum_feasible_beta_remains_fully_invested():
    rng=np.random.default_rng(9);n=200;b=rng.uniform(.8,1.5,n);r=rng.uniform(.01,.04,n)
    cov=np.diag(r*r)+.01**2*np.outer(b,b)
    w,c=solve(rng.normal(0,.02,n),b,cov,np.zeros(n))
    assert abs(w.sum()-1)<1e-10 and w.min()>=0 and w.max()<.0300002
    assert c['beta_cap_relaxed'] and b@w<=c['enforced_beta_cap']+2e-7


def test_alpha_constant_shift_does_not_change_fully_invested_weights():
    rng=np.random.default_rng(13);n=40;b=rng.uniform(-.1,1,n);c=np.eye(n)*.0004;p=np.ones(n)/n;a=rng.normal(0,.01,n)
    w,_=solve(a,b,c,p);other,_=solve(a+10,b,c,p)
    np.testing.assert_allclose(w,other,atol=1e-10,rtol=0)
