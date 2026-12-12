import numpy as np
import pytest
from scipy.optimize import minimize
from quant_research.portfolio_preferences_v82 import project_preferences
from quant_research.convex_risk_weights import minimum_beta

@pytest.mark.parametrize("seed",range(6))
def test_matches_independent_quadratic_program(seed):
    rng=np.random.default_rng(seed);u=rng.exponential(size=40);u/=u.sum()
    b=rng.uniform(.1,1.4,40);cap=.08;limit=max(.65,minimum_beta(b,cap)+1e-5)
    w,info=project_preferences(u,b,name_cap=cap)
    result=minimize(lambda x:.5*np.sum((x-u)**2),np.ones(40)/40,
        jac=lambda x:x-u,bounds=[(0,cap)]*40,
        constraints=[{"type":"eq","fun":lambda x:x.sum()-1,"jac":lambda x:np.ones(40)},
                     {"type":"ineq","fun":lambda x:limit-b@x,"jac":lambda x:-b}],
        method="SLSQP",options={"ftol":1e-13,"maxiter":1000})
    assert result.success
    np.testing.assert_allclose(w,result.x,atol=2e-7)

def test_full_investment_minimum_feasible_beta_relaxation():
    w,info=project_preferences(np.ones(5),np.arange(1,6),name_cap=.03,beta_cap=.65)
    np.testing.assert_allclose(w,np.ones(5)/5,atol=1e-10)
    assert info["beta_cap_relaxed"]
