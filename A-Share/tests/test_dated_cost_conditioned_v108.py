import numpy as np
from quant_research.dated_cost_conditioned_v108 import solve
from quant_research.dated_cost_solver_v102 import solve as previous_solve
from quant_research.convex_risk_weights import minimum_beta
from audit_dated_objectives_v103 import _lp_stationarity


def inputs(beta):
    n=len(beta);rng=np.random.default_rng(108)
    return dict(alpha=np.linspace(-.002,.002,n),beta=beta,cov=np.diag(rng.uniform(.01,.03,n)**2)+.0001*np.outer(beta,beta),
        previous=np.full(n,1/n),buy_cost=np.full(n,.0007),sell_cost=np.full(n,.0012),power=np.full(n,.002),extra_smoothing=.0005)


def objective(w,p):
    d=w-p['previous']
    return 50*w@p['cov']@w-p['alpha']@w+p['buy_cost']@np.maximum(d,0)+p['sell_cost']@np.maximum(-d,0)+.0005*abs(d).sum()+p['power']@(abs(d)**1.5)


def test_equivalent_scaling_preserves_the_economic_optimum():
    p=inputs(np.linspace(.1,.6,60));w,_=solve(**p,certificate=_lp_stationarity)
    old,_=previous_solve(**p)
    assert abs(objective(w,p)-objective(old,p))<1e-8
    assert np.max(abs(w-old))<2e-4


def test_near_minimum_beta_boundary_keeps_original_constraints_and_certificate():
    p=inputs(np.linspace(.9,2.,200));w,info=solve(**p,certificate=_lp_stationarity)
    limit=minimum_beta(p['beta'],.03)+1e-5
    assert abs(w.sum()-1)<1e-10 and w.min()>=0 and w.max()<=.03+2e-7
    assert p['beta']@w<=limit+2e-7
    assert info['independent_kkt_epsilon']<=2e-7
