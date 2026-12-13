import numpy as np
from quant_research.dated_cost_presolve_v110 import solve,coordinates
from quant_research.convex_risk_weights import minimum_beta
from quant_research.dated_cost_solver_v102 import solve as previous_solve
from audit_dated_objectives_v103 import _lp_stationarity


def inputs(beta):
    n=len(beta);rng=np.random.default_rng(110)
    return dict(alpha=np.linspace(-.002,.002,n),beta=beta,cov=np.diag(rng.uniform(.01,.03,n)**2)+.0001*np.outer(beta,beta),
        previous=rng.uniform(-.1,.05,n),buy_cost=np.full(n,.0007),sell_cost=np.full(n,.0012),power=np.full(n,.002),extra_smoothing=.0005)


def objective(w,p):
    d=w-p['previous']
    return 50*w@p['cov']@w-p['alpha']@w+p['buy_cost']@np.maximum(d,0)+p['sell_cost']@np.maximum(-d,0)+.0005*abs(d).sum()+p['power']@(abs(d)**1.5)


def test_beta_budget_identity_and_tighter_bounds_are_exact():
    b=np.linspace(.3,2.2,200);cap=.03;floor=minimum_beta(b,cap);limit=floor+1e-5
    base,signed,row,_,budget=coordinates(b,cap,limit)
    w=np.zeros(len(b));w[:33]=cap;w[33]=.01
    equal=np.ones(len(b))/len(b);fraction=.8*budget/(b@equal-floor)
    w=(1-fraction)*w+fraction*equal;z=(w-base)/signed
    assert z.min()>=-1e-10 and z.max()<=1+1e-10
    assert abs((b@w-floor)-budget*(row@z))<1e-12


def test_presolve_matches_existing_objective_when_original_solver_succeeds():
    p=inputs(np.linspace(.1,.6,60));p['previous']=np.ones(60)/60
    w,_=solve(**p,certificate=_lp_stationarity);old,_=previous_solve(**p)
    assert abs(objective(w,p)-objective(old,p))<1e-8


def test_near_minimum_beta_with_negative_net_inventory_reference_is_certified():
    p=inputs(np.linspace(.3,2.2,200));w,info=solve(**p,certificate=_lp_stationarity)
    assert abs(w.sum()-1)<1e-10 and w.min()>=0 and w.max()<=.03+2e-7
    assert p['beta']@w<=max(.65,minimum_beta(p['beta'],.03)+1e-5)+2e-7
    assert info['independent_kkt_epsilon']<=2e-7
