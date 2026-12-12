"""Independent audit accepts small complementarity residuals, not false interiors."""
import numpy as np
from audit_dated_objectives_v103 import _lp_stationarity, AUDIT_TOL


def test_near_cap_retains_a_legitimate_bound_multiplier():
    w=np.full(200,(1-(.03-2e-8))/199);w[0]=.03-2e-8
    gradient=np.zeros(200);gradient[0]=-1
    r=_lp_stationarity(gradient,gradient,np.zeros(200),w,.03,.65)
    assert r['epsilon_recomputed'] < 3e-8 < AUDIT_TOL
    assert r['max_upper_bound_dual'] > .99


def test_positive_beta_multiplier_is_reconstructed():
    beta=np.linspace(.1,1.,200);w=np.full(200,.005);g=-.5*beta
    r=_lp_stationarity(g,g,beta,w,.03,0.)
    assert r['epsilon_recomputed'] < 1e-8
    assert abs(r['beta_multiplier']-.5)<1e-6


def test_cost_kink_allows_a_subgradient_interval():
    w=np.full(200,.005)
    g=np.linspace(-.001,.001,200)
    r=_lp_stationarity(g,g,np.zeros(200),w,.03,.65,delta=np.zeros(200),halfwidth=np.full(200,.002))
    assert r['epsilon_recomputed'] < 1e-9


def test_near_kink_uses_fenchel_gap_instead_of_a_hard_sign_test():
    w=np.full(200,.005);g=np.zeros(200);g[0]=-.0005
    delta=np.zeros(200);delta[0]=1e-7
    r=_lp_stationarity(g,g,np.zeros(200),w,.03,.65,delta=delta,halfwidth=np.full(200,.001))
    assert r['epsilon_recomputed'] < 1e-9 < AUDIT_TOL
    assert r['worst_abs_cost_complementarity'] < 1e-9


def test_nonoptimal_interior_is_rejected_by_the_same_tolerance():
    w=np.full(200,.005);g=np.r_[np.ones(100),-np.ones(100)]
    r=_lp_stationarity(g,g,np.zeros(200),w,.03,.65)
    assert r['epsilon_recomputed'] > 100*AUDIT_TOL
