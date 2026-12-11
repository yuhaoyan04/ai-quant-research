import numpy as np
from scipy.optimize import minimize
from calibrate_research_v2 import fit_zero_anchored


def test_known_interior_and_zero_vertex():
    h = np.array([1.,0.,-1.,0.]); r = np.array([0.,1.,0.,-1.])
    fit = fit_zero_anchored(h,r,.2*h+.3*r,np.ones(4))
    np.testing.assert_allclose([fit['hgb_weight'],fit['ridge_weight'],fit['zero_weight']], [.2,.3,.5], atol=1e-12)
    assert fit['mse'] < 1e-20
    negative = fit_zero_anchored(h,r,-h-r,np.ones(4))
    assert negative['zero_weight'] == 1 and negative['hgb_only_weight'] == 0


def test_closed_form_triangle_against_independent_constrained_solver():
    rng = np.random.default_rng(852)
    for _ in range(12):
        h, r = rng.normal(size=(2,80)); y = rng.normal(size=80); w = rng.uniform(.1,2,size=80)
        f = fit_zero_anchored(h,r,y,w)
        obj = lambda b: np.average((b[0]*h+b[1]*r-y)**2, weights=w)
        ref = minimize(obj,[.2,.2],bounds=[(0,1),(0,1)],constraints=[{'type':'ineq','fun':lambda b:1-b.sum()}],
                       method='SLSQP', options={'ftol':1e-12,'maxiter':100})
        assert ref.success
        assert abs(f['mse']-ref.fun) < 1e-9


def test_degenerate_and_nonfinite_samples():
    import pytest
    zero = fit_zero_anchored(np.zeros(8),np.zeros(8),np.ones(8),np.ones(8))
    assert zero['zero_weight'] == 1
    with pytest.raises(ValueError): fit_zero_anchored([np.nan],[0],[0],[1])
