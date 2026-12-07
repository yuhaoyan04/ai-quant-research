import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata
from quant_research.account_risk_weights import account_risk_weights
from quant_research.convex_risk_weights import risk_weights


def test_fraction_one_zero_background_matches_original():
    rng = np.random.default_rng(7); n = 50
    args = (rng.normal(size=n), np.linspace(.1, 1.3, n), rng.uniform(.01, .04, n),
            .02, rng.uniform(-.01, .04, n))
    old, _ = risk_weights(*args)
    new, d = account_risk_weights(*args, np.zeros(n), 0, sleeve_fraction=1)
    np.testing.assert_allclose(old, new, atol=1e-10, rtol=0)
    assert d['kkt_all_max_error'] < 1e-7


def test_account_risk_objective_matches_independent_epigraph_slsqp():
    rng = np.random.default_rng(42); n = 8
    for aggregate in (False, True):
        s = rng.normal(size=n); b = np.linspace(.1, 1.1, n)
        r = rng.uniform(.01, .03, n); p = rng.uniform(-.05, .25, n)
        h = rng.uniform(0, .15, n); bh = .42; f = .2
        w, info = account_risk_weights(s,b,r,.018,p,h,bh,sleeve_fraction=f,
                                      account_beta_cap=aggregate,name_cap=.3,beta_cap=.55)
        alpha = .002*(2*(rankdata(s)-1)/(n-1)-1)
        def fun(x):
            z, t = x[:n], x[n:]
            return 50/f*(np.sum((r*(h+f*z))**2)+.018**2*(bh+f*(b@z))**2)-alpha@z+.0015*t.sum()
        lim = (.55-bh)/f if aggregate else .55
        constraints=[{'type':'eq','fun':lambda x: x[:n].sum()-1},
            {'type':'ineq','fun':lambda x: lim-b@x[:n]},
            {'type':'ineq','fun':lambda x: x[n:]-(x[:n]-p)},
            {'type':'ineq','fun':lambda x: x[n:]+(x[:n]-p)}]
        oracle=minimize(fun,np.r_[w,abs(w-p)],method='SLSQP',constraints=constraints,
            bounds=[(0,.3)]*n+[(0,None)]*n,options={'ftol':1e-12,'maxiter':2000})
        assert oracle.success, oracle.message
        assert abs(fun(np.r_[w,abs(w-p)])-oracle.fun)<1e-8
        assert info['kkt_all_max_error'] < 1e-7


def test_existing_concentration_reduces_incremental_weight():
    n=50; s=np.zeros(n); b=np.full(n,.4); r=np.full(n,.02); p=np.zeros(n)
    h=np.zeros(n); h[0]=.2
    w,d=account_risk_weights(s,b,r,.01,p,h,.32,name_cap=.05)
    assert w[0] < w[1] and abs(w.sum()-1)<1e-8
    assert d['projected_account_beta'] <= .65


def test_identical_background_preserves_original_optimum_and_risk_scale():
    rng=np.random.default_rng(16); n=50
    s=rng.normal(size=n); b=np.linspace(.1,1.1,n); r=rng.uniform(.01,.03,n)
    p=np.zeros(n); old,_=risk_weights(s,b,r,.018,p)
    new,_=account_risk_weights(s,b,r,.018,p,.8*old,.8*(b@old))
    np.testing.assert_allclose(old,new,atol=1e-9,rtol=0)


def test_aggregate_beta_cap_and_infeasible_background_are_explicit():
    n=50; b=np.linspace(.1,1.2,n)
    args=(np.arange(n),b,np.full(n,.02),.01,np.zeros(n),np.zeros(n))
    w,d=account_risk_weights(*args,.58,account_beta_cap=True,name_cap=.1)
    assert .58+.2*(b@w)<=.6500001 and not d['beta_cap_relaxed']
    _,d=account_risk_weights(*args,.9,account_beta_cap=True,name_cap=.1)
    assert d['beta_cap_relaxed'] and d['projected_account_beta']>.65
