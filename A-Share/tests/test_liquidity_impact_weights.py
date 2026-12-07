import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
from quant_research.liquidity_impact_weights import impact_weights,lagged_tail_amount
from quant_research.convex_risk_weights import risk_weights


def test_zero_impact_exactly_reproduces_original_solver():
    n=50;args=(np.arange(n),np.linspace(.2,1,n),np.full(n,.02),.01,np.linspace(-.01,.04,n))
    a,_=risk_weights(*args)
    b,_=impact_weights(*args,np.full(n,.02),np.full(n,1e6),2e7,eta=0)
    np.testing.assert_array_equal(a,b)


def test_convex_impact_matches_independent_slsqp_with_negative_centers():
    rng=np.random.default_rng(42)
    for eta in [.25,.5]:
        n=6;s=rng.normal(size=n);b=np.linspace(.1,1,n);r=rng.uniform(.01,.03,n)
        p=np.array([-.04,.1,.3,.2,.1,.12]);sigma=np.full(n,.02);amount=np.linspace(1e6,5e6,n)
        w,info=impact_weights(s,b,r,.01,p,sigma,amount,2e7,eta=eta,name_cap=.3)
        alpha=.002*(2*(rankdata(s)-1)/(n-1)-1);c=eta*sigma*np.sqrt(2e7/amount)
        def objective(x):
            q,t=x[:n],x[n:]
            return 50*((.01*(b@q))**2+sum((r*q)**2))-alpha@q+.0015*t.sum()+c@(t**1.5)
        constraints=[{'type':'eq','fun':lambda x:x[:n].sum()-1},
            {'type':'ineq','fun':lambda x:.65-b@x[:n]},
            {'type':'ineq','fun':lambda x:x[n:]-(x[:n]-p)},
            {'type':'ineq','fun':lambda x:x[n:]+(x[:n]-p)}]
        oracle=minimize(objective,np.r_[w,abs(w-p)],method='SLSQP',constraints=constraints,
            bounds=[(0,.3)]*n+[(0,None)]*n,options={'ftol':1e-12,'maxiter':2000})
        assert oracle.success,oracle.message
        assert abs(objective(np.r_[w,abs(w-p)])-oracle.fun)<1e-8
        assert info['kkt_free_max_error']<1e-7


def test_more_impact_penalty_reduces_the_weighted_impact_functional():
    n=50;s=np.arange(n);b=np.full(n,.4);r=np.full(n,.02);p=np.ones(n)/n
    sigma=np.full(n,.02);amount=np.linspace(1e6,4e6,n)
    a,_=impact_weights(s,b,r,.01,p,sigma,amount,2e7,eta=.25)
    z,_=impact_weights(s,b,r,.01,p,sigma,amount,2e7,eta=.5)
    coefficient=sigma*np.sqrt(2e7/amount)
    assert coefficient@(abs(z-p)**1.5)<=coefficient@(abs(a-p)**1.5)+1e-10


def test_future_volume_cannot_change_current_liquidity_estimate():
    f=pd.DataFrame({'security_id':['a']*8,'trade_date':pd.date_range('2024-01-01',periods=8),'amount':np.arange(1,9)*100.})
    a=lagged_tail_amount(f)
    f.loc[6:,'amount']=1e20
    b=lagged_tail_amount(f)
    np.testing.assert_allclose(a.estimated_bar_amount.iloc[:7],b.estimated_bar_amount.iloc[:7],equal_nan=True)
    assert a.estimated_bar_amount.iloc[5]==300 and b.estimated_bar_amount.iloc[7]>a.estimated_bar_amount.iloc[7]


def test_full_budget_and_beta_bound_survive_a_costly_risk_reduction():
    n=50;b=np.linspace(.1,1,n)
    w,info=impact_weights(np.arange(n),b,np.full(n,.02),.01,np.ones(n)/n,
        np.full(n,.02),np.full(n,2e6),2e7,eta=.5,beta_cap=.45)
    assert abs(w.sum()-1)<1e-8
    assert w.min()>=0 and w.max()<=.03000001 and b@w<=.4500001
