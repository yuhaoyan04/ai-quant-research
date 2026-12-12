import numpy as np
from scipy.optimize import brentq
from quant_research.dated_cost_weights_v100 import solve,impact_coefficient,cost_rates
from quant_research.convex_risk_weights import risk_weights
from quant_research.strategy_iteration_v83 import symmetric


def test_symmetric_linear_costs_match_original_portfolio_oracle():
    rng=np.random.default_rng(100);n=60;s=rng.normal(size=n);b=rng.uniform(-.2,1.2,n);r=rng.uniform(.01,.04,n);p=rng.uniform(0,.02,n)
    cov=np.diag(r*r)+.01**2*np.outer(b,b);old,_=risk_weights(s,b,r,.01,p)
    w,cert=solve(.002*symmetric(s),b,cov,p,np.full(n,.0015),np.full(n,.0015))
    np.testing.assert_allclose(w,old,atol=2e-6,rtol=0);assert cert['cost_epigraph_error']<2e-7


def test_asymmetric_fees_and_power_match_independent_scalar_solution():
    a=np.array([0.,.01]);b=np.zeros(2);c=np.eye(2)*.0004;p=np.array([1.,0.]);cb=np.full(2,.0005);cs=np.full(2,.0015)
    for k in [None,np.full(2,.0015)]:
        w,cert=solve(a,b,c,p,cb,cs,power=k,name_cap=1.)
        extra=0 if k is None else 3*.0015
        root=brentq(lambda x:.04*(2*x-1)+.01-.002-extra*np.sqrt(1-x),0,1)
        np.testing.assert_allclose(w,[root,1-root],atol=2e-6,rtol=0)
        assert cert['kkt_cone']<2e-7


def test_impact_cost_has_correct_notional_units_and_split_invariance():
    coefficient=impact_coefficient([.02],[100000000.],20000000.)[0];a,b=.01,.02
    whole=coefficient*(a+b)**1.5;split=coefficient*a**1.5+coefficient*((a+b)**1.5-a**1.5)
    assert abs(whole-split)<1e-18
    expected=(2/3)*.5*.02*np.sqrt(600000/100000000)*600000
    assert abs(whole*20000000-expected)<1e-10


def test_dated_stamp_asymmetry_matches_frozen_transaction_schedule():
    from quant_research.ingest import ROOT
    from quant_research.intraday_backtest import load_settings
    from datetime import date
    fees=load_settings(ROOT/'config/final_evaluation_fees_v88.yaml',slippage='vwap_with_impact').fees
    old=cost_rates(fees,date(2023,8,25),'sh.600519',10.);new=cost_rates(fees,date(2023,8,28),'sh.600519',10.)
    assert abs((old[1]-old[0])-.001)<1e-12 and abs((new[1]-new[0])-.0005)<1e-12
