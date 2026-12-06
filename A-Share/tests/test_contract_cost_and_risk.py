from datetime import date
from decimal import Decimal
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from contract_short_account_v63 import ContractShortAccount
from quant_research.intraday_backtest import load_settings
from quant_research.share_exchanges import ShareExchange
from quant_research.convex_risk_weights import risk_weights


def test_long_qp_cannot_reduce_risk_by_holding_cash():
    n=80;w,info=risk_weights(np.linspace(-3,-1,n),np.linspace(.2,1.2,n),np.full(n,.02),.01,np.ones(n)/n)
    assert w.sum()==pytest.approx(1,abs=1e-9) and w.min()>=0 and w.max()<=.030001
    assert info['portfolio_beta']<=.650001 and not info['beta_cap_relaxed']


def test_infeasible_beta_cap_is_explicitly_relaxed_instead_of_creating_cash():
    n=40;w,info=risk_weights(np.arange(n),np.full(n,1.2),np.full(n,.02),.01,np.ones(n)/n)
    assert w.sum()==pytest.approx(1) and info['beta_cap_relaxed']
    assert info['enforced_beta_cap']==pytest.approx(1.20001)


def test_qp_turnover_penalty_reduces_distance_with_unchanged_risk_constraints():
    n=80;p=np.ones(n)/n;args=(np.arange(n),np.linspace(.1,1.,n),np.linspace(.01,.04,n),.01,p)
    a,_=risk_weights(*args,turnover_cost=0)
    b,_=risk_weights(*args,turnover_cost=.1)
    assert abs(b-p).sum()<=abs(a-p).sum()+1e-5


@pytest.mark.parametrize('day,gap,late,expected',[(date(2024,7,18),False,0,2.22),(date(2024,7,19),False,1,7.22),(date(2024,7,22),True,2,14.44)])
def test_six_calendar_month_loan_cost_includes_late_return_and_weekends(day,gap,late,expected):
    a=ContractShortAccount(load_settings(),distributions=(),borrow_rate=.08)
    a.loan_start['S']=date(2024,1,18);a.charge_loan_dates=dict(a.loan_start)
    cost=a.accrue_borrow(day,{'S':500},{'S':20.},2 if gap else 1,'non_session_gap' if gap else 'session_including_return_day')
    assert cost==pytest.approx(expected)
    row=a.borrow_allocations[-1]
    assert row['overdue_calendar_days']==late and row['contract_due_on']==date(2024,7,18)
    assert row['late_fee']==5*late


def test_owned_successor_stock_retires_borrowed_merger_debt_and_releases_own_proceeds_fraction():
    e=ShareExchange('m','sh.600723','sh.600859',date(2021,10,21),date(2021,10,22),Decimal('.3058'),
        date(2021,10,28),date(2021,11,2),date(2021,10,15),date(2021,10,29),'primary-test')
    a=ContractShortAccount(load_settings(),distributions=(),exchanges=(e,),capital=100000,borrow_rate=0,
        exchange_references={(e.ex_date,e.target_id):31.})
    a.positions={e.source_id:-1000,e.target_id:7};a.prices={e.source_id:10.,e.target_id:31.}
    a.cash=109783.;a.restricted={e.source_id:10000.};a.loan_start={e.source_id:e.record_date}
    a.begin(e.record_date);a.close(a.prices)
    a.begin(e.ex_date);a.close({e.target_id:31.})
    a.begin(e.listing_date)
    assert a.positions[e.target_id]==-299 and e.source_id not in a.restricted
    assert a.daily_loan_quantities[e.target_id]==306 # The seven repaid shares incur today's fee too.
    assert a.restricted[e.target_id]==pytest.approx(10000*(299/306))
    assert e.source_id not in a.loan_start and a.loan_start[e.target_id]==e.record_date


def test_convex_portfolio_matches_an_independent_smooth_quadratic_solver():
    from scipy.optimize import minimize
    n=30;score=np.arange(n);beta=np.linspace(.1,1.5,n);residual=np.linspace(.01,.04,n)
    w,_=risk_weights(score,beta,residual,.01,np.ones(n)/n,turnover_cost=0,name_cap=.06)
    alpha=.002*(2*np.arange(n)/(n-1)-1)
    def objective(x):return 1000*(50*((residual*x)@(residual*x)+.0001*(beta@x)**2)-alpha@x)
    def gradient(x):return 1000*(100*(residual**2*x+.0001*beta*(beta@x))-alpha)
    r=minimize(objective,np.ones(n)/n,jac=gradient,bounds=[(0,.06)]*n,
        constraints=[{'type':'eq','fun':lambda x:x.sum()-1,'jac':lambda x:np.ones(n)},
                     {'type':'ineq','fun':lambda x:.65-beta@x,'jac':lambda x:-beta}],
        method='SLSQP',options={'maxiter':1000,'ftol':1e-12})
    assert r.success and objective(w)==pytest.approx(objective(r.x),abs=1e-8)
    np.testing.assert_allclose(w,r.x,atol=2e-5,rtol=0)


def test_monotone_risk_solver_handles_sparse_old_positions_and_wide_risk_scales():
    rng=np.random.default_rng(723)
    for k in range(20):
        n=80;s=rng.normal(size=n);b=rng.uniform(-.2,2,n);residual=rng.uniform(.005,.15,n)
        p=rng.dirichlet(np.ones(n)*.2)*rng.uniform(.7,1.3) if k else np.zeros(n)
        w,info=risk_weights(s,b,residual,rng.uniform(.003,.04),p)
        assert abs(w.sum()-1)<1e-8 and info['kkt_free_max_error']<1e-7
        assert info['portfolio_beta']<=info['enforced_beta_cap']+1e-7
