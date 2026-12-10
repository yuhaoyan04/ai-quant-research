"""Funding, exact-impact and frozen outside-position regression checks."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from guarded_impact_optimizer import solve_guarded


def inputs(n=1000):
    b=np.ones(n)/n
    return b,np.eye(21)[np.arange(n)%21],np.ones((1,n))*.01,np.ones(n)*.0004


def test_initial_establishment_has_funded_reserve_and_exact_impact():
    b,h,root,d=inputs();n=len(b);adv=np.full(n,1e8);vol=np.full(n,.03)
    w,status,proof=solve_guarded(b,np.zeros(n),np.linspace(-.001,.001,n),h,np.ones(n),root,d,
        adv,vol,1e9,.0006887,.001)
    assert status in ('Solved','AlmostSolved')
    assert 0 < 1-w.sum() <= .005+2e-6
    exact=.0006887*w.sum()+(.5*vol*np.sqrt(1e9/adv))@(w**1.5)
    np.testing.assert_allclose(proof['expected_cost'],exact,atol=1e-12)
    assert w.sum()+exact<=1+2e-6
    assert (np.abs(w-b).sum()+1-w.sum())/2<=.04+2e-6


def test_locked_outside_weight_stays_in_budget():
    b,h,root,d=inputs();b=np.r_[b,0.];h=np.r_[h,h[:1]];root=np.c_[root,root[:,:1]];d=np.r_[d,.01]
    now=np.r_[np.ones(1000)*.998/1000,.002]
    w,status,proof=solve_guarded(b,now,np.zeros(1001),h,np.ones(1001),root,d,
        np.ones(1001)*1e8,np.ones(1001)*.03,1e9,.0006887,.001,
        locked=np.arange(1001)==1000)
    assert status in ('Solved','AlmostSolved')
    np.testing.assert_allclose(w[-1],.002,atol=2e-6)
    assert proof['predicted_active_share']>=.002-2e-6


def test_locked_name_violation_is_infeasible_not_relaxed():
    b,h,root,d=inputs();b=np.r_[b,0.];h=np.r_[h,h[:1]];root=np.c_[root,root[:,:1]];d=np.r_[d,.01]
    now=np.r_[np.ones(1000)*.99/1000,.01]
    w,status,_=solve_guarded(b,now,np.zeros(1001),h,np.ones(1001),root,d,
        np.ones(1001)*1e8,np.ones(1001)*.03,1e9,.0006887,.001,
        locked=np.arange(1001)==1000)
    assert w is None and status=='locked_name_infeasible'


def test_soc_and_power_have_same_financial_objective():
    b,h,root,d=inputs(300);n=len(b);now=b.copy();alpha=np.linspace(-.003,.003,n)
    adv=np.ones(n)*1e8;vol=np.ones(n)*.03
    results=[]
    for form in ('soc','power'):
        w,status,proof=solve_guarded(b,now,alpha,h,np.ones(n),root,d,adv,vol,1e9,.0006887,.001,cone_form=form)
        assert status in ('Solved','AlmostSolved')
        active=w-b;trade=w-now
        objective=(alpha@active-25*(np.square(root@active).sum()+d@active**2)
            -.0006887*np.abs(trade).sum()-.001*np.maximum(-trade,0).sum()
            -(.5*vol*np.sqrt(1e9/adv))@(np.abs(trade)**1.5))
        results.append(objective)
    np.testing.assert_allclose(results[0],results[1],atol=1e-8,rtol=0)
