import numpy as np
import pytest

from index_build.retrospective import cost_project_target


def problem():
    n=200;b=np.full(n,1/n);aim=np.tile([-.0003,.0003],n//2)
    args=(b,aim,b,np.ones((n,1)),np.ones(n),np.zeros((1,n)),np.full(n,.0004),np.zeros(n))
    return args


def test_power_cone_impact_matches_closed_form_in_symmetric_unconstrained_case():
    args=problem();b,aim=args[:2];k=.04
    weight,_=cost_project_target(*args,impact_cost=np.full(len(b),k))
    curvature=2*3e-4/(np.sum(aim**2/b)*b[0])
    z=(-1.5*k+np.sqrt((1.5*k)**2+4*curvature**2*abs(aim[0])))/(2*curvature)
    np.testing.assert_allclose(weight-b,np.sign(aim)*z**2,rtol=1e-3,atol=2e-8)
    assert weight.min()>=0 and abs(weight.sum()-1)<1e-8


def test_exact_solution_improves_its_convex_objective_and_stronger_impact_reduces_trades():
    args=problem();b,aim=args[:2];k=np.full(len(b),.04)
    exact,_=cost_project_target(*args,impact_cost=k)
    linear_args=(*args[:-1],k*np.sqrt(np.abs(aim)))
    approximate,_=cost_project_target(*linear_args)
    denominator=np.sum(aim**2/b)
    objective=lambda w:3e-4*np.sum((w-b-aim)**2/b)/denominator+np.sum(k*np.abs(w-b)**1.5)
    assert objective(exact)<=objective(approximate)+1e-9
    stronger,_=cost_project_target(*args,impact_cost=k*10)
    assert np.abs(stronger-b).sum()<np.abs(exact-b).sum()
    with pytest.raises(ValueError):cost_project_target(*args,impact_cost=-k)


def test_power_impact_handles_heterogeneous_weights_and_correlated_risk():
    rng=np.random.default_rng(852);n=1000
    b=rng.lognormal(0,.7,n);b/=b.sum()
    h=np.eye(20)[np.arange(n)%20];beta=rng.uniform(.6,1.4,n)
    root=rng.normal(0,.004,(4,n));d=rng.uniform(.0002,.001,n)
    aim=rng.normal(0,1,n)*b;aim-=aim.sum()*b;aim*=.07/np.abs(aim).sum()
    current=b*(1+rng.normal(0,.01,n));current/=current.sum()
    w,_=cost_project_target(b,aim,current,h,beta,root,d,np.full(n,.0007),
                           impact_cost=rng.uniform(.015,.12,n))
    active=w-b
    assert w.min()>=0 and abs(w.sum()-1)<1e-8
    assert np.sqrt(252*(np.square(root@active).sum()+d@active**2))<=.008+1e-7
    assert np.abs(active).sum()<=.1+1e-7


def test_failed_power_iterate_is_never_used_and_retry_preserves_the_problem(monkeypatch):
    from types import SimpleNamespace
    import index_build.retrospective as module
    original=module.clarabel.DefaultSolver;calls=[]
    class Solver:
        def __init__(self,*args):
            calls.append([x.copy() for x in args[:4]])
            self.solver=original(*args);self.failed=len(calls)==1
        def solve(self):
            return SimpleNamespace(status='InsufficientProgress') if self.failed else self.solver.solve()
    monkeypatch.setattr(module.clarabel,'DefaultSolver',Solver)
    w,status=cost_project_target(*problem(),impact_cost=np.full(200,.04))
    assert len(calls)==2 and status.endswith('power_retry_1')
    for before,after in zip(calls[0],calls[1],strict=True):
        np.testing.assert_array_equal(before.toarray() if hasattr(before,'toarray') else before,
                                      after.toarray() if hasattr(after,'toarray') else after)
    assert w.min()>=0 and np.isclose(w.sum(),1)
