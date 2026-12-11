"""Two shared alpha endpoints, residual costs, financial feasibility, and exact control reduction."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from coherent_impact_optimizer import solve_coherent
from guarded_impact_optimizer import solve_guarded
from test_consensus_impact_optimizer import setup_account


def test_zero_difference_calls_original_with_identical_solution_and_proof():
    case=setup_account()
    w,status,proof=solve_coherent(**case,alpha_difference=np.zeros_like(case['b']))
    old,old_status,old_proof=solve_guarded(**case)
    np.testing.assert_array_equal(w,old)
    assert status==old_status and proof.pop('alpha_coherent_penalty')==0 and proof==old_proof


def test_shared_endpoint_cancellation_distinguishes_coordinate_box():
    case=setup_account()
    diff=np.zeros_like(case['b'])
    diff[:4]=[.002,.002,-.001,-.001]
    w,status,proof=solve_coherent(**case,alpha_difference=diff)
    assert status in {'Solved','AlmostSolved'}
    a=w-case['b']
    assert a[0]>.001 and a[1]<-.001
    ends=[(case['alpha']+sign*diff)@a for sign in [-1,1]]
    p=proof['alpha_coherent_penalty']
    np.testing.assert_allclose(min(ends),case['alpha']@a-p,rtol=0,atol=1e-14)
    assert np.abs(diff)@np.abs(a)>p+1e-5


def test_soc_and_power_have_same_funded_two_endpoint_objective():
    case=setup_account()
    diff=.25*case['alpha']
    goals=[]
    for form in ['soc','power']:
        w,status,proof=solve_coherent(**case,alpha_difference=diff,cone_form=form)
        assert status in {'Solved','AlmostSolved'}
        a=w-case['b'];q=w-case['current']
        var=np.square(case['root']@a).sum()+case['d']@np.square(a)
        fee=(case['base_fee']*np.abs(q).sum()+case['stamp_fee']*np.maximum(-q,0).sum()
             +(.5*case['vol']*np.sqrt(case['nav']/case['adv'])) @ np.abs(q)**1.5)
        worst=min((case['alpha']+diff)@a,(case['alpha']-diff)@a)
        goal=25*var+fee-worst
        assert abs(diff@a)>1e-6 and abs(proof['alpha_coherent_penalty']-abs(diff@a))<1e-12
        assert w.sum()+fee<=1+2e-6 and np.sqrt(252*var)<=.0064+2e-6
        assert proof['economic_objective_gap']<=1e-8
        np.testing.assert_allclose(goal,proof['objective_value']/1e4,atol=1e-8,rtol=0)
        goals.append(goal)
    np.testing.assert_allclose(*goals,atol=1e-8,rtol=0)


@pytest.mark.parametrize('difference',[np.zeros(199),np.zeros((200,1)),np.full(200,np.nan),np.full(200,np.inf),0.])
def test_invalid_differences_rejected(difference):
    with pytest.raises(ValueError,match='alpha_difference'):
        solve_coherent(**setup_account(),alpha_difference=difference)


def test_locked_outside_preserves_genuine_infeasibility():
    case=setup_account()
    case['b'][1]+=case['b'][0];case['b'][0]=0.
    w,status,_=solve_coherent(**case,alpha_difference=case['alpha'],locked=np.arange(len(case['b']))==0)
    assert w is None and status=='locked_name_infeasible'
