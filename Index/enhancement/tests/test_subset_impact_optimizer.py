import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from guarded_impact_optimizer import solve_guarded
from subset_impact_optimizer import solve_subset


def case():
    n=300;b=np.ones(n)/n
    return dict(b=b,current=b.copy(),alpha=np.linspace(-.003,.003,n),h=np.eye(21)[np.arange(n)%21],
        beta=np.ones(n),root=np.ones((1,n))*.01,d=np.ones(n)*.0004,adv=np.ones(n)*1e8,
        vol=np.ones(n)*.03,nav=1e9,base_fee=.0006887,stamp_fee=.001,locked=np.zeros(n,bool))


def test_no_mask_matches_frozen_optimizer_exactly():
    a=case();old,status,_=solve_guarded(**a);new,other,_=solve_subset(**a,selection_mask=np.ones(300,bool))
    assert status==other and np.array_equal(old,new)


def test_nonselected_cannot_get_new_active_overweight():
    a=case();selected=np.arange(300)%5==0
    w,status,_=solve_subset(**a,selection_mask=selected)
    assert w is not None and status in ('Solved','AlmostSolved')
    assert (w-a['b'])[~selected].max()<=1e-7


def test_low_adv_inherited_overweight_strict_fails_carry_cannot_buy():
    a=case();a['current'][0]+=.002;a['current'][1]-=.002;a['adv'][0]=1000.
    selected=np.arange(300)%5==1
    w,status,_=solve_subset(**a,selection_mask=selected,mask_policy='strict')
    assert w is None and status=='prior_capacity_bound_conflict'
    w,status,_=solve_subset(**a,selection_mask=selected,mask_policy='carry')
    assert w is not None and w[0]<=a['current'][0]+1e-7


def test_outside_holdings_are_not_subject_to_current_basket_mask():
    a=case();a['b']=np.r_[a['b'],0.];a['current']=np.r_[a['current']*.998,.002]
    for name,value in [('alpha',0.),('beta',1.),('d',.0004),('adv',0.),('vol',.03)]:a[name]=np.r_[a[name],value]
    a['h']=np.r_[a['h'],a['h'][:1]];a['root']=np.c_[a['root'],a['root'][:,:1]];a['locked']=np.r_[a['locked'],True]
    w,status,_=solve_subset(**a,selection_mask=np.zeros(301,bool))
    assert w is not None and abs(w[-1]-.002)<1e-7
