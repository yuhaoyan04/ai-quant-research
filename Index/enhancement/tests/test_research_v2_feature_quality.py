import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_research_v2_feature_quality import analyze,selected,family_correlations,groups,GROUP_ORDER,COLS

def test_zero_constant_have_undefined_corr():
    x=np.array([[0,7,-1],[0,7,0],[0,7,1]],float)
    stats,c,proof,_=analyze(x,['zero','constant','signal'])
    assert stats.all_zero.tolist()==[True,False,False]
    assert stats.constant.tolist()==[True,True,False]
    assert c.loc['zero'].isna().all() and len(proof)==0

def test_positive_negative_affine_full_residual_and_real_values():
    x=np.array([-1.,-.4,0,.2,.7,1.]);a=np.column_stack([x,2*x+3,-4*x+1])
    _,_,pairs,proof=analyze(a,['a','b','c'])
    assert len(pairs)==3 and all(p['numerically_verified'] for p in pairs)
    assert all(p['normalized_max_abs_residual']<1e-12 for p in pairs)
    assert {p['sign'] for p in pairs}=={1,-1} and len(proof)==15
    assert any(p['normalized_a']<0 for p in proof) and any(p['normalized_a']>0 for p in proof)

def test_corr_rounding_to_one_does_not_certify_affine():
    x=np.arange(20,dtype=float);y=x.copy();y[7]+=1e-7
    _,c,pairs,_=analyze(np.column_stack([x,y]),['a','b'])
    assert c.iloc[0,1]>.999999999
    assert not pairs or not pairs[0]['numerically_verified']

def test_nonfinite_eligible_stops_without_deleting_row():
    frame=pd.DataFrame(dict(x_eligible=[True,False],a=[np.nan,3]))
    with pytest.raises(ValueError,match='Eligible'):selected(frame,['a'])
    frame.loc[0,'a']=1;frame.loc[1,'a']=np.inf
    assert selected(frame,['a']).tolist()==[[1.]]

def test_y_perturbation_never_changes_selected_x():
    a=pd.DataFrame(dict(x_eligible=[True,False,True],x=[-1,9,1],target=[0.,np.nan,1.]))
    first=selected(a,['x']);a.target=[1e99,-1e99,np.nan]
    np.testing.assert_array_equal(first,selected(a,['x']))

def test_six_semantic_groups_cover73_and_exclude_self():
    m=groups();assert len(COLS)==73 and set(m.values())==set(GROUP_ORDER)
    assert {g:list(m.values()).count(g) for g in GROUP_ORDER}==dict(zip(GROUP_ORDER,[18,7,15,21,6,6]))
    c=pd.DataFrame([[1,-.2],[-.2,1]],index=['a','b'],columns=['a','b'])
    r=family_correlations(c,{'a':'Legacy18','b':'Legacy18'})
    cell=r.loc[r.family_a.eq('Legacy18')&r.family_b.eq('Legacy18')].iloc[0]
    assert cell.finite_pairs==1 and cell.mean_abs_correlation==.2
