"""Independent economic meaning and subset inheritance tests on synthetic accounts."""
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_weekly_subsets_independent import portfolio_risk,selection_check


def test_factor_exposure_is_not_correlation_and_specific_is_not_total_variance():
    b=np.array([[1,-2],[1,0],[1,2]],float)
    f=np.diag([.0001,.000025]);d=np.full(3,.0001)
    eigen,vec=np.linalg.eigh(f);root=(np.sqrt(eigen)[:,None]*vec.T)@b.T
    sigma=b@f@b.T+np.diag(d)
    corr=sigma/np.sqrt(np.outer(np.diag(sigma),np.diag(sigma)))
    assert np.abs(b).max()>1 and np.abs(corr).max()<=1+1e-12
    np.testing.assert_allclose(np.sum(root**2,axis=0)+d,np.diag(sigma))
    assert (np.diag(sigma)>d).all()
    a=np.array([.01,-.02,.01]);risk=portfolio_risk(root,d,a)
    assert abs(risk['common_daily_variance'])<1e-30
    np.testing.assert_allclose(risk['annual_tracking_error']**2,252*(a@sigma@a),atol=1e-15)


def test_annualization_applies_252_to_variance_and_sqrt252_to_root():
    root=np.array([[.02,.01],[-.005,.015]]);d=np.array([.0002,.0003]);a=np.array([.02,-.02])
    daily=portfolio_risk(root,d,a)
    annual_cov=(np.sqrt(252)*root).T@(np.sqrt(252)*root)+np.diag(252*d)
    np.testing.assert_allclose(daily['annual_tracking_error']**2,a@annual_cov@a,atol=1e-15)


def test_carry_keeps_or_reduces_inherited_nonselected_overweight_without_buying():
    b=np.array([.25,.25,.25,.25,0]);current=np.array([.251,.247,.249,.249,.001])
    chosen=np.array([False,True,True,True,False]);locked=np.array([False,False,False,False,True]);outside=b==0
    selection_check(b,current,current,chosen,locked,outside,True,'carry')
    reducing=current.copy();reducing[0]-=.0002
    selection_check(b,current,reducing,chosen,locked,outside,True,'carry')
    adding=current.copy();adding[0]+=.0001
    with pytest.raises(AssertionError,match='overweight increased'):selection_check(b,current,adding,chosen,locked,outside,True,'carry')


def test_outside_and_locked_positions_cannot_be_silently_added_or_reallocated():
    b=np.array([.5,.5,0]);current=np.array([.498,.499,.001]);chosen=np.array([True,True,False]);locked=np.array([False,False,True])
    changed=current.copy();changed[2]+=.0001
    with pytest.raises(AssertionError,match='external purchase'):selection_check(b,current,changed,chosen,locked,b==0,True,'carry')
    changed=current.copy();changed[2]-=.0001
    with pytest.raises(AssertionError,match='Locked positions changed'):selection_check(b,current,changed,chosen,locked,b==0,True,'carry')


def test_warmup_mask_is_not_enforced_but_locked_and_outside_rules_remain():
    b=np.array([.5,.5]);current=np.array([.499,.499]);target=np.array([.501,.497])
    selection_check(b,current,target,np.array([False,True]),np.zeros(2,bool),b==0,False,'none')
    with pytest.raises(AssertionError,match='Strict subset'):selection_check(b,current,target,np.array([False,True]),np.zeros(2,bool),b==0,True,'strict')


def test_strict_failure_then_carry_can_retain_low_adv_inherited_overweight():
    from subset_impact_optimizer import solve_subset
    n=200;b=np.ones(n)/n;current=b*.997
    delta=(b[0]+.001)-current[0];current[0]+=delta;current[1:]-=delta/(n-1)
    selected=np.ones(n,bool);selected[0]=False
    h=np.eye(21)[np.arange(n)%21];root=np.ones((1,n))*.01;d=np.full(n,.0002)
    adv=np.full(n,1e8);adv[0]=2e5
    inputs=dict(b=b,current=current,alpha=np.zeros(n),h=h,beta=np.ones(n),root=root,d=d,adv=adv,vol=np.full(n,.03),nav=1e9,base_fee=.0006887,stamp_fee=.001,selection_mask=selected)
    strict,status,_=solve_subset(**inputs,mask_policy='strict')
    assert strict is None  # This test does not turn that numerical status into a general infeasibility claim.
    carry,status,proof=solve_subset(**inputs,mask_policy='carry')
    assert carry is not None and status in ['Solved','AlmostSolved']
    selection_check(b,current,carry,selected,np.zeros(n,bool),b==0,True,'carry')
    assert carry[0]>=current[0]-.05*adv[0]/1e9-2e-6


def test_subset_mask_does_not_require_clearing_locked_basket_external_position():
    from subset_impact_optimizer import solve_subset
    n=200;b=np.r_[np.ones(n)/n,0.];current=b*.997
    current[:n]-=.001/n;current[-1]=.001
    selected=np.r_[np.ones(n,bool),False];locked=np.zeros(n+1,bool);locked[-1]=True
    h=np.eye(21)[np.arange(n+1)%21];root=np.ones((1,n+1))*.01;d=np.full(n+1,.0002)
    target,status,_=solve_subset(b,current,np.zeros(n+1),h,np.ones(n+1),root,d,np.full(n+1,1e8),np.full(n+1,.03),1e9,.0006887,.001,selection_mask=selected,locked=locked,outside=b==0,mask_policy='strict')
    assert target is not None and status in ['Solved','AlmostSolved']
    selection_check(b,current,target,selected,locked,b==0,True,'strict')


def test_private_audit_rebuilds_all_account_risk_and_detects_wrong_specific_variance(tmp_path):
    import pickle
    import pandas as pd
    from audit_weekly_subsets_independent import ARMS,private_state_check
    day='2020-01-03';ids=pd.Index(['stock_a','stock_b']);b=np.array([.5,.5]);current=np.array([.498,.498])
    root=np.zeros((24,2));root[0]=.01;d=np.full(2,.0004)
    a=current-b;r=portfolio_risk(root,d,a);share=(np.abs(a).sum()+.004)/2
    names=['market',*[f'industry_{i}' for i in range(21)],'size','momentum']
    context=dict(ids=ids,root=root,d=d,beta_style=np.ones(2),h=np.eye(21)[[0,0]],stale=np.zeros(2,bool),beta_style_stale=np.zeros(2,bool),signal_date='2019-12-31',risk_date='2020-01-02',factor_names=names)
    signal=pd.DataFrame(dict(trade_date=[day]*2,security_id=ids,signal_date=['2020-01-02']*2,warmup=[True]*2,
        selected_momentum=[True,False],selected_trend=[True,False],selected_causal=[True,False],score_momentum=[0.,0.],score_trend=[0.,0.],score_causal=[.2,-.2]))
    plans=[];decisions=[];daily=[]
    for arm in ARMS:
        plans.append(pd.DataFrame(dict(trade_date=day,strategy=arm,security_id=ids,benchmark_weight=b,current_weight=current,target_weight=current,
            selected=[True,False],locked=False,optimizer_lock_applies=arm!='passive_weekly',outside=False,mask_applied=False,mask_policy='disabled',
            expected_alpha=0.,postfill_weight=current,benchmark_open_weight=b,buy_cny=0.,sell_cny=0.)))
        decisions.append(dict(trade_date=day,strategy=arm,planned_fresh_te=r['annual_tracking_error'],planned_whole_share=share,planned_whole_name=.002,
            planned_whole_beta_style=-.004,planned_whole_industry=.004,whole_te=r['annual_tracking_error'],whole_share=share,whole_beta_style=-.004,whole_industry=.004,whole_name=.002))
        daily.append(dict(trade_date=day,strategy=arm,prior_stock_cny=996e6,prior_cash_cny=4e6,post_trade_stock_cny=996e6,post_trade_cash_cny=4e6))
    state_path=tmp_path/'plans.parquet';signal_path=tmp_path/'signals.parquet';risk_path=tmp_path/'risk.pkl'
    pd.concat(plans).to_parquet(state_path,index=False);signal.to_parquet(signal_path,index=False)
    with risk_path.open('wb') as f:pickle.dump({day:context},f)
    result=private_state_check(state_path,signal_path,risk_path,pd.DataFrame(decisions),pd.DataFrame(daily))
    assert len(result)==7 and result.postfill_risk_independently_verified.all()
    context['d']=d+np.sum(root**2,axis=0) # Substituting stock total variance would double-count common risk.
    with risk_path.open('wb') as f:pickle.dump({day:context},f)
    with pytest.raises(AssertionError,match='Private planned F/D TE'):
        private_state_check(state_path,signal_path,risk_path,pd.DataFrame(decisions),pd.DataFrame(daily))


def test_public_pin_resolution_never_falls_back_to_existing_original_tree(tmp_path):
    from audit_weekly_subsets_independent import digest,verify_source_pins
    original=tmp_path/'original/Index/enhancement/scripts/dep.py'
    original.parent.mkdir(parents=True);original.write_text('public source\n')
    study=tmp_path/'checkout/Index/enhancement/analysis/study';study.mkdir(parents=True)
    pins={str(original):digest(original)}
    with pytest.raises(FileNotFoundError,match='Checkout source/receipt missing'):
        verify_source_pins(pins,study)
    copied=study.parents[1]/'scripts/dep.py';copied.parent.mkdir();copied.write_bytes(original.read_bytes())
    pins[str(tmp_path/'original/Index/enhancement/data/private/risk_contexts.pkl')]='hash-only-private'
    result=verify_source_pins(pins,study)
    assert result==dict(public_checkout_files_checked=1,private_hash_only_references=1,original_absolute_path_fallback=False)
