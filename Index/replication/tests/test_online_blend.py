import numpy as np
import pandas as pd
import pytest

from index_build.online_blend import open_horizon_return, matured_stack_weights
from index_build.retrospective import cost_project_target


def test_open_labels_include_endpoint_overnight_and_ignore_last_close():
    gross=np.array([[1.1,1.1],[1.2,1.2],[9.,9.]])
    overnight=np.array([[1.02,1.02],[1.,1.],[1.03,1.03]])
    valid=np.ones((3,2),dtype=bool);observed=valid.copy()
    label=open_horizon_return(gross,overnight,valid,observed)
    np.testing.assert_allclose(label,1.1*1.2*1.03/1.02-1)
    gross[-1]=.01
    np.testing.assert_allclose(open_horizon_return(gross,overnight,valid,observed),label)
    valid[1,0]=False;observed[-1,1]=False
    assert np.isnan(open_horizon_return(gross,overnight,valid,observed)).all()


def test_online_weights_cannot_use_equal_day_or_unmatured_labels():
    observations=[dict(available_date='2020-01-10',gram=np.eye(2),cross=np.array([.2,.8])),
                  dict(available_date='2020-02-10',gram=np.eye(2),cross=np.array([.9,.1]))]
    requests=pd.DataFrame(dict(trade_date=['2020-01-13','2020-01-14','2020-02-12'],
                               label_cutoff=['2020-01-10','2020-01-13','2020-02-11']))
    result=matured_stack_weights(observations,requests,['a','b'])
    np.testing.assert_allclose(result[['a','b']],[[.5,.5],[.2,.8],[.55,.45]])
    observations[-1]['cross']=np.array([100.,0.])
    changed=matured_stack_weights(observations,requests,['a','b'])
    pd.testing.assert_frame_equal(result.iloc[:2],changed.iloc[:2])
    assert result.matured_cross_sections.tolist()==[0,1,2]
    requests.loc[0,'label_cutoff']='2020-01-13'
    with pytest.raises(ValueError,match='precede'):matured_stack_weights(observations,requests,['a','b'])


def test_soft_variance_penalty_reduces_risk_and_keeps_the_factor_model_sparse():
    n=200;b=np.full(n,1/n);aim=np.tile([-.0004,.0004],n//2)
    args=(b,aim,b,np.ones((n,1)),np.ones(n),np.tile([-.01,.01],n//2)[None,:],
          np.full(n,.0004),np.zeros(n))
    ordinary,_=cost_project_target(*args)
    penalized,_=cost_project_target(*args,risk_penalty_bp=3.)
    root,d=args[5],args[6]
    risk=lambda w:np.square(root@(w-b)).sum()+d@((w-b)**2)
    assert risk(penalized)<risk(ordinary)
    assert penalized.min()>=0 and abs(penalized.sum()-1)<1e-8
    with pytest.raises(ValueError):cost_project_target(*args,risk_penalty_bp=-1.)


def test_uninformative_negative_cross_products_use_the_declared_equal_prior():
    observations=[dict(available_date='2020-01-10',gram=np.eye(2),cross=np.array([-.2,-.8]))]
    requests=pd.DataFrame(dict(trade_date=['2020-01-14'],label_cutoff=['2020-01-13']))
    result=matured_stack_weights(observations,requests,['a','b'])
    np.testing.assert_allclose(result[['a','b']],[[.5,.5]])
