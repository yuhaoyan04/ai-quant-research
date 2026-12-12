import numpy as np
import pytest
from quant_research.style_retention_v87 import map_signal,RETENTION
from quant_research.residual_amplitude_v86 import map_signal as previous
from quant_research.signal_mapping_v85 import map_signal as original,residualize
from quant_research.strategy_iteration_v83 import symmetric


def sample():
    rng=np.random.default_rng(87);p=rng.normal(size=200);x=rng.normal(size=(200,9))
    x[:,0]=.7*symmetric(p)+.3*x[:,0]
    return p,x,rng.uniform(size=200)>.2


def test_frozen_endpoint_controls_are_exact():
    p,x,ok=sample()
    for policy in ['full','amplitude','pool_rank']:
        a=map_signal(p,x,ok,policy)
        b=original(p,x,ok,'model_rank') if policy=='pool_rank' else previous(p,x,ok,policy)
        np.testing.assert_array_equal(a['score'],b['score'])


def test_retention_formula_preserves_amplitude_without_reranking():
    p,x,ok=sample();m=symmetric(p[ok]);e,_=residualize(m,x[ok]);e=np.round(e,12)
    for policy,rho in RETENTION.items():
        a=map_signal(p,x,ok,policy)
        np.testing.assert_array_equal(a['model'],np.clip((1-rho)*e+rho*m,-1,1))
        assert a['diagnostic']['style_retention']==rho


def test_fully_style_explained_prediction_retains_declared_fraction():
    p=np.arange(100.);x=np.zeros((100,9));x[:,0]=symmetric(p)
    for policy,rho in RETENTION.items():
        a=map_signal(p,x,np.ones(100,bool),policy)
        np.testing.assert_array_equal(a['model'],rho*symmetric(p))


def test_constant_signal_cannot_create_model_alpha():
    for policy in RETENTION:
        a=map_signal(np.ones(100),np.zeros((100,9)),np.ones(100,bool),policy)
        np.testing.assert_array_equal(a['model'],np.zeros(100))


def test_security_permutation_does_not_change_signal():
    p,x,ok=sample();ix=np.random.default_rng(870).permutation(len(p))
    for policy in RETENTION:
        a=map_signal(p,x,ok,policy);b=map_signal(p[ix],x[ix],ok[ix],policy)
        aa=dict(zip(a['indices'],a['score']));bb=dict(zip(ix[b['indices']],b['score']))
        for sid in aa:assert abs(aa[sid]-bb[sid])<1e-11


def test_excluded_names_cannot_rescale_eligible_signal():
    p,x,ok=sample();pp=p.copy();pp[~ok]=1e9
    for policy in RETENTION:np.testing.assert_array_equal(map_signal(p,x,ok,policy)['score'],map_signal(pp,x,ok,policy)['score'])


def test_empty_small_and_invalid_inputs():
    for policy in RETENTION:
        assert not len(map_signal([1.],np.zeros((1,9)),[False],policy)['score'])
        np.testing.assert_array_equal(map_signal([1.],np.zeros((1,9)),[True],policy)['model'],[0.])
    with pytest.raises(ValueError):map_signal([np.nan],np.zeros((1,9)),[True],'retain50')
    with pytest.raises(ValueError):map_signal([1.],np.zeros((1,9)),[True],'wrong')


def test_account_completion_uses_current_iteration_auditor(monkeypatch):
    from types import SimpleNamespace
    import research_style_retention_v87 as study
    import audit_style_retention_v87 as auditor
    spec={'id':'dispatch_regression'};calls=[]
    monkeypatch.setattr(study,'BOOK',SimpleNamespace(one=lambda s:{'status':'AUDITED'}))
    def checked(s,folder):calls.append((s,folder));return {'checked':s['id']}
    monkeypatch.setattr(auditor,'audit_case',checked)
    assert study.one(spec)=={'checked':'dispatch_regression'}
    assert calls==[(spec,study.B/'physical/accounts/dispatch_regression')]


def test_separate_signal_reconstruction_matches_all_policies():
    from audit_style_retention_v87 import reference
    from quant_research.style_retention_v87 import POLICIES
    p,x,ok=sample()
    for policy in POLICIES:
        a=map_signal(p,x,ok,policy);ids,score=reference(p,x,ok,policy)
        np.testing.assert_array_equal(ids,a['indices'])
        np.testing.assert_allclose(score,a['score'],rtol=0,atol=2e-12)


def test_finisher_cannot_dispatch_public_validation_to_parent(monkeypatch,tmp_path):
    import json,sys
    import finish_style_retention_v87 as finish
    (tmp_path/'accounts_acceptance.json').write_text(json.dumps({'checked':130}))
    (tmp_path/'signal_audit_acceptance.json').write_text(json.dumps({'status':'PASS'}))
    for stage in ['analysis','diagnostic','stress','publication']:
        (tmp_path/f'{stage}_acceptance.json').write_text('{}')
    calls=[]
    monkeypatch.setattr(finish,'B',tmp_path)
    monkeypatch.setattr(finish,'alive',lambda _:False)
    monkeypatch.setattr(finish.subprocess,'run',lambda args,**kwargs:calls.append(args))
    monkeypatch.setattr(sys,'argv',['finish_style_retention_v87.py','--owner-pid','1'])
    finish.main()
    assert calls[-2][1].endswith('/scripts/validate_public_v87.py')
    assert calls[-1][1].endswith('/scripts/seal_style_retention_v87.py')


def test_unsealed_audit_initializes_registered_context_before_checking(monkeypatch,tmp_path):
    import json,sys
    import run_style_retention_v87 as runner
    import research_style_retention_v87 as study
    import audit_style_retention_v87 as auditor
    spec={'id':'context_regression'};calls=[]
    (tmp_path/'accounts_acceptance.json').write_text(json.dumps({'status':'PASS'}))
    (tmp_path/'plan.json').write_text(json.dumps({'specs':[spec]}))
    monkeypatch.setattr(runner,'B',tmp_path)
    monkeypatch.setattr(study,'PLAN',None)
    monkeypatch.setattr(study,'setup',lambda:calls.append(('setup',study.PLAN)))
    monkeypatch.setattr(auditor,'audit_case',lambda s,f:calls.append(('audit',s)))
    monkeypatch.setattr(sys,'argv',['run_style_retention_v87.py','--phase','audit'])
    runner.main()
    assert calls==[('setup',{'specs':[spec]}),('audit',spec)]
