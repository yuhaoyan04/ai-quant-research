import numpy as np
import pytest
from quant_research.signal_mapping_v85 import map_signal as old,residualize
from quant_research.residual_amplitude_v86 import map_signal
from quant_research.strategy_iteration_v83 import symmetric


def sample():
    rng=np.random.default_rng(86);p=rng.normal(size=300);x=rng.normal(size=(300,9));x[:,0]=.7*symmetric(p)+.2*x[:,0]
    return p,x,rng.uniform(size=300)>.2


def test_old_full_and_residual_are_exact_shadows():
    p,x,ok=sample()
    for policy in ['full','residual']:
        a=map_signal(p,x,ok,policy);b=old(p,x,ok,policy)
        np.testing.assert_array_equal(a['score'],b['score']);np.testing.assert_array_equal(a['indices'],b['indices'])


def test_amplitude_preserves_residual_scale_instead_of_reranking():
    p,x,ok=sample();m=symmetric(p[ok]);e,_=residualize(m,x[ok])
    a=map_signal(p,x,ok,'amplitude')
    np.testing.assert_array_equal(a['model'],np.clip(np.round(e,12),-1,1))
    assert a['model'].std()<old(p,x,ok,'residual')['model'].std()


def test_novelty_uses_known_style_variance_not_return_confidence():
    p,x,ok=sample();e,info=residualize(symmetric(p[ok]),x[ok]);scale=np.sqrt(np.clip(1-info['style_r2'],0,1))
    a=map_signal(p,x,ok,'novelty')
    np.testing.assert_array_equal(a['model'],scale*symmetric(np.round(e,12)))
    assert 0<=a['diagnostic']['novelty_scale']<=1


def test_explained_prediction_cannot_expand_numerical_noise():
    p=np.arange(100.);x=np.zeros((100,9));x[:,0]=symmetric(p)
    for policy in ['amplitude','novelty']:
        a=map_signal(p,x,np.ones(100,bool),policy)
        np.testing.assert_array_equal(a['model'],np.zeros(100))


def test_outside_names_and_permutations_do_not_change_eligible_scores():
    p,x,ok=sample();rng=np.random.default_rng(860);ix=rng.permutation(len(p))
    for policy in ['amplitude','novelty']:
        a=map_signal(p,x,ok,policy);b=map_signal(p[ix],x[ix],ok[ix],policy)
        aa=dict(zip(a['indices'],a['score']));bb=dict(zip(ix[b['indices']],b['score']))
        for sid in aa:assert abs(aa[sid]-bb[sid])<1e-11
        pp=p.copy();pp[~ok]=1e9;np.testing.assert_array_equal(map_signal(pp,x,ok,policy)['score'],a['score'])


def test_invalid_policy_and_empty_pool():
    with pytest.raises(ValueError):map_signal([1.],np.zeros((1,9)),[True],'wrong')
    assert len(map_signal([1.],np.zeros((1,9)),[False],'amplitude')['score'])==0


def test_account_completion_calls_current_iteration_auditor(monkeypatch):
    from types import SimpleNamespace
    import research_residual_amplitude_v86 as study
    import audit_residual_amplitude_v86 as auditor
    spec={'id':'dispatch_regression'};calls=[]
    monkeypatch.setattr(study,'BOOK',SimpleNamespace(one=lambda s:{'status':'AUDITED'}))
    def checked(s,folder):
        calls.append((s,folder));return {'checked':s['id']}
    monkeypatch.setattr(auditor,'audit_case',checked)
    assert study.one(spec)=={'checked':'dispatch_regression'}
    assert calls==[(spec,study.B/'physical/accounts/dispatch_regression')]
