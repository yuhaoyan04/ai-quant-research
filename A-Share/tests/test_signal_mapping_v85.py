import numpy as np
import pytest
from scipy.stats import rankdata
from quant_research.signal_mapping_v85 import map_signal,residualize


def test_full_mapping_reproduces_original_bitwise():
    rng=np.random.default_rng(85);p=rng.normal(size=100);x=rng.uniform(-1,1,(100,9));eligible=np.arange(100)%2==0
    a=map_signal(p,x,eligible,'full')
    ref=.2*(2*(rankdata(p)-1)/99-1)+.25*np.mean([x[:,i] for i in range(5)],axis=0)-.25*np.mean([x[:,i] for i in range(5,8)],axis=0)-.3*x[:,8]
    np.testing.assert_array_equal(a['score'],ref)
    np.testing.assert_array_equal(a['indices'],np.arange(100))


def test_gate_and_rank_are_separate_and_ignore_excluded_extremes():
    p=np.array([0.,1,2,3]);x=np.zeros((4,9));ok=np.array([False,True,True,True])
    gate=map_signal(p,x,ok,'native_gate');mapped=map_signal(p,x,ok,'model_rank')
    assert gate['model'][0]!=mapped['model'][0]
    p[0]=1000000
    np.testing.assert_array_equal(map_signal(p,x,ok,'model_rank')['score'],mapped['score'])
    np.testing.assert_array_equal(mapped['indices'],[1,2,3])


def test_mapping_is_permutation_equivariant_with_ties():
    rng=np.random.default_rng(850);p=np.round(rng.normal(size=100),1);x=rng.normal(size=(100,9));ok=rng.uniform(size=100)>.2;perm=rng.permutation(100)
    for policy in ['full','native_gate','model_rank','all_rank','residual']:
        a=map_signal(p,x,ok,policy);b=map_signal(p[perm],x[perm],ok[perm],policy)
        af=dict(zip(a['indices'],a['score']));bf=dict(zip(perm[b['indices']],b['score']))
        assert set(af)==set(bf)
        for sid in af:assert abs(af[sid]-bf[sid])<1e-12


def test_style_projection_is_neutral_before_rank_and_zero_for_explained_signal():
    rng=np.random.default_rng(851);x=rng.normal(size=(200,9));x[:,8]=x[:,0];m=x[:,0]*.2+x[:,2]+rng.normal(size=200)
    e,info=residualize(m,x);assert info['orthogonality_error']<1e-12
    assert np.max(abs(np.column_stack([np.ones(200),x]).T@e))<1e-10
    e,_=residualize(x[:,0]+2*x[:,2],x);np.testing.assert_array_equal(e,np.zeros(200))


def test_empty_native_pool_and_nonfinite_inputs_fail_explicitly():
    a=map_signal(np.arange(10.),np.zeros((10,9)),np.zeros(10,bool),'model_rank');assert len(a['score'])==0
    with pytest.raises(ValueError):map_signal(np.array([np.nan]),np.zeros((1,9)),[True],'full')
    a=map_signal(np.ones(1),np.ones((1,9)),[True],'all_rank');np.testing.assert_array_equal(a['score'],[0.])
