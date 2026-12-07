import numpy as np
import pytest

from index_build.signal_transforms import centered_ranks,weighted_industry_moments


def test_missing_scores_remain_neutral_and_do_not_enter_rank_denominator():
    score=np.array([1.,2.,3.,np.nan,10.])
    eligible=np.array([True,True,True,True,False])
    result=centered_ranks(score,eligible=eligible)
    np.testing.assert_allclose(result,[-2/3,0,2/3,0,0],atol=1e-15)
    np.testing.assert_array_equal(centered_ranks(np.ones(4)),np.zeros(4))


def test_industry_ranks_do_not_depend_on_other_industries_and_handle_singletons():
    x=np.array([1.,2.,3.,5.,6.,100.]);g=np.array(['a','a','a','b','b','c'])
    r=centered_ranks(x,g);x[g=='b']+=1000
    np.testing.assert_allclose(centered_ranks(x,g),r,atol=1e-15)
    assert r[-1]==0


def test_industry_weighted_moments_ignore_shared_industry_shifts_and_stay_psd():
    x=np.array([[1.,2.],[3.,1.],[4.,5.],[8.,7.]])
    y=np.array([.1,-.1,.2,-.3]);b=np.array([.1,.2,.3,.4]);g=np.array(['a','a','b','b'])
    gram,cross=weighted_industry_moments(x,y,b,g)
    altered=x.copy();altered[g=='a']+=10
    shifted=y.copy();shifted[g=='b']+=.5
    gram2,cross2=weighted_industry_moments(altered,shifted,b,g)
    np.testing.assert_allclose(gram,gram2,atol=1e-14)
    np.testing.assert_allclose(cross,cross2,atol=1e-14)
    assert np.linalg.eigvalsh(gram).min()>-1e-12
    with pytest.raises(ValueError):weighted_industry_moments(x,y,-b,g)
