import numpy as np
import pytest

from index_build.risk_direction import inverse_risk_direction


def test_woodbury_direction_matches_dense_neutral_covariance_solution():
    rng=np.random.default_rng(852);n=60
    q=rng.normal(size=n);h=np.eye(3)[np.arange(n)%3]
    d=rng.uniform(.01,.04,n);root=rng.normal(0,.02,(4,n))
    covariance=np.diag(d)+root.T@root
    iq=np.linalg.solve(covariance,q);ih=np.linalg.solve(covariance,h)
    expected=iq-ih@np.linalg.solve(h.T@ih,h.T@iq)
    actual=inverse_risk_direction(q,h,d,root)
    np.testing.assert_allclose(actual,expected,rtol=1e-11,atol=1e-10)
    np.testing.assert_allclose(h.T@actual,0,atol=1e-10)
    with pytest.raises(ValueError):inverse_risk_direction(q,h,-d,root)


def test_global_covariance_scaling_does_not_change_normalized_direction():
    rng=np.random.default_rng(42);n=30
    q=rng.normal(size=n);h=np.ones((n,1));d=rng.uniform(.01,.05,n);root=rng.normal(0,.02,(3,n))
    a=inverse_risk_direction(q,h,d,root);b=inverse_risk_direction(q,h,4*d,2*root)
    np.testing.assert_allclose(a/np.abs(a).sum(),b/np.abs(b).sum(),atol=1e-12)
