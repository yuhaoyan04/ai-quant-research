import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from study_oldsignal_refinement import scale_risk


def test_unscaled_control_preserves_arrays_without_copy_or_rounding():
    root=np.array([[.01,.02],[-.004,.003]]);d=np.array([.0001,.0003])
    r,v=scale_risk(root,d,1.)
    assert r is root and v is d


def test_whole_portfolio_variance_is_scaled_without_changing_structure():
    root=np.array([[.01,.02],[-.004,.003]]);d=np.array([.0001,.0003]);a=np.array([.03,-.04]);k=2.73
    old=root.copy();specific=d.copy();r,v=scale_risk(root,d,k)
    np.testing.assert_allclose((r@a)@(r@a)+v@(a*a),k*((root@a)@(root@a)+d@(a*a)),rtol=1e-14)
    assert np.array_equal(root,old) and np.array_equal(d,specific)


@pytest.mark.parametrize('k',[0.,-1.,np.inf,np.nan])
def test_nonpositive_or_nonfinite_scale_rejected(k):
    with pytest.raises(ValueError):scale_risk(np.ones((1,2)),np.ones(2),k)
