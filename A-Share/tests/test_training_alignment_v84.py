import numpy as np
import pytest
from quant_research.training_alignment_v84 import eligible, impact_proxy, centered_cost, training_mask, target, array_digest


def test_native_missing_liquidity_does_not_become_median_eligible():
    a=np.array([np.nan, 49e6, 50e6, 100e6, np.inf]);s=np.array([.02,.02,.02,0,.02])
    np.testing.assert_array_equal(eligible(a,s),[False,False,True,False,False])
    assert np.isnan(impact_proxy(a,s)[0])


def test_cost_two_leg_units_and_per_day_centering_without_y():
    a=np.array([50e6,200e6,50e6,200e6]);s=np.array([.02,.02,.04,.04])
    c=impact_proxy(a,s);np.testing.assert_allclose(c,[.002,.001,.004,.002])
    result=centered_cost(a,s,[slice(0,2),slice(2,4)])
    np.testing.assert_allclose(result,[.0005,-.0005,.001,-.001])
    np.testing.assert_array_equal(result[:2],centered_cost(a[:2],s[:2],[slice(0,2)]))


def test_maturity_strict_cut_and_purge_exclude_unknown_and_future_labels():
    d=np.array(['2019-12-10','2019-12-20','2019-12-31','2020-01-02','2019-12-01'],dtype='datetime64[ns]')
    k=np.array(['2019-12-19','2020-01-01','NaT','2020-01-10','2019-12-10'],dtype='datetime64[ns]')
    np.testing.assert_array_equal(training_mask(d,k,[.1,.1,.1,.1,np.nan],[True]*5,'2020-01-01'),[True,False,False,False,False])
    with pytest.raises(ValueError):training_mask(d,k,[.1]*5,[True]*5,'2025-01-01')


def test_cost_is_training_target_only_and_does_not_fill_missing_y():
    y=np.array([.05,np.nan,-.02]);c=np.array([.001,0,-.001])
    np.testing.assert_allclose(target(y,c,'liquid_cost'),[.049,np.nan,-.019],equal_nan=True)
    np.testing.assert_allclose(y,[.05,np.nan,-.02],equal_nan=True)
    np.testing.assert_allclose(target(y,c,'liquid_huber'),y,equal_nan=True)


def test_array_identity_includes_dtype_shape_and_values():
    x=np.arange(4,dtype='float32')
    assert array_digest(x)!=array_digest(x.astype('float64'))
    assert array_digest(x)!=array_digest(x.reshape(2,2))
