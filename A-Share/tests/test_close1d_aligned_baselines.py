import numpy as np

from quant_research.close1d_aligned_baselines import direction_weights


def test_direction_alignment_uses_sign_but_ignores_nonzero_ic_magnitude():
    ic = np.array([.62, .001, -.3, -.02, 0., np.nan])
    days = np.array([90, 40, 90, 50, 100, 0])
    np.testing.assert_array_equal(direction_weights(ic, days), np.array([1., 1., -1., -1., 0., 0.]) / len(ic))
