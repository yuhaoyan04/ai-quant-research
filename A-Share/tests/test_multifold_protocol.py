import numpy as np
import pytest
from quant_research.multifold_protocol import (
    matured_mask,
    direct_weights,
    training_ic_buckets,
)


def test_purge_uses_label_availability_not_just_signal_or_exit():
    mask = matured_mask(
        ["2019-12-20", "2019-12-23", "2020-01-02", "2019-12-19"],
        ["2019-12-31", "2020-01-02", "2020-01-06", "NaT"],
        [0.1, 0.2, 0.3, 0.4],
        "2020-01-01",
    )
    np.testing.assert_array_equal(mask, [True, False, False, False])
    # A label known exactly at the boundary must also be excluded.
    assert not matured_mask(["2019-12-20"], ["2020-01-01"], [0.1], "2020-01-01")[0]


def test_positive_weights_preserve_sizes_and_have_a_long_only_fallback():
    np.testing.assert_allclose(direct_weights([-2, 1, 3], "positive"), [0, 0.25, 0.75])
    np.testing.assert_allclose(direct_weights([-2, -1], "positive"), [0.5, 0.5])
    for mode in ["positive", "softmax"]:
        w = direct_weights([-100, 0, 1, 100], mode)
        assert (w >= 0).all() and abs(w.sum() - 1) < 1e-14
    with pytest.raises(ValueError):
        direct_weights([np.inf], "positive")


def test_softmax_is_stable_under_common_shift_and_scale():
    a = np.array([-3.0, 0, 1, 9])
    np.testing.assert_allclose(
        direct_weights(a, "softmax"), direct_weights(a * 100 + 3, "softmax")
    )


def test_factor_buckets_are_training_only_balanced_and_handle_negative_direction():
    values = np.array([-0.5, -0.4, -0.3, -0.2, -0.1, 0.01, 0.02, 0.03, 0.04, 0.05])
    a = training_ic_buckets(values)
    b = training_ic_buckets(values, absolute=True)
    np.testing.assert_array_equal(a, np.arange(10))
    assert b[0] == 9 and b[5] == 0
