import numpy as np
import pandas as pd
import pytest

from quant_research.factor_group_signals_v107 import score_groups, weight_matrix


def frame():
    # Two factors per bin make the normalization directly observable.
    rows = []
    for group in range(1, 11):
        rows.extend([
            {"label": "target", "bin": group, "factor": f"a{group}", "training_ic": .2},
            {"label": "target", "bin": group, "factor": f"b{group}", "training_ic": -.1},
        ])
    return pd.DataFrame(rows)


def test_weight_matrix_uses_training_direction_and_equal_bin_mass():
    data = frame()
    names = data.factor.tolist()
    weights = weight_matrix(data, names, "target")
    assert weights.shape == (20, 10)
    assert weights.dtype == np.float64
    for group in range(1, 11):
        assert weights[names.index(f"a{group}"), group - 1] == .5
        assert weights[names.index(f"b{group}"), group - 1] == -.5
    assert np.count_nonzero(weights) == 20


@pytest.mark.parametrize("mutation", ["duplicate", "unknown", "nonfinite", "missing_group"])
def test_weight_matrix_rejects_invalid_membership(mutation):
    data = frame()
    names = data.factor.tolist()
    if mutation == "duplicate":
        data = pd.concat([data, data.iloc[[0]]], ignore_index=True)
    elif mutation == "unknown":
        data.loc[0, "factor"] = "not_declared"
    elif mutation == "nonfinite":
        data.loc[0, "training_ic"] = np.inf
    else:
        data = data[data.bin != 10]
    with pytest.raises(ValueError):
        weight_matrix(data, names, "target")


def test_score_groups_preserves_ties_and_zero_direction():
    ranks = np.array([[.4, .4, .8], [.1, .1, .1]])
    weights = np.array([[1., 0.], [-1., 0.], [0., 0.]])
    scores = score_groups(ranks, weights)
    np.testing.assert_array_equal(scores[:, 0], [0., 0.])
    np.testing.assert_array_equal(scores[:, 1], [0., 0.])
    assert scores.dtype == np.float64


def test_score_groups_rejects_nonfinite_or_mismatched_arrays():
    with pytest.raises(ValueError):
        score_groups([[1., np.nan]], [[1.]])
    with pytest.raises(ValueError):
        score_groups([[1., 2.]], [[1.]])
