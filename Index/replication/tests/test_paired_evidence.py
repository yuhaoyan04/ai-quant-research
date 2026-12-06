import numpy as np
import pandas as pd
import pytest

from index_build.paired_evidence import paired_sensitivity


def test_paired_evidence_requires_aligned_days_and_responds_to_concentrated_gains():
    days = pd.bdate_range("2024-01-01", periods=60)
    reference = pd.Series(0., index=days)
    active = pd.Series([.01] * 5 + [-.0001] * 55, index=days)
    result = paired_sensitivity(active, reference, draws=200)
    assert (result.annual_geometric_excess > 0).all()
    assert (result.annual_excess_neutralize_top5 < 0).all()
    np.testing.assert_allclose(result.top5_share_of_positive_log_excess, 1.)
    pd.testing.assert_frame_equal(result, paired_sensitivity(active, reference, draws=200))
    with pytest.raises(ValueError, match="Aligned"):
        paired_sensitivity(active, reference.iloc[::-1])
