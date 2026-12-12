import numpy as np
import pytest
from quant_research.nonparametric_audit_v82 import certificate

def test_raw_ic_reconstructed_and_normalized_legacy_metadata_distinguished():
    daily=np.array([[.1,-.2,0],[.3,-.4,0]])
    weights=np.array([.4,-.6,0])
    result=certificate(daily,dict(training_ic=weights.copy(),weights=weights.copy()),False)
    np.testing.assert_allclose(result["independently_reconstructed_raw_training_ic"],[.2,-.3,0])
    assert "normalized" in result["stored_training_ic_representation"]
    with pytest.raises(ValueError):
        certificate(daily,dict(training_ic=weights,weights=np.abs(weights)),False)

def test_direction_equal_uses_raw_ic_and_handles_zero_signal():
    daily=np.array([[.1,-.2,0],[.3,-.4,0]])
    result=certificate(daily,dict(training_ic=np.array([.2,-.3,0]),weights=np.array([.5,-.5,0])),True)
    assert result["stored_training_ic_representation"]=="raw IC"
    assert certificate(np.zeros((2,3)),dict(training_ic=np.zeros(3),weights=np.zeros(3)),False)["l1_weight"]==0
