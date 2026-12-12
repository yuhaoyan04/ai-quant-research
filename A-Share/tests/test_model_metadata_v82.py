import json,numpy as np,pytest
from quant_research.model_metadata_v82 import normalize_native_marker

def test_xgb_native_sentinel_is_typed_without_altering_a_data_value():
    r=dict(task=dict(model="xgb"),parameters=dict(missing=np.nan,n_estimators=300),daily_ic=.1)
    normalize_native_marker(r)
    assert r["parameters"]["missing"]=="NaN"
    assert r["daily_ic"]==.1
    assert r["parameters"]["n_estimators"]==300
    json.dumps({"results":[r]},allow_nan=False)

def test_invalid_metric_is_still_refused():
    r=dict(task=dict(model="xgb"),parameters=dict(missing=np.nan),daily_ic=np.nan)
    normalize_native_marker(r)
    with pytest.raises(ValueError):json.dumps(r,allow_nan=False)

def test_other_algorithms_and_infinite_native_parameters_are_not_silently_rewritten():
    r=dict(task=dict(model="ridge"),parameters=dict(alpha=np.nan))
    normalize_native_marker(r)
    with pytest.raises(ValueError):json.dumps(r,allow_nan=False)
    r=dict(task=dict(model="xgb"),parameters=dict(missing=np.inf))
    normalize_native_marker(r)
    with pytest.raises(ValueError):json.dumps(r,allow_nan=False)
