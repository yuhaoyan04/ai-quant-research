"""Normalize the XGBoost native NaN missing-marker in receipts, never observations/metrics."""
import math
from pathlib import Path
from quant_research.strict_integrity import require,sha256

def normalize_native_marker(record):
    if record.get("task",{}).get("model")!="xgb":return record
    params=record.get("parameters",{})
    missing=params.get("missing")
    if isinstance(missing,float) and math.isnan(missing):
        record["parameters"]=dict(params,missing="NaN")
        record["native_parameter_markers"]={"missing":"IEEE NaN; native XGBoost missing-value sentinel"}
        record["metadata_adapter_sha256"]=sha256(__file__)
    elif missing=="NaN":
        require(record.get("native_parameter_markers",{}).get("missing")=="IEEE NaN; native XGBoost missing-value sentinel",
                "Untyped XGBoost NaN metadata")
    return record
