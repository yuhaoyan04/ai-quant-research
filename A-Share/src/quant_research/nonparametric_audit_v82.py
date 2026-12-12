"""Independent factor-weight certificate, including the retained legacy IC field."""
import numpy as np
from quant_research.strict_integrity import require

def certificate(training_daily_ic,model,equal):
    ic=np.nan_to_num(np.nanmean(np.asarray(training_daily_ic,float),axis=0))
    weights=np.sign(ic) if equal else ic.copy()
    weights/=max(abs(weights).sum(),1e-30)
    stored_ic=ic if equal else weights
    require(np.allclose(model["training_ic"],stored_ic,atol=1e-13,rtol=0) and
            np.allclose(model["weights"],weights,atol=1e-13,rtol=0),"Nonparametric mature-training IC or weights differ")
    return dict(direction_source="mature training only",l1_weight=float(abs(weights).sum()),
        stored_training_ic_representation="raw IC" if equal else "L1-normalized raw IC; legacy field name",
        independently_reconstructed_raw_training_ic=ic.tolist())
