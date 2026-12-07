"""Near-zero trades are smooth points, not the L1 nondifferentiable center."""
import numpy as np
from quant_research.liquidity_impact_weights import impact_weights


def test_tiny_nonzero_changes_keep_the_square_root_subgradient():
    n=100;p=np.ones(n)/n
    # Balanced tiny alphas around a common center produce many adjustments
    # below 1e-7, where the old L1-only kink tolerance was invalid.
    w,info=impact_weights(np.arange(n),np.full(n,.3),np.full(n,.02),.01,p,
        np.full(n,.08),np.full(n,1e4),2e7,eta=.5,alpha_scale=.002)
    assert ((abs(w-p)>1e-12)&(abs(w-p)<1e-7)).any()
    assert info['kkt_max_error']<=1e-7 and abs(w.sum()-1)<1e-8
