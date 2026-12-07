"""Causal low-dimensional stacking of previously fitted stock ranks."""

import numpy as np
import pandas as pd
from scipy.optimize import nnls


def open_horizon_return(gross, overnight, valid, observed):
    """Open(t) to open(t+h), including only audited intervening price links.

    Inputs have h+1 dated rows. Last-day intraday return is never used.
    Suspended intermediate sessions may have gross=1, but both endpoints must trade.
    """
    gross, overnight, valid, observed = map(np.asarray, (gross, overnight, valid, observed))
    if (gross.ndim != 2 or len(gross) < 2 or any(x.shape != gross.shape for x in [overnight,valid,observed])):
        raise ValueError('Aligned horizon-by-security inputs are required')
    usable = (valid.all(axis=0) & observed[0] & observed[-1]
              & np.isfinite(gross[:-1]).all(axis=0) & (gross[:-1] > 0).all(axis=0)
              & np.isfinite(overnight[[0,-1]]).all(axis=0) & (overnight[[0,-1]] > 0).all(axis=0))
    result = np.full(gross.shape[1], np.nan)
    result[usable] = (np.prod(gross[:-1,usable], axis=0)
                      * overnight[-1,usable]/overnight[0,usable]-1)
    return result


def matured_stack_weights(observations, requests, fields):
    """Equal-cross-section nonnegative least squares, using only mature historical labels.

    Observations carry each date's normalized Gram matrix and rank-response cross product.
    Eigen square roots solve a k-dimensional NNLS without retaining all stock observations.
    """
    if not requests.label_cutoff.lt(requests.trade_date).all():
        raise ValueError('Label cutoff must precede the decision')
    k = len(fields)
    rows = []
    for request in requests.sort_values('trade_date').itertuples(index=False):
        past = [o for o in observations if o['available_date'] < request.label_cutoff]
        weight = np.ones(k)/k
        if past:
            gram = np.mean([o['gram'] for o in past], axis=0)
            cross = np.mean([o['cross'] for o in past], axis=0)
            eigen, vector = np.linalg.eigh(gram)
            keep = eigen > np.finfo(float).eps*max(1., eigen.max())*k
            root = np.sqrt(eigen[keep])[:,None]*vector[:,keep].T
            response = (vector[:,keep].T @ cross)/np.sqrt(eigen[keep])
            if len(root):
                coefficients, _ = nnls(root, response)
                if coefficients.sum() > 1e-12:
                    weight = coefficients/coefficients.sum()
        rows.append(dict(trade_date=request.trade_date,label_cutoff=request.label_cutoff,
            matured_cross_sections=len(past),
            last_label_available=max(o['available_date'] for o in past) if past else None,
            **dict(zip(fields,weight.tolist(),strict=True))))
    return pd.DataFrame(rows)
