"""Known-liquidity sample filters, with unchanged prediction universe and Y."""
import numpy as np
from .finance_subset import mature_indices,date_equal_weights


def training_indices(dates,known,y,start,cut,*,pool,liquidity=None,threshold=5e7):
    indices=mature_indices(dates,known,y,start,cut)
    if pool=='broad':return indices
    if pool!='liquid' or liquidity is None:raise ValueError('Unknown training pool')
    amount=np.asarray(liquidity,float)
    if amount.shape!=np.asarray(y).shape:raise ValueError('Liquidity and label rows differ')
    valid=np.isfinite(amount[indices])&(amount[indices]>=threshold)
    return indices[valid]


def recipe_column(recipe):
    if recipe not in {'median','rank'}:raise ValueError('Undeclared forest target recipe')
    return {'median':1,'rank':3}[recipe]
