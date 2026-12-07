import numpy as np
import pytest
from quant_research.forest_objective import training_indices,recipe_column


def test_training_liquidity_is_known_at_signal_and_never_imputed():
    d=['2023-12-18']*5;k=['2023-12-28']*5;y=[1,2,3,4,5]
    liquidity=[5e7,4e7,np.nan,np.inf,9e7]
    assert training_indices(d,k,y,'2010-01-01','2024-01-01',pool='broad').tolist()==[0,1,2,3,4]
    assert training_indices(d,k,y,'2010-01-01','2024-01-01',pool='liquid',liquidity=liquidity).tolist()==[0,4]


def test_future_label_or_missing_label_cannot_enter_liquid_training():
    assert training_indices(['2023-12-18']*3,['2024-01-01','2023-12-28','2023-12-28'],
        [1,np.nan,3],'2010-01-01','2024-01-01',pool='liquid',liquidity=[9e7]*3).tolist()==[2]
    assert recipe_column('median')==1 and recipe_column('rank')==3
    with pytest.raises(ValueError):recipe_column('unplanned')
