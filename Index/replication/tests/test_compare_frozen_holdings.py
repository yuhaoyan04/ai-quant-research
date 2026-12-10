import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'enhancement/scripts'))
from compare_frozen_holdings import equity_metrics, pair_metrics, risk_metrics


def test_cash_and_outside_count_towards_active_share_and_pair_distance():
    idx=pd.Index(['a','b','out'])
    b=pd.Series([.6,.4,0.],idx)
    w=pd.Series([.55,.41,.02],idx)
    other=pd.Series([.6,.4],idx[:2])
    m=equity_metrics(w,b,.02)
    assert m['active_share']==pytest.approx(.05)
    assert m['inside_positive_active_weight']==pytest.approx(.01)
    assert m['top10_positive_active_fraction']==1 and m['effective_positive_names']==1
    assert m['inside_overweight_count']==1 and m['inside_underweight_count']==1 and m['held_names']==3
    both=pair_metrics(w,other,b[b>0],.02,0)
    assert both['half_l1_including_cash']==pytest.approx(.05)
    assert both['overweight_jaccard']==0 and np.isnan(both['active_weight_correlation'])


def test_risk_uses_signed_outside_holding_and_additive_daily_variances():
    ids=pd.Index(['a','b','out'])
    ctx=dict(ids=ids,root=np.array([[.01,.02,.04]]),d=np.array([.001,.002,.003]),
             h=np.array([[1,0],[0,1],[0,1]]),beta_style=np.array([1.,2.,3.]))
    a=pd.Series([-.05,.01,.02],ids)
    m=risk_metrics(a,ctx)
    assert m['annual_factor_variance']==pytest.approx(252*.0005**2)
    assert m['annual_specific_variance']==pytest.approx(252*(.001*.05**2+.002*.01**2+.003*.02**2))
    assert m['predicted_te']**2==pytest.approx(m['annual_factor_variance']+m['annual_specific_variance'])
    assert m['beta_style_active']==pytest.approx(.03)
    assert m['max_abs_industry_active']==pytest.approx(.05)
