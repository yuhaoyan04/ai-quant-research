import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from diagnose_final_gross_reference import official_reference,paired_outputs


def test_official_date_code_filter_precedes_numeric_decode(tmp_path):
    f=tmp_path/'official.csv';f.write_text('index_code,trade_date,price_daily_return,total_return_daily_return\n000852,2024-12-31,not-decoded,not-decoded\n000300,2025-01-02,not-decoded,not-decoded\n000852,2025-01-02,0.01,0.011\n000852,2026-11-26,not-decoded,not-decoded\n')
    r=official_reference(f);assert len(r)==1 and r.price_daily_return.iloc[0]==.01


def test_first_test_return_included_from_common_previous_close_anchor():
    p=pd.DataFrame(dict(trade_date=['2025-01-02','2025-01-03'],proxy_return=[.01,.02]))
    o=pd.DataFrame(dict(trade_date=p.trade_date,price_daily_return=[.005,.01],total_return_daily_return=[.006,.011]))
    d,m=paired_outputs(p,o)
    assert d.total_nav.iloc[0]==101 and m.returns.eq(2).all()
    assert d.price_return.equals(d.total_return)
    np.testing.assert_allclose(d.price_active,[.005,.01]);np.testing.assert_allclose(d.total_active,[.004,.009])


def test_missing_date_cannot_be_dropped_by_intersection():
    p=pd.DataFrame(dict(trade_date=['2025-01-02','2025-01-03'],proxy_return=[.01,.02]))
    o=pd.DataFrame(dict(trade_date=['2025-01-03'],price_daily_return=[.01],total_return_daily_return=[.011]))
    with pytest.raises(ValueError,match='identical session'):paired_outputs(p,o)
