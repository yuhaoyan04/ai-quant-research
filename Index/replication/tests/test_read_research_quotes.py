from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'enhancement/scripts'))
from read_research_quotes import read_development_quotes, proxy_moves


def test_halted_valuation_and_ex_date_use_the_declared_reference():
    rows = pd.DataFrame({'instrument_id':['test']*4,'trade_date':pd.date_range('2020-02-10',periods=4),
        'mark_close':[10,10,9.18,9.25], 'observed_trade':[True,False,True,True],
        'close':[10,None,9.18,9.25], 'pre_close':[9.9,10,9,None]})
    returns = proxy_moves(rows).reference_proxy_return
    assert pd.isna(returns[0]) and pd.isna(returns[3])
    assert returns[1] == 0 and returns[2] == pytest.approx(.02)


def test_reserved_boundary_precedes_any_file_access(tmp_path):
    with pytest.raises(ValueError):
        read_development_quotes('test','2024-12-31','2025-01-01',tmp_path/'missing')
