import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from check_fast_shape_risk_v2 import csv,parse_numeric


def test_empty_numeric_csv_retains_full_float_repr(tmp_path):
    values=[None,.00012345678901234567,-.0000013725898123456789,np.nextafter(1e-8,2e-8)]
    path=tmp_path/'daily.csv';pd.DataFrame({'z':values}).to_csv(path,index=False)
    # Keep another column so an entirely empty numeric field still forms a row.
    pd.DataFrame({'day':['a','b','c','d'],'z':values}).to_csv(path,index=False)
    parsed=parse_numeric(csv(path).z)
    assert np.isnan(parsed.iloc[0])
    for actual,expected in zip(parsed.iloc[1:],values[1:]):assert actual.hex()==float(expected).hex()
