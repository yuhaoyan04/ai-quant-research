"""Exercise SZSE archive identity, source precision, and fail-closed projection."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'enhancement/scripts'))
from certify_szse_archive_references import COLS, archive_row, check_target


def sample():
    row = dict(zqdm='000616', jyrq='2007-11-14', qss='20.31', ks='20.31', zg='20.68',
               zd='19.50', ss='20.65', sdf='1.67')
    return [dict(metadata=dict(catalogid='1815_stock', tabkey='tab1', recordcount=1, cols=dict(COLS)), data=[row])]


@pytest.mark.parametrize('field,value', [('catalogid','1815_stock_snapshot'), ('tabkey','tab2'), ('recordcount',2),
                                         ('cols',{'qss':'收盘'})])
def test_rejects_wrong_report_or_fields(field, value):
    payload = sample()
    payload[0]['metadata'][field] = value
    with pytest.raises(ValueError):
        archive_row(payload, '000616', '2007-11-14')


@pytest.mark.parametrize('code,day', [('000618','2007-11-14'),('000616','2007-11-15'),('000616','2025-11-14')])
def test_requires_exact_historical_identity(code, day):
    with pytest.raises(ValueError):
        archive_row(sample(), code, day)


def test_missing_row_proves_no_reference():
    payload = sample()
    payload[0]['metadata']['recordcount'] = 0
    payload[0]['data'] = []
    row = archive_row(payload, '000616', '2007-11-14')
    assert row is None
    with pytest.raises(ValueError):
        check_target(row, {})


@pytest.mark.parametrize('field,value', [('open',20.32), ('pre_close',20.30), ('pct_chg',1.68)])
def test_requires_native_and_raw_fields_at_published_precision(field, value):
    row = archive_row(sample(), '000616', '2007-11-14')
    native = dict(open=20.31, high=20.68, low=19.50, close=20.65, pre_close=20.31, pct_chg=1.67405)
    check_target(row, native)
    native[field] = value
    with pytest.raises(ValueError):
        check_target(row, native)
