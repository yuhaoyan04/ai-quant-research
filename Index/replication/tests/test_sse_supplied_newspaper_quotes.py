from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'enhancement/scripts'))
from certify_sse_supplied_newspaper_quotes import NOTE, priced_row, unique_cent


ROW = '600682 南京新百 12.63 -17.99 14.50 12.55'
HEADER = '沪市A股行情代码 简称 收盘 涨跌幅(%) 最高 最低'


def test_named_fields_bound_to_particular_attributed_table():
    raw = HEADER + ROW + NOTE + '沪市ST股行情'
    name, data = priced_row(ROW, raw, '600682')
    assert name == '南京新百' and data == ['12.63', '-17.99', '14.50', '12.55']
    assert str(unique_cent(*data[:2])) == '15.40'


@pytest.mark.parametrize('raw', [
    HEADER + NOTE + '沪市ST股行情' + ROW,
    HEADER + ROW + '沪市ST股行情' + NOTE,
    HEADER.replace('涨跌幅', '偏离值') + ROW + NOTE + '沪市ST股行情',
    HEADER + ROW + ROW + NOTE + '沪市ST股行情',
    HEADER + ROW.replace('12.63', '12.64') + NOTE + '沪市ST股行情',
    HEADER + ROW + NOTE.replace('上海', '深圳') + '沪市ST股行情',
])
def test_conflicting_rows_wrong_scope_and_wrong_column_fail(raw):
    with pytest.raises(ValueError):
        priced_row(ROW, raw, '600682')


@pytest.mark.parametrize('close,pct', [('12.6','-17.99'),('12.63','-18.0'),('1000.00','0.00'),
                                      ('0.00','0.00'),('1.00','-100.00'),('1.00','3000.55')])
def test_rejects_nonunique_impossible_or_imprecisely_printed_ticks(close, pct):
    with pytest.raises(ValueError):
        unique_cent(close, pct)
