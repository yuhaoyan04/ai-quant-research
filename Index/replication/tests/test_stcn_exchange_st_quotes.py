from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'enhancement/scripts'))
from certify_stcn_exchange_st_quotes import FOOT, observed_ocr, observed_text


def observed():
    return dict(footnote=FOOT.format('深沪证券交易所')+'。',table_name='上交所 ST 股',session_date='2011.3.1 星期二',
                close_header='收盘',pct_header='升跌',column_units='元/美元 (%)',
                target_row='600891 ST 秋林 12.69 11.32 1688 37.11 19.66')


def test_read_exact_ocr_cells():
    assert observed_ocr(observed(), '600891', '2011-03-01') == ('12.69', '11.32')


@pytest.mark.parametrize('field,change', [('footnote','本版由聚源数据提供'),('table_name','深交所 ST 股'),
    ('close_header','估价'),('pct_header','偏离值'),('column_units','基点'),('session_date','2011.3.2 星期三'),
    ('target_row','600892 ST 秋林 12.69 11.32 1688 37.11 19.66')])
def test_source_fields_may_not_be_inferred(field,change):
    data=observed()
    data[field]=change
    with pytest.raises(ValueError):
        observed_ocr(data, '600891', '2011-03-01')


def test_wrong_section_does_not_verify_field():
    text=FOOT.format('上交所')+' 2010·6·9星期三 权证数据来源:聚源数据。上交所ST股代码股票简称收盘(元/美元)升跌(%)'
    other_section='深交所ST股\n600728 \ue012ST 新太 10.86 -26.92 1274 25.18 485.69'
    with pytest.raises(ValueError):
        observed_text(text+other_section, '600728','2010-06-09')
