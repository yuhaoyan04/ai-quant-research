from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'enhancement/scripts'))
from certify_sse_bulletin_reprint_reference import actual_bulletin_rate


BODY = """<title>上交所公开交易信息(2009年3月4日)</title><founder-content>
<p>ＳＴ磁卡（６００８００）</p><p>涨跌幅：＋４６．７２％ 成交金额：６３１０７．３１万元</p>
<p>买入席位名称 合计金额（元）</p></founder-content>"""


def test_reprint_requires_named_security_and_actual_percentage():
    assert actual_bulletin_rate(BODY, '600800', '2009-03-04')[:2] == ('ST磁卡', '+46.72')


@pytest.mark.parametrize('old,new', [
    ('涨跌幅', '偏离值'), ('600', 'x'), ('3月4日','3月3日'), ('４６．７２','４６．７'),
    ('买入席位名称','其他证券'), ('上交所公开交易信息','市场交易信息'),
])
def test_other_statistics_are_not_individual_security_changes(old, new):
    if old == '600':
        old = '６００８００'
    with pytest.raises(ValueError):
        actual_bulletin_rate(BODY.replace(old,new), '600800', '2009-03-04')
