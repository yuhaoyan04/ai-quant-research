import pytest
from index_build.history_reference_corrections import reference_price_correction


def fixture():
    header='证券代码：000156\n示例传媒股份有限公司\n公告编号：2012-092\n股票恢复上市公告书\n'
    before='公司股票恢复上市首日即时行情显示的前收盘价为公司停牌前一日的收盘价，即1.25元/股。'
    after='公司股票恢复上市首日即时行情显示的前收盘价为公司本次发行的价格，即2元/股。'
    memo=('证券代码：000156\n示例传媒股份有限公司\n公告编号：2012-097\n更正公告\n'
        '2012年10月12日，公司在指定媒体刊登了《股票恢复上市公告书》（公告编号：2012-092）。'
        '原文：“'+before+'”。更正后：“'+after+'”。其他内容不变。')
    return header+before,memo


def test_exact_issuer_notice_and_before_after_clause_control_a_source_correction():
    result=reference_price_correction(*fixture(),'sz.000156')
    assert result['old_reference_tick']=='1.25' and result['corrected_reference_tick']=='2.00'
    assert result['original_publication_date']=='2012-10-12' and result['original_statement_retained']
    assert not result['native_price_used_to_select_correction']


@pytest.mark.parametrize('old,new',[
    ('公告编号：2012-092','公告编号：2012-099'),
    ('示例传媒股份有限公司','示例传媒集团股份有限公司'),
    ('证券代码：000156','证券代码：000157'),
    ('即1.25元/股','即1.26元/股'),
    ('其他内容不变','其他内容待核'),
    ('更正后：','可能更正为：'),
])
def test_fuzzy_identity_uncited_original_wrong_literal_or_incomplete_replacement_never_supersedes(old,new):
    original,memo=fixture()
    with pytest.raises(ValueError):reference_price_correction(original,memo.replace(old,new),'sz.000156')
