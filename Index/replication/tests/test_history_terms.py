from index_build.history_terms import documented_share_base


def test_disjoint_published_share_classes_explain_a_total_missing_from_literal_text():
    text='公司无限售条件流通股股东持股总量为350,775,500股。有限售条件流通股股东持股总量为240,810股。'
    assert documented_share_base(text,351016310)=='published_share_classes:350775500+240810'
    assert documented_share_base(text,351016311) is None
    assert documented_share_base(text+'有限售条件流通股股东持股总量为1股。',351016310) is None
