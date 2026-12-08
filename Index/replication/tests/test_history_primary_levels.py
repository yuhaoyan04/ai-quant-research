from index_build.history_primary_levels import explicit_reference_levels, source_levels_at_tick


def test_direct_reference_statement_does_not_require_a_copula_or_a_vendor_match():
    a=explicit_reference_levels('当日公司股票除权参考价2.93元、不设涨跌幅限制。')
    assert len(a)==1 and a[0]['explicit_reference']==2.93 and a[0]['unconditional_scalar_statement']
    assert explicit_reference_levels('除权参考价格为人民币2.93元。')[0]['explicit_reference']==2.93
    assert not explicit_reference_levels('不计算除权参考价，不设涨跌幅限制。交易价格2.93元。')
    assert not explicit_reference_levels('股改对价每10股获赠2.93股。')


def test_illustrative_price_and_price_range_remain_unadmitted_candidates():
    for text in ['假设除权参考价为2.93元。','开盘参考价2.93元至3.1元。']:
        r=explicit_reference_levels(text)
        assert r and not r[0]['unconditional_scalar_statement'] and not r[0]['automatic_reference_admission']


def test_dividend_reference_copula_colon_and_source_only_tick_rounding():
    rows=explicit_reference_levels('除息参考价为：2.984元。开盘参考价2.98元。')
    assert len(rows)==2 and source_levels_at_tick(rows)==['2.98']
    assert source_levels_at_tick(explicit_reference_levels('除权参考价2.985元。除权参考价2.98元。'))==['2.98','2.99']
    assert source_levels_at_tick(explicit_reference_levels('预计除权参考价2.98元。'))==[]
