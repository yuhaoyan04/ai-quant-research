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
    assert source_levels_at_tick(explicit_reference_levels('如果批准，除权参考价将调整为2.98元。'))==[]
    assert source_levels_at_tick(explicit_reference_levels('上次除权参考价为2.98元。'))==[]
    assert source_levels_at_tick(explicit_reference_levels('根据已实施方案，除权参考价将调整为2.98元。'))==['2.98']


def test_dated_resumption_reference_after_symbolic_formula_has_literal_date():
    text='故公司股权登记日次一交易日（2025年12月29日）的股票开盘参考价将按照公司调整后的除权参考价格的计算公式进行除权调整，调整为6.22元/股。'
    r=explicit_reference_levels(text)
    assert len(r)==1 and r[0]['source_explicit_effective_date']=='2025-12-29'
    assert source_levels_at_tick(r)==['6.22']
    assert source_levels_at_tick(explicit_reference_levels('如果方案批准，'+text))==[]
    assert not explicit_reference_levels(text.replace('12月29日','13月29日'))


def test_exchange_displayed_resumption_previous_quote_is_not_the_old_historical_close():
    text='公司股票恢复上市首日即时行情显示的前收盘价为为公司本次发行价格，即8.58元/股。'
    assert source_levels_at_tick(explicit_reference_levels(text))==['8.58']
    assert source_levels_at_tick(explicit_reference_levels('开盘参考价（即时行情显示的前收盘价）为1.22元/股。'))==['1.22']
    assert not explicit_reference_levels('公司暂停上市前一日收盘价为1.91元/股。')
    assert source_levels_at_tick(explicit_reference_levels('假设'+text))==[]
    assert source_levels_at_tick(explicit_reference_levels('本日公司股票交易开盘参考价为每股11.73元。'))==['11.73']


def test_price_limit_reference_and_explicitly_dated_reduction_keep_their_roles():
    assert source_levels_at_tick(explicit_reference_levels('根据交易所公告，复牌当日计算涨跌幅限制的基准为7.95元。'))==['7.95']
    rows=explicit_reference_levels('公司股票于2014年6月27日作除权处理，除权后参考价为：16.75元/股。')
    assert len(rows)==1 and rows[0]['source_explicit_effective_date']=='2014-06-27'
