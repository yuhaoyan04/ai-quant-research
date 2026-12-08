from index_build.history_yearbooks import parse_csdc_bonus_table


def test_csdc_bonus_ratio_is_per_ten_missing_dates_remain_missing_and_cash_table_is_excluded():
    text=('4.11a 2006 年沪市上市公司送股一览表\n'
          '600095 哈高科 6.6 2006-7-26 - - 6,580.44\n\f续表\n'
          '600095 哈高科 6.6 2006-7-26 - - 6,580.44\n'
          '4.12a 2006 年其他表\n600095 哈高科 99 2006-7-26 - - 6,580.44\n')
    rows=parse_csdc_bonus_table(text)
    assert len(rows)==2 and rows[0]['bonus_per_share']=='0.66'
    assert rows[0]['ex_date'] is None and rows[0]['share_listing_date'] is None and rows[1]['pdf_page']==2


def test_sse_ex_price_is_not_a_holder_share_ratio_and_other_tables_are_excluded():
    from index_build.history_yearbooks import parse_sse_bonus_reference_table
    row='600095 哈高科 2006.07.26 2006.07.27 2006.07.28 4.86 3.52 0.04\n'
    t='2006 年度上市公司送股\nCode Ex-Price\n'+row
    t+='\f2006年度上市公司配股\nCode Ex-Price\n'+row
    r=parse_sse_bonus_reference_table(t)
    assert len(r)==1 and r[0]['printed_ex_price']=='3.52' and r[0]['pdf_page']==1
    assert r[0]['printed_bonus_ratio_not_holder_entitlement']=='0.04' and not r[0]['actual_holder_shares_inferred']
    r=parse_sse_bonus_reference_table(t.replace('2006.07.27','2006.13.27'))
    assert len(r)==1 and not r[0]['source_dates_valid'] and r[0]['ex_date'] is None


def test_sse_later_book_requires_publication_year_and_bonus_section_and_keeps_suspicious_prices():
    from index_build.history_yearbooks import parse_sse_bonus_reference_table
    text=('上海证券交易所统计年鉴 2008 卷 Listed Companies\n上市公司送股\nBonus Share\nEx-Price\n'
          '600039 四川路桥 2007.01.04 2007.01.05 2007.01.08 4.90 3.74 0.31\n')
    assert parse_sse_bonus_reference_table(text,2007)[0]['printed_ex_price']=='3.74'
    assert not parse_sse_bonus_reference_table(text,2008)
    assert not parse_sse_bonus_reference_table(text.replace('上市公司送股','上市公司配股'),2007)
    # An implausible official cell remains literal and must fail quotation
    # corroboration downstream; the parser must not invent its correction.
    assert parse_sse_bonus_reference_table(text.replace('3.74','0.01'),2007)[0]['printed_ex_price']=='0.01'


def test_sse_status_uses_implementation_column_not_announcement_or_generic_name_date():
    from index_build.history_yearbooks import parse_sse_status_factbook
    text=('2011年取消特别处理的公司\n(一)取消特别处理\n取消特别处理实施起始日 公告日期\n'
          '9 600340 ST国祥 华夏幸福 2011-11-2 2011-11-1\n'
          '(二)撤销退市风险警示仍保留其他风险警示\n10 600001 *ST示例 ST示例 2011-11-3 2011-11-2\n')
    rows=parse_sse_status_factbook(text,2011)
    assert len(rows)==1 and rows[0]['effective_date']=='2011-11-02' and rows[0]['source_announcement_date']=='2011-11-01' and rows[0]['is_st']==0
    assert not parse_sse_status_factbook(text.replace('2011年取消特别处理的公司','2011年简称更改一览表'),2011)
    addition='2017年退市风险警示公司\n实施起始日\n32 600877 中国嘉陵 20170503 *ST嘉陵\n'
    assert parse_sse_status_factbook(addition,2017)[0]['effective_date']=='2017-05-03'
    split_header='2014年实施退市风险警示的公司\n实施 实施退市风险警示后简称\n序号 A股代码 A股简称\n起始日\n4 600075 新疆天业 2014-3-31 *ST新业\n'
    assert parse_sse_status_factbook(split_header,2014)[0]['effective_date']=='2014-03-31'
