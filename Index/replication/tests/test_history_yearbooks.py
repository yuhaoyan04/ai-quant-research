from index_build.history_yearbooks import parse_csdc_bonus_table


def test_csdc_bonus_ratio_is_per_ten_missing_dates_remain_missing_and_cash_table_is_excluded():
    text=('4.11a 2006 年沪市上市公司送股一览表\n'
          '600095 哈高科 6.6 2006-7-26 - - 6,580.44\n\f续表\n'
          '600095 哈高科 6.6 2006-7-26 - - 6,580.44\n'
          '4.12a 2006 年其他表\n600095 哈高科 99 2006-7-26 - - 6,580.44\n')
    rows=parse_csdc_bonus_table(text)
    assert len(rows)==2 and rows[0]['bonus_per_share']=='0.66'
    assert rows[0]['ex_date'] is None and rows[0]['share_listing_date'] is None and rows[1]['pdf_page']==2
