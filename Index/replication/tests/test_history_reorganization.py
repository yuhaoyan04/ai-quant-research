from index_build.history_reorganization import nonordinary_action_evidence as read


def test_explicit_year_end_reference_date_and_resumption_are_not_lost():
    r=read('根据重整计划，前述转增股票不向原股东进行分配。本次重整不涉及现金红利。'
        '股权登记日次一交易日（2026年1月5日）的股票开盘参考价将调整。公司股票将于2026年1月5日（星期一）开市起复牌。')
    assert r['unconditional_reference_or_resumption_dates']==['2026-01-05']
    assert r['explicit_no_cash_dividend_clauses'] and r['original_holder_new_stock_exclusions']
    assert not r['full_physical_account_admission']


def test_condition_does_not_establish_an_actual_reference_adjustment():
    r=read('如果方案实施，股权登记日次一交易日（2026年1月5日）的股票开盘参考价将调整。')
    assert r['unconditional_reference_or_resumption_dates']==[] and r['declared_event_dates'][0]['conditional']


def test_rights_ratio_does_not_mean_free_bonus_or_automatic_subscription():
    r=read('本公司实施配股，向全体股东按照每10股配4股的比例配售A股股份。公司股票于2026年8月21日开市起复牌。')
    assert r['event_type']=='RIGHTS_ISSUE' and r['offered_rights_ratios_per_original_share']==['0.4']
    assert not r['original_holder_new_stock_exclusions'] and not r['explicit_no_cash_dividend_clauses']
