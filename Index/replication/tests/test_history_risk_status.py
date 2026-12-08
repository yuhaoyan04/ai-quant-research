from index_build.history_risk_status import risk_status_events,latest_contemporaneous_states


def test_suspension_day_is_not_warning_effective_day():
    t='公司股票于2024年4月29日停牌一天。公司股票自2024年4月30日起被实施其他风险警示。'
    assert [(r['effective_date'],r['is_st']) for r in risk_status_events(t)]==[('2024-04-30',1)]


def test_removing_delisting_warning_while_retaining_st_is_not_normal_status():
    t='公司股票自2024年5月6日起撤销退市风险警示，继续实施其他风险警示。'
    assert risk_status_events(t)[0]['is_st']==1


def test_last_pre_effective_announcement_supersedes_prior_plan_without_using_native_status():
    events=[dict(notice_date='2020-12-09',is_st=1),dict(notice_date='2020-12-15',is_st=0)]
    assert latest_contemporaneous_states(events,'2020-12-16')==({0},'2020-12-15')
    assert latest_contemporaneous_states(events,'2020-12-10')==({1},'2020-12-09')
    events.append(dict(notice_date='2020-12-15',is_st=1))
    assert latest_contemporaneous_states(events,'2020-12-16')[0]=={0,1}


def test_full_withdrawal_and_effective_name_are_preserved():
    t='公司股票自2024年6月3日起撤销其他风险警示，股票简称由“ST测试”变更为“测试”。'
    assert risk_status_events(t)[0]['is_st']==0


def test_standalone_effective_date_label_and_quoted_warning_are_parsed():
    assert risk_status_events('实施退市风险警示的起始日：2024年5月6日。')[0]['is_st']==1
    t='公司股票自2024年5月6日起实行“退市风险警示”特别处理。三、争取撤销退市风险警示的措施。'
    assert risk_status_events(t)[0]['is_st']==1


def test_date_only_withdrawal_cell_does_not_absorb_next_section_history():
    t='撤销其他风险警示起始日：2024年7月10日第二节撤销其他风险警示的适用情形（一）公司被实施其他风险警示的情况。'
    assert risk_status_events(t)[0]['is_st']==0


def test_partial_date_inherits_explicit_year_and_legacy_special_treatment():
    t='公司股票于2007年7月2日停牌一天，从7月3日开始实施其他特别处理，公司股票简称改为“ST东北高”。'
    assert [(r['effective_date'],r['is_st']) for r in risk_status_events(t)]==[('2007-07-03',1)]


def test_delisting_period_is_separate_from_normal_withdrawal():
    t='公司股票自2022年6月8日起进入退市整理期交易。'
    r=risk_status_events(t)[0]
    assert r['is_st']==0 and r['listing_state']=='DELISTING_PERIOD'


def test_parenthesized_resumption_time_uses_explicit_action_after_parenthesis():
    t='公司股票自复牌之日（复牌时间：2021年4月26日开市）起，深圳证券交易所将对公司股票交易实施其他风险警示。'
    assert risk_status_events(t)[0]['is_st']==1


def test_multiple_stock_codes_on_first_page_and_legacy_name_date_are_supported():
    t='公司的股票简称自2010年5月28日起由“ST东航”变更为“东方航空”，股票代码600115不变。'
    assert risk_status_events(t)[0]['is_st']==0


def test_risk_date_label_does_not_absorb_following_suspension_field():
    t='实施退市风险警示的起始日：2013年5月2日（星期四）（五）停牌日：2013年4月26日公司股票停牌一天。'
    assert [(r['effective_date'],r['is_st']) for r in risk_status_events(t)]==[('2013-05-02',1)]


def test_terminal_delisting_date_cannot_be_misreported_as_a_normal_stock():
    t='公司股票终止上市暨摘牌，摘牌日期为2023年7月25日。'
    r=risk_status_events(t)[0]
    assert r['effective_date']=='2023-07-25' and r['listing_state']=='DELISTED'


def test_simple_name_change_after_effective_date_needs_no_added_names_field():
    t='公司股票于2012年8月28日简称由“ST天宏”变更为“新疆天宏”，股票代码不变。'
    assert risk_status_events(t)[0]['is_st']==0


def test_financial_asof_and_possible_warning_publication_are_not_effective_events():
    assert risk_status_events('公司截至2025年12月31日的财务报告内部控制被出具否定意见，触及规则，公司股票被实施退市风险警示。')==[]
    assert risk_status_events('公司于2025年8月29日在交易所网站披露了《公司股票可能被实施退市风险警示的风险提示公告》。')==[]
    assert risk_status_events('公司股票自2026年5月6日起可能被终止上市。')==[]


def test_short_effective_date_uses_dated_publication_not_forward_financial_forecast_year():
    t='公司承诺2010年、2011年净利润不低于目标。经批准公司股票将于8月25日继续停牌一天，8月26日恢复交易。'
    t='关于撤销其他特别处理的公告。本公司保证。'+t
    assert any(r['effective_date']=='2010-08-26' and r['is_st']==0 for r in risk_status_events(t,'2010-08-25'))


def test_omitted_ri_character_still_requires_explicit_effective_action():
    t='公司股票2013年1月25起恢复正常交易。公司股票简称由“ST佳电”变更为“佳电股份”。'
    t='关于撤销其他风险警示的公告。本公司保证。'+t
    assert risk_status_events(t,'2013-01-24')[0]['effective_date']=='2013-01-25'


def test_invalid_printed_calendar_dates_are_not_silently_mapped_to_valid_dates():
    t='公司股票于2024年13月40日实施退市风险警示。公司股票自2024年5月6日起实施其他风险警示。'
    assert [r['effective_date'] for r in risk_status_events(t,'2024-05-04')]==['2024-05-06']


def test_actual_warning_is_not_discarded_by_a_later_conditional_risk_disclaimer():
    t='公司股票从2011年2月23日开始实施退市风险警示，公司简称改为“*ST盛工”，如果公司继续亏损将面临退市风险。'
    assert risk_status_events(t,'2011-02-22')[0]['is_st']==1


def test_pending_warning_at_resumption_is_not_assigned_to_earlier_halt_date():
    t='公司股票自2007年4月30起暂停交易，待公司股票恢复上市首日，公司股票将实施退市风险警示。'
    assert risk_status_events(t,'2007-04-27')==[]


def test_a_later_suspension_clause_does_not_cancel_an_explicit_risk_start():
    t='公司股票自2007年5月8日被实行退市风险警示的特别处理。公司股票将于2007年4月30停牌一天。'
    assert risk_status_events(t,'2007-04-30')[0]['effective_date']=='2007-05-08'


def test_explicit_retained_st_supersedes_generic_same_notice_resumption_heading():
    t='关于撤销退市风险警示的公告。本公司保证。公司股票自2025年6月4日起复牌。公司股票自2025年6月4日起撤销退市风险警示，并继续实施其他风险警示，股票简称变更为“ST中利”。'
    events=risk_status_events(t,'2025-06-03')
    controlling=[e for e in events if e['controlling_for_document_day']]
    assert controlling and {e['is_st'] for e in controlling}=={1}
    assert any(not e['controlling_for_document_day'] for e in events)


def test_partial_withdrawal_date_cell_explicitly_retains_other_warning():
    t='撤销退市风险警示及部分其他风险警示并继续被实施其他风险警示起始日：2025年6月4日。'
    assert {e['is_st'] for e in risk_status_events(t,'2025-06-03')}=={1}


def test_pre_date_conditional_plan_is_not_an_actual_warning_event():
    t='若公司仍未完成整改，公司股票自2016年9月13日起实施其他风险警示。'
    assert risk_status_events(t,'2016-08-26')==[]
    t+='公司未提交整改报告。本所决定公司股票自2016年9月13日起实施其他风险警示。'
    assert [e['effective_date'] for e in risk_status_events(t,'2016-09-09')]==['2016-09-13']


def test_pdf_page_footer_inside_date_is_not_a_literal_invalid_month():
    t='公司股票自2008年5\n                    1\n\f月9日起撤销退市风险警示特别处理。'
    assert [e['effective_date'] for e in risk_status_events(t,'2008-05-08')]==['2008-05-09']
    assert risk_status_events('公司股票自2008年51月9日起撤销退市风险警示特别处理。','2008-05-08')==[]


def test_ruxia_table_intro_and_unchanged_code_are_not_conditional_words():
    t='公司股票的具体情况如下:股票代码仍为000155,实施其他风险警示的起始日:2015年4月2日。'
    assert [e['effective_date'] for e in risk_status_events(t,'2015-04-01')]==['2015-04-02']


def test_partial_withdrawal_and_new_st_name_in_following_sentence_are_consistent():
    t='撤销退市风险警示并继续实施其他风险警示起始日:2024年5月9日。公司股票自2024年5月9日开市起撤销退市风险警示。股票简称由“*ST西钢”变更为“ST西钢”。'
    assert {e['is_st'] for e in risk_status_events(t,'2024-05-08') if e['controlling_for_document_day']}=={1}
    t='公司股票于2008年6月2日起撤消股票交易退市风险警示处理，公司股票简称变为“ST迪康”。'
    assert risk_status_events(t,'2008-05-30')[0]['is_st']==1


def test_new_other_warning_in_date_label_is_not_a_full_withdrawal():
    t='撤销退市风险警示及实施其他风险警示的起始日:2020年5月11日。'
    assert risk_status_events(t,'2020-05-08')[0]['is_st']==1


def test_date_of_publication_or_starting_halt_is_not_the_actual_warning_date():
    assert risk_status_events('本公司定于2009年3月12日在报纸上刊登年度报告，由于连续亏损公司股票将被实行退市风险警示。','2009-03-12')==[]
    assert risk_status_events('公司股票自2015年1月21日开始停牌，自复牌之日起实行风险警示。','2015-01-20')==[]


def test_retained_financial_warning_and_alternative_name_markers_are_recognized():
    t='公司股票自2022年12月28日起撤销叠加退市风险警示，但公司将继续被实施财务类退市风险警示。股票简称仍为“*ST海伦”。'
    assert risk_status_events(t,'2022-12-27')[0]['is_st']==1
    t='公司股票于2008年1月28日起实行退市风险警示，股票简称变更为“★ST长运”。'
    assert risk_status_events(t,'2008-01-25')[0]['is_st']==1
    t='公司股票于2006年3月20日恢复交易。公司股票简称将由G*ST环球变更为GST环球；股票代码不变。'
    assert risk_status_events(t,'2006-03-17')[0]['is_st']==1


def test_heading_that_withdraws_existing_other_treatment_is_not_a_new_implementation():
    t='关于撤销公司股票实行其他特别处理的公告。本公司保证。公司股票于2012年4月9日恢复交易。'
    assert risk_status_events(t,'2012-04-06')[0]['is_st']==0


def test_warning_of_delisting_risk_is_not_a_completed_delisting():
    t='公司股票自2006年3月1日起实行“警示存在终止上市风险的特别处理”。股票简称变更为“*ST烟发”。'
    r=risk_status_events(t,'2006-02-28')[0]
    assert r['is_st']==1 and r['listing_state'] is None


def test_unchanged_quoted_security_code_cannot_be_read_as_a_new_normal_stock_name():
    t='公司股票自2024年5月6日起实施其他风险警示，股票简称由“测试”变更为“ST测试”，股票代码仍为“600001”。'
    assert risk_status_events(t,'2024-05-05')[0]['is_st']==1


def test_bond_name_in_joint_stock_bond_notice_cannot_override_stock_warning():
    t='公司股票自2013年2月1日起实施其他风险警示，股票简称由“超日太阳”变更为“ST超日”；本公司债券简称不变，仍为“11超日债”。'
    assert {e['is_st'] for e in risk_status_events(t,'2013-01-31')}=={1}


def test_partial_withdrawal_heading_and_explicit_retention_are_not_normal_status():
    t='关于公司股票交易撤销退市风险警示，实行其他特别处理的公告。本公司保证。公司股票于2008年5月20日恢复交易。'
    assert risk_status_events(t,'2008-05-19')[0]['is_st']==1
    t='关于撤销退市风险警示的公告。本公司保证。公司股票交易撤销退市风险警示处理，仍需实施其他特别处理。公司股票于2008年7月18日恢复交易。'
    assert risk_status_events(t,'2008-07-17')[0]['is_st']==1


def test_current_notice_retention_resolves_removing_only_one_warning_category():
    t='关于撤销公司股票交易退市风险警示的公告。本公司保证。公司股票交易仍被予以其他特别处理。公司股票自2007年5月28日起撤销退市风险警示特别处理。'
    assert risk_status_events(t,'2007-05-25')[0]['is_st']==1
    t='关于撤销公司股票交易其他风险警示的公告。本公司保证。公司股票自2018年1月26日起撤销其他风险警示。本次股票交易撤销其他风险警示后，公司股票简称仍为“*ST云网”。'
    assert risk_status_events(t,'2018-01-25')[0]['is_st']==1


def test_stock_subject_can_span_two_distinct_dates_in_one_suspension_sentence():
    t='本公司股票于2006年4月29日非交易日的下一交易日2006年5月8日停牌一天，自2006年5月9日开始被实行退市风险警示的特别处理。'
    assert [e['effective_date'] for e in risk_status_events(t,'2006-04-28')]==['2006-05-09']


def test_legacy_opening_phrase_and_warning_definition_are_supported():
    t='关于股票实施退市风险警示的公告。本公司保证。公司股票于2010年3月22日停牌一天，自2010年3月23日开盘起复牌；复牌之日起公司股票被实施退市风险警示。'
    assert risk_status_events(t,'2010-03-22')[0]['effective_date']=='2010-03-23'
    t='公司股票自2006年3月1日起实行“警示存在终止上市风险的特别处理”。'
    r=risk_status_events(t,'2006-02-28')[0]
    assert r['is_st']==1 and r['listing_state'] is None
    t='公司股票自2024年5月6日起实施其他风险警示，股票代码仍为“600001”。'
    assert risk_status_events(t,'2024-05-05')[0]['is_st']==1
def test_broad_start_date_heading_does_not_turn_literal_halt_into_ST_start():
    from index_build.history_risk_status import risk_status_events
    text='证券代码：000498。关于实施退市风险警示的公告。本公司保证真实。实行退市风险警示的起始日：2007年4月19日停牌一天，自2007年4月20日起实行退市风险警示。'
    dates={r['effective_date'] for r in risk_status_events(text,'2007-04-19')}
    assert '2007-04-19' not in dates and '2007-04-20' in dates


def test_continuation_observes_existing_ST_without_inventing_transition():
    from index_build.history_risk_status import continuing_status_observation
    p=continuing_status_observation('证券代码：600225 证券简称：*ST松江\f正文','关于公司股票继续被实施退市风险警示的公告','2021-04-27')
    assert p['is_st']==1 and not p['new_effective_event_inferred']
    assert continuing_status_observation('证券代码：600225 证券简称：天津松江','关于公司股票继续被实施退市风险警示的公告','2021-04-27') is None
    assert continuing_status_observation('证券简称：*ST松江','关于申请撤销风险警示的公告','2021-04-27') is None


def test_forecasts_and_pending_applications_do_not_establish_effective_dates():
    from index_build.history_risk_status import non_effective_status_notice as classify
    assert classify('2011年度业绩预亏及将被实行退市风险警示处理的公告','公司股票在年报披露后将被实行退市风险警示。')=='FORECAST_WITHOUT_EFFECTIVE_TRANSITION'
    assert classify('业绩预亏及实施风险警示公告','公司股票自2024年4月30日起被实施风险警示。') is None
    assert classify('关于撤销股票交易其他特别处理的公告','此申请尚需获得深圳证券交易所的核准。')=='REQUEST_PENDING_EXCHANGE_APPROVAL_NOT_EFFECTIVE'
    assert classify('补充公告','现就原公告补充公告如下：存在暂停上市风险，其他内容不变。特此公告。2024年5月1日')=='DISCLOSURE_SUPPLEMENT_WITHOUT_NEW_EFFECTIVE_DATE'
    assert classify('更正公告','现更正为：2024年5月1日实施风险警示。其他内容不变。') is None
    assert classify('实施风险警示公告','待公司股票恢复上市首日，公司股票将实施退市风险警示。')=='IMPLEMENTATION_CONDITIONAL_ON_FUTURE_RESUMPTION_DATE_NOT_DECLARED'


def test_date_can_precede_explicit_stock_subject_after_a_comma():
    from index_build.history_risk_status import risk_status_events
    r=risk_status_events('证券代码：600319。2016年3月29日，公司股票被实施退市风险警示，股票简称变为“*ST亚星”。','2016-03-30')
    assert any(p['effective_date']=='2016-03-29' and p['is_st']==1 for p in r)


def test_same_notice_operating_clause_and_normal_name_resolve_only_ambiguous_table_label():
    t=('关于撤销退市风险警示及其他风险警示的公告。本公司保证。'
       '撤销退市风险警示及其他风险警示起始日：2015年2月10日。股票简称由“*ST测试”变更为“测试”。'
       '一、股票种类与简称及股票代码等基本信息，股票为人民币普通股，股票代码不变。'
       '撤销退市风险警示及实施其他风险警示的起始日：2015年2月10日。'
       '公司股票于2015年2月9日继续停牌一天，2月10日开市起撤销退市风险警示及其他风险警示。')
    events=risk_status_events(t,'2015-02-09')
    assert {r['is_st'] for r in events if r['controlling_for_document_day']}=={0}
    assert any(r.get('source_internal_table_label_superseded') for r in events)
    events=risk_status_events(t+'公司股票自2015年2月10日起继续实施其他风险警示。','2015-02-09')
    assert {r['is_st'] for r in events if r['controlling_for_document_day']}=={0,1}


def test_added_warning_can_observe_existing_unchanged_ST_but_not_a_new_transition():
    from index_build.history_risk_status import continuing_status_observation as observe
    text='证券简称：测试。公司股票被叠加实施其他风险警示，本次叠加后公司股票简称仍为“ST测试”，本次公司股票不停牌。'
    r=observe(text,'关于股票被叠加实施其他风险警示的公告','2024-08-15')
    assert r['is_st']==1 and not r['new_effective_event_inferred']
    assert observe(text.replace('仍为','变更为'),'关于股票被叠加实施其他风险警示的公告','2024-08-15') is None


def test_non_transition_letters_and_corrections_cannot_cancel_or_date_a_warning():
    from index_build.history_risk_status import non_effective_status_notice as classify
    assert classify('影响消除的公告','公司股票不会因该行政处罚被实施退市风险警示及暂停上市。')=='EXPLICIT_NO_NEW_WARNING_IMPLEMENTATION'
    assert classify('监管工作函的公告','公司应当做好公司股票实施退市风险警示有关工作。')=='REGULATORY_WORK_REQUEST_WITHOUT_EFFECTIVE_DATE'
    assert classify('更正公告','现更正为：2023年度净资产为负值。特此公告。')=='DISCLOSURE_CORRECTION_WITHOUT_NEW_EFFECTIVE_DATE'
    assert classify('更正公告','现更正为：公司股票自2024年5月6日起实施其他风险警示。特此公告。') is None
