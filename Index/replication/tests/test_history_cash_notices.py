from index_build.history_cash_notices import ordinary_cash_implementation as parse


def test_shanghai_cash_only_plan_maps_registration_ex_and_payment_separately():
    t=('差异化分红送转：否。二、分配方案：分派对象为登记在册的本公司全体股东。'
       '3.分配方案：每股派发现金红利0.04元（含税），共计100元。三、相关日期'
       '股份类别 股权登记日 最后交易日 除权（息）日 现金红利发放日 Ａ股 2025/6/18 － 2025/6/19 2025/6/20')
    r=parse(t)
    assert r['cash']=='0.04' and r['stock']=='0' and r['cash_payment_date']=='2025-06-20'
    assert parse(t.replace('差异化分红送转：否','差异化分红送转：是')) is None
    assert parse(t.replace('三、相关日期','每股转增0.2股。三、相关日期')) is None
    assert parse(t.replace('2025/6/18','2025/6/21')) is None
    small=t.replace('股份类别 股权登记日 最后交易日 除权（息）日 现金红利发放日 Ａ股','股权登记日 除权（息）日 现金红利发放日').replace(' － ',' ')
    assert parse(small)['ex_date']=='2025-06-19'


def test_shenzhen_cash_plan_stops_before_withholding_but_checks_entire_scheme():
    t=('二、权益分派方案。向全体股东每10股派2.00元人民币现金（含税；扣税后QFII每10股派1.8元）。'
       '三、股权登记日与除权除息日。股权登记日为2025年1月21日；除权除息日为2025年1月22日。'
       '现金红利将于2025年1月23日划入资金账户。')
    r=parse(t)
    assert r['cash']=='0.20' and r['cash_payment_date']=='2025-01-23' and r['share_listing_date'] is None
    assert parse(t.replace('）。三','）；另每10股转增2股。三')) is None
    assert parse(t.replace('现金红利将于2025年1月23日','现金红利以后划付，无明确日期；2025年1月23日')) is None
    assert parse(t.replace('二、权益分派方案','一、权益分派方案').replace('三、股权登记日','二、股权登记日'))['cash']=='0.20'
    assert parse(t.replace('二、权益分派方案','二、本次实施的利润分配方案'))['cash']=='0.20'
    assert parse(t.replace('派2.00元人民币现金','派2.00人民币现金'))['cash']=='0.20'
    assert parse(t.replace('派2.00元人民币现金','派发现金分红2.00元'))['cash']=='0.20'
    assert parse(t.replace('现金红利将于','红利发放日：'))['cash_payment_date']=='2025-01-23'
    assert parse(t.replace('现金红利将于','现金分红将于'))['cash_payment_date']=='2025-01-23'


def test_payment_correction_requires_memo_old_identity_and_unchanged_allocation():
    from index_build.history_cash_notices import corrected_cash_payment_versions as select
    common=dict(cash='0.01',stock='0',reserve='0',ex_date='2026-06-25',registration_date='2026-06-24',notice_date='2026-06-17')
    old=dict(common,cash_payment_date='2026-06-26',source_notice_title='年度权益分派实施公告',article_code='old',announcement_no='2026-023')
    new=dict(common,cash_payment_date='2026-06-25',source_notice_title='年度权益分派实施公告(更正后)',article_code='updated',announcement_no='2026-025')
    memo=dict(body='原公告编号2026-023。更正前：现金红利将于2026年6月26日划付。更正后：现金红利将于2026年6月25日划付。',notice_date='2026-06-17',article_code='memo')
    chosen,ledger=select([old,new],[memo])
    assert chosen==[new] and ledger[0]['correction_article']=='memo'
    assert select([old,new],[])[0]==[old,new]
    assert select([old,dict(new,cash='0.02')],[memo])[0]==[old,dict(new,cash='0.02')]
    assert select([old,new],[dict(memo,body=memo['body'].replace('2026-023','2026-999'))])[1]==[]


def test_primary_date_roles_distinguish_registration_ex_payment_credit_and_listing():
    from index_build.history_cash_notices import explicit_distribution_date_roles as dates
    t=('股权登记日：2025年8月20日。除权日：2025年8月21日。现金红利将于2025年8月22日划付。'
       '本次所转股于2025年8月21日直接记入股东证券账户。无限售条件流通股的起始交易日为2025年8月25日。')
    r=dates(t)
    assert r['share_credit_date']=='2025-08-21' and r['share_listing_date']=='2025-08-25' and r['cash_payment_date']=='2025-08-22'
    assert dates(t+'现金红利将于2025年8月23日划付。')['cash_payment_date'] is None
    assert dates('公司公告2025年8月20日。')=={k:None for k in r}


def test_ex_date_aliases_CDR_table_and_shared_ex_payment_date():
    from index_build.history_cash_notices import explicit_distribution_date_roles as dates
    assert dates('股权登记日为2026年6月26日；除息日及现金红利发放日为2026年6月29日。')['cash_payment_date']=='2026-06-29'
    assert dates('除权日（除息日）：2025年5月23日。')['ex_date']=='2025-05-23'
    r=dates('存托凭证登记日 除权（息）日 现金红利发放日 2025/6/12 2025/6/13 2025/6/13')
    assert r['ex_date']=='2025-06-13' and r['registration_date']=='2025-06-12'
    assert dates('除权除息日为2025年6\n 2\n\f月6日。')['ex_date']=='2025-06-06'


def test_current_ex_date_must_be_literal_and_consistent_with_source_registration_and_payment():
    from index_build.history_cash_notices import distribution_calendar_evidence as evidence
    t=('本次股权登记日为2026年4月28日。除权除息日为2025年4月29日。'
       '现金红利将于2026年4月29日划付。自本次权益分派除权除息之日(即2026年4月29日)起调整回购价格。')
    r=evidence(t)
    assert r['fields']['ex_date']=='2026-04-29'
    assert r['ex_dates_outside_current_registration_payment_interval']==['2025-04-29']
    assert evidence(t.split('自本次')[0])['fields']['ex_date'] is None
def test_full_replacement_calendar_controls_and_preserves_old_date_candidates():
    from index_build.history_cash_notices import distribution_calendar_evidence
    text='调整前股权登记日2026年6月1日除权除息日2026年6月2日红利发放日2026年6月2日。'
    text+='调整后的《2025年年度权益分派实施公告》如下：股权登记日2026年6月5日除权除息日2026年6月8日红利发放日2026年6月8日。'
    e=distribution_calendar_evidence(text)
    assert e['fields']['ex_date']=='2026-06-08'
    assert e['source_date_candidates']['ex_date']==['2026-06-02','2026-06-08']
    assert e['superseded_preface_date_candidates']['ex_date']==['2026-06-02']
    assert e['explicit_replacement_implementation_scope_applied']
    assert distribution_calendar_evidence(text.replace('调整后的《2025年年度权益分派实施公告》如下：','其他事项：'))['fields']['ex_date'] is None


def test_listing_and_payment_columns_are_distinct_in_five_column_table():
    from index_build.history_cash_notices import explicit_distribution_date_roles
    s='股份类别股权登记日最后交易日除权（息）日新增无限售条件流通股份上市日现金红利发放日Ａ股2025/6/26－2025/6/272025/6/302025/7/1'
    r=explicit_distribution_date_roles(s)
    assert r['ex_date']=='2025-06-27' and r['share_listing_date']=='2025-06-30' and r['cash_payment_date']=='2025-07-01'


def test_parenthesized_full_ex_dividend_label_is_a_date_role_not_payment():
    from index_build.history_cash_notices import explicit_distribution_date_roles
    result=explicit_distribution_date_roles('股权登记日：2014年6月13日。除权（除息）日：2014年6月16日。现金红利发放日：2014年6月17日。')
    assert result['ex_date']=='2014-06-16' and result['cash_payment_date']=='2014-06-17'


def test_dates_explicitly_shared_by_multiple_distribution_legs_remain_typed():
    from index_build.history_cash_notices import explicit_distribution_date_roles
    result=explicit_distribution_date_roles('以上分红派息股权登记日均为：2010年6月17日。以上分红派息除权除息日均为：2010年6月18日。以上现金红利发放日均为：2010年6月24日。')
    assert result['registration_date']=='2010-06-17' and result['ex_date']=='2010-06-18' and result['cash_payment_date']=='2010-06-24'
