from index_build.history_pricing_clauses import published_reference_clauses


def test_pricing_formula_is_separate_from_actual_dividend_and_keeps_all_share_terms():
    text='每10股派1元。除权除息参考价=(前收盘价-0.0999934)÷(1+0.2+0.1)。'
    r=published_reference_clauses(text)
    assert len(r)==1 and r[0]['cash']==.0999934 and r[0]['bonus']==.3
    assert published_reference_clauses('除权除息参考价=(前收盘价-0.2)/(1+39.83%)。')[0]['bonus']==.3983


def test_do_not_extract_half_a_denominator_or_rights_formula():
    for text in ['除权参考价=(前收盘价-0.1)/(1+未知股数)。','除权参考价=(前收盘价-0.1+配股款)/(1+0.2)。',
        '假设除权参考价=(前收盘价-0.1)/(1+0.2)。','现金红利=(前收盘价-0.1)/(1+0.2)。']:
        assert not published_reference_clauses(text)


def test_pdf_footer_cannot_be_a_denominator_before_next_page_continuation():
    text='除权除息参考价=(前收盘价-0.2921425)/\n  5\n\f(1+0.2921425)。'
    rows=published_reference_clauses(text)
    assert len(rows)==1 and rows[0]['bonus']==.2921425
    assert not published_reference_clauses('除权参考价=(前收盘价-0.2)/5(1+0.2)。')
    assert not published_reference_clauses('除权参考价=(前收盘价-0.2)/\n5\n\f待披露分母。')


def test_a_split_chinese_price_word_can_cross_a_page_but_arithmetic_cannot():
    rows=published_reference_clauses('本次除权除息价格=股权登记日收\n 4\n\f盘价-0.2348967元/股。')
    assert len(rows)==1 and rows[0]['cash_exact_decimal']=='0.2348967'
    assert not published_reference_clauses('除权参考价=(前收盘价-0.2元)\n4\n\f/未知分母。')


def test_numeric_share_units_and_next_section_do_not_truncate_a_formula():
    a=published_reference_clauses('除权除息参考价=(股权登记日收盘价-0.3982140元/股)/(1+0.3982140股)。')
    assert len(a)==1 and a[0]['cash']==.398214 and a[0]['bonus']==.398214
    a=published_reference_clauses('本除权(息)参考价格=前一交易日收盘价-0.42元三、相关日期')
    assert len(a)==1 and a[0]['cash']==.42 and a[0]['bonus']==0
    assert published_reference_clauses('除权参考价格=(前收盘价格-3.1749)元/股三、相关日期')[0]['cash']==3.1749


def test_circled_formula_variable_numbers_must_not_become_numeric_allocations():
    text='除权除息参考价=(股权登记日收盘价-①)/(1+②)=(股权登记日收盘价-0.0490844元/股)/(1+0.3926756)。'
    a=published_reference_clauses(text)
    assert len(a)==1 and a[0]['cash']==.0490844 and a[0]['bonus']==.3926756
    assert not published_reference_clauses('除权参考价=(前收盘价-①)/(1+②)。')


def test_cash_only_expansion_rejects_wrong_units_and_truncated_non_numeric_denominators():
    for text in ['除权参考价=(前收盘价-0.2元)/(1+待公布比例)。','除权参考价=(前收盘价-0.2元)+配股认购款。',
        '除权参考价=(前收盘价-0.2元)再除以股数。','除权参考价=前收盘价-0.2万元。','除权参考价=前收盘价-0.2股。']:
        assert not published_reference_clauses(text)
    assert not published_reference_clauses('除权参考价=(前收盘价-0.2元)\f/1.4。')


def test_long_symbolic_middle_equality_keeps_reference_scope_within_sentence():
    text='除权除息参考价格=（股权登记日股票收盘价-按公司总股本折算每股现金红利）÷（1+按公司总股本折算的每股转增股数）'
    text+='按照已回购股份总额与剩余参与股本折算的同一等式继续展开如下='*3
    text+='（股权登记日股票收盘价-0.0990308元）÷（1+0.2970926）。'
    r=published_reference_clauses(text)
    assert len(r)==1 and r[0]['cash']==.0990308 and r[0]['bonus']==.2970926
    assert not published_reference_clauses('除权参考价另行披露。现金红利=(前收盘价-0.1)/(1+0.2)。')


def test_currency_cdr_units_and_non_arithmetic_precision_annotations():
    cases=[('除权参考价=前收盘价-人民币0.4736483元/股。',.4736483,0),
           ('除权参考价=前收盘价-1.116元/份。',1.116,0),
           ('除权参考价=登记日收盘价-2.5603368/股。',2.5603368,0),
           ('除权参考价=登记日收盘价﹣1.1672886元/股（按总股本折算每股现金分红金额，不四舍五入）。',1.1672886,0),
           ('除权参考价=（前收盘价‒0.1485927元）÷（1+0.3962473）。',.1485927,.3962473),
           ('除权参考价=（登记日收盘价-0.2847580元/股）（保留七位小数，不四舍五入）÷（1+0.2847579）。',.284758,.2847579)]
    for text,cash,bonus in cases:
        r=published_reference_clauses(text)
        assert len(r)==1 and r[0]['cash']==cash and r[0]['bonus']==bonus
    assert not published_reference_clauses('除权参考价=（前收盘价-0.2元）（另加配股款）÷（1+0.2）。')


def test_zero_new_money_is_literal_and_named_cash_parameter_is_explicit():
    a=published_reference_clauses('除权参考价格=[（前收盘价格-0.14941）+（0×0.2）]÷（1+0.19921）元/股。')
    assert len(a)==1 and a[0]['cash']==.14941 and a[0]['bonus']==.19921
    assert not published_reference_clauses('除权参考价格=[（前收盘价格-0.14941）+（3×0.2）]÷（1+0.19921）元/股。')
    a=published_reference_clauses('除权参考价=登记日收盘价-按总股本折算每股现金红利（0.7832210元/股）。')
    assert len(a)==1 and a[0]['cash']==.783221 and a[0]['bonus']==0
    a=published_reference_clauses('除权参考价=(前收盘价格-3.1749)元/股\f三、相关日期')
    assert len(a)==1 and a[0]['cash']==3.1749


def test_complete_denominator_cannot_hide_following_arithmetic_or_wrong_units():
    for text in ['除权参考价=(前收盘价-0.2)/(1+0.4)*2。',
                 '除权参考价=(前收盘价-0.2)/1.4×2。',
                 '除权参考价=(前收盘价-0.2)/(1+0.4)+配股款。',
                 '除权参考价=(前收盘价-0.2)/1.4万元。']:
        assert not published_reference_clauses(text)


def test_square_denominator_and_literal_non_arithmetic_parameter_annotations():
    formula='除权参考价=[前收盘价-0.295952元/股（按公司总股本折算的每股现金红利）]÷[1+0.493253（按公司总股本折算的每股转增股数）]股。'
    result=published_reference_clauses(formula)
    assert len(result)==1 and result[0]['cash_exact_decimal']=='0.295952' and result[0]['bonus_exact_decimal']=='0.493253'
    assert published_reference_clauses('除权参考价=（前收盘价）÷[1+0.689907（按公司总股本折算的每股转增股数）]股。')[0]['bonus']==.689907
    assert not published_reference_clauses(formula.replace('每股转增股数','每股转增股数另加配股款'))
    assert not published_reference_clauses(formula.replace(']股。',']股×2。'))
def test_cash_reference_uses_post_issue_denominator_and_keeps_exact_and_displayed_values():
    from decimal import Decimal, ROUND_HALF_UP
    from index_build.history_pricing_clauses import published_reference_clauses
    text='按照本公司此次现金股利14,898,457.20元除以非公开发行后总股本116,323,048股（14,898,457.20元÷116,323,048=0.128元）计算此次除息参考价。'
    clauses=published_reference_clauses(text)
    assert len(clauses)==2
    assert {c['cash_exact_decimal'] for c in clauses}=={'0.128',str(Decimal('14898457.20')/Decimal('116323048'))}
    assert {((Decimal('18.80')-Decimal(c['cash_exact_decimal']))/(1+Decimal(c['bonus_exact_decimal']))).quantize(Decimal('.01'),rounding=ROUND_HALF_UP) for c in clauses}=={Decimal('18.67')}
    assert not published_reference_clauses(text.replace('=0.128元','=0.135元'))
    assert not published_reference_clauses(text.replace('元÷116,323,048','元÷99,323,048'))
