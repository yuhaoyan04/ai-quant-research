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
    assert not published_reference_clauses(text)
    assert not published_reference_clauses('除权参考价=(前收盘价-0.2)/5(1+0.2)。')
