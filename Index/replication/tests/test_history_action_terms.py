import pytest

from index_build.history_action_terms import explicit_additive_reference_terms, reform_share_terms, capital_table_terms


def test_additive_reference_denominator_is_read_from_equation_not_fitted():
    a=explicit_additive_reference_terms('除权价=（前收盘价-0.1782000）÷（1+0+0.2970000）。')
    assert len(a)==1 and a[0]['cash']==pytest.approx(.1782) and a[0]['bonus']==pytest.approx(.297)
    assert not explicit_additive_reference_terms('前收盘价-0.17÷(1+未知比例)')


def test_actual_entitlement_is_not_equivalent_nontradable_share_consideration():
    t='流通股股东每持有10股流通股将获得10股的转增股份，对价相当于每10股送3.42股。'
    out=reform_share_terms(t)
    assert len(out)==1 and out[0]['bonus']==1


def test_total_capital_row_requires_labels_and_exact_addition_and_is_not_holder_ratio():
    t='改革前    改革后\n股份总额 705,800,000 100.00% 345,800,000 1,051,600,000 100.00%'
    a=capital_table_terms(t)
    assert len(a)==1 and a[0]['bonus']==pytest.approx(345800000/705800000)
    assert a[0]['is_holder_entitlement'] is False
    assert not capital_table_terms(t.replace('345,800,000','345,800,001'))
