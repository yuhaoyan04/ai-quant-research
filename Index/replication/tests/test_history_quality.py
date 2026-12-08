import numpy as np
import pandas as pd
import pytest

from index_build.history_quality import parse_bounded_sohu,actual_rights_terms,reference_from_terms,resolve_uniform_sohu_schema


def test_response_schema_resolves_ties_only_with_consistent_distinct_anchors():
    raw=[dict(status=0,hq=[
        ['2022-07-21','5.27','5.27','-1.126','-.06%','5.20','5.30','100','20','.2%'],
        ['2022-07-20','5.34','5.34','2.692','.14%','5.20','5.40','100','20','.2%'],
        ['2022-07-19','100','100.08','.004','.00%','99','101','100','20','.2%']])]
    parsed,proof=resolve_uniform_sohu_schema(raw,'2022-07-01','2022-07-31')
    assert proof['schema']=='legacy_swapped' and proof['resolved']==1
    assert parsed.loc[parsed.trade_date.eq('2022-07-19'),'pre_close'].item()==pytest.approx(100.08)
    assert parsed.loc[parsed.trade_date.eq('2022-07-19'),'source_schema'].item()=='legacy_swapped_response_proved'
    raw[0]['hq']=raw[0]['hq'][1:]
    parsed,proof=resolve_uniform_sohu_schema(raw,'2022-07-01','2022-07-31')
    assert proof['resolved']==0 and parsed.source_schema.eq('ambiguous').any()


def test_response_with_mixed_column_orders_does_not_resolve_ambiguous_rows():
    raw=[dict(status=0,hq=[
        ['2022-07-21','5.27','5.27','-1.126','-.06%','5.20','5.30','100','20','.2%'],
        ['2022-07-20','5.34','5.34','.14','2.692%','5.20','5.40','100','20','.2%'],
        ['2022-07-19','100','100.08','.004','.00%','99','101','100','20','.2%']])]
    parsed,proof=resolve_uniform_sohu_schema(raw,'2022-07-01','2022-07-31')
    assert proof['resolved']==0 and parsed.source_schema.eq('ambiguous').sum()==1


def test_equal_fields_do_not_falsely_contradict_response_column_order():
    raw=[dict(status=0,hq=[
        ['2022-07-21','5.27','5.27','-1.126','-.06%','5.20','5.30','100','20','.2%'],
        ['2022-07-20','5.34','5.34','2.692','.14%','5.20','5.40','100','20','.2%'],
        ['2022-07-19','100','100.08','.004','.00%','99','101','100','20','.2%'],
        ['2022-07-18','5','5','0','0%','4.9','5.1','100','20','.2%']])]
    f,proof=resolve_uniform_sohu_schema(raw,'2022-07-01','2022-07-31')
    assert proof['anchors']==2 and proof['resolved']==1 and f.reference_consistent.all()


def test_reference_is_published_close_minus_change_and_retains_real_open_gap():
    rows=[dict(status=0,hq=[['2022-12-30','5.10','4.89','-.05','-1.01%','4.80','5.20','100','20','.2%']])]
    f=parse_bounded_sohu(rows,'2022-12-01','2022-12-31')
    assert f.reference_consistent.item() and f.pre_close.item()==pytest.approx(4.94)
    assert f.open.item()/f.pre_close.item()-1>0.03
    rows[0]['hq'][0][0]='2025-01-02'
    with pytest.raises(ValueError,match='boundary'):parse_bounded_sohu(rows,'2022-12-01','2022-12-31')


def test_actual_rights_not_nominal_entitlement_and_no_price_gap_calibration():
    f=pd.DataFrame(dict(TOTAL_SHARES_BEFORE=[131326570],ISSUE_NUM=[38785695],TOTAL_SHARES_AFTER=[170112265],ISSUE_PRICE=[45.68],PLACING_RATIO=[3]))
    t=actual_rights_terms(f).iloc[0]
    assert t.actual_ratio==pytest.approx(.29533775990646827) and t.nominal_entitlement==.3
    assert reference_from_terms(103.2,rights=t.actual_ratio,rights_price=45.68)==pytest.approx(90.085406667)
    f.loc[0,'TOTAL_SHARES_AFTER']+=10
    assert np.isnan(actual_rights_terms(f).actual_ratio.item())


def test_legacy_bse_fields_are_resolved_by_price_identity_not_column_suffix():
    rows=[dict(status=0,hq=[['2022-07-21','5.33','5.27','-1.126','-.06%','5.25','5.33','381','20.137','.11%']])]
    f=parse_bounded_sohu(rows,'2022-07-01','2022-07-31')
    assert f.source_schema.item()=='legacy_swapped' and f.reference_consistent.item()
    assert f.pre_close.item()==pytest.approx(5.33) and f.pct_chg.item()==-1.126
    rows[0]['hq'][0][3]='123.4'
    assert not parse_bounded_sohu(rows,'2022-07-01','2022-07-31').reference_consistent.item()
