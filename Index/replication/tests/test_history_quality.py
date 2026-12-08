import numpy as np
import pandas as pd
import pytest

from index_build.history_quality import parse_bounded_sohu,actual_rights_terms,reference_from_terms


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
