from decimal import Decimal
import pytest
from index_build.history_rights import rights_issue_source_evidence,rights_only_quoted_reference


def test_offered_rights_are_separate_from_realized_reference_ratio():
    s='原股东按照每10股配售4股的比例配售，发行价格为3.36元/股。'
    s+='除权价格依据实际配股比例计算，实际配股比例相当于每10股配售3.722702股。'
    e=rights_issue_source_evidence(s)
    assert e['offered_holder_ratios']==['0.4'] and e['actual_reference_ratios']==['0.3722702']
    assert e['subscription_prices']==['3.36'] and not e['full_physical_account_admission']
    assert not rights_issue_source_evidence('每10股配售4股。')['actual_reference_ratios']
    assert rights_only_quoted_reference('5.23','3.36','0.3722702').quantize(Decimal('.01'))==Decimal('4.72')


def test_listing_forecast_and_credit_are_not_actual_delivery():
    e=rights_issue_source_evidence('股权登记日2026年8月12日。'
        '本公告披露当日（2026年8月21日，R+7日）即为发行成功的除权基准日。'
        '本次配股新增股份预计于2026年9月2日上市。')
    assert e['registration_dates']==['2026-08-12'] and e['ex_dates']==['2026-08-21']
    assert e['expected_listing_dates']==['2026-09-02'] and e['listing_is_expected_not_confirmed']
    assert not e['actual_share_credit_date_certified']
    for values in [('0','3','.4'),('5','nan','.4'),('5','3','-1')]:
        with pytest.raises(ValueError):rights_only_quoted_reference(*values)
