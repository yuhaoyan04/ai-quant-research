import pytest

from verify_rights_listing_followup import actual_listing


def test_completed_listing_reconciles_to_original_issue_and_plan():
    text = '本次配股新增的股份数量为1,000股，均为无限售条件流通股，相关股份已于2026年9月2日上市流通。'
    result = dict(actual_subscribed_shares=['1000'], trade_date='2026-08-21')
    plan = dict(expected_listing_dates=['2026-09-02'])
    assert actual_listing(text,result,plan,'2026-10-27') == ('2026-09-02', 1000)
    for altered in [text.replace('已于','预计于'),text.replace('1,000','1,100'),text.replace('9月2','9月3'),text+text]:
        with pytest.raises(ValueError):
            actual_listing(altered,result,plan,'2026-10-27')
