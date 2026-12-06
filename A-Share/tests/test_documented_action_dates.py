import pytest

from quant_research.documented_action_dates import (
    consistent_event, date_tokens, labelled_date, shanghai_schedule, shanghai_cash_schedule,
)


def test_payment_is_distinct_from_ex_and_listing():
    text = "股权登记日 除权（息）日 新增无限售条件流通股份上市日 现金红利发放日\nＡ股 2010/6/9 - 2010/6/10 2010/6/11 2010/6/18"
    assert shanghai_schedule(text) == dict(record_date="2010-06-09", ex_date="2010-06-10",
        stock_listing_date="2010-06-11", pay_date="2010-06-18")


def test_concatenated_table_dates_and_financial_numbers():
    assert date_tokens("2019/6/52019/6/62019/6/102019/6/6") == [
        "2019-06-05", "2019-06-06", "2019-06-10", "2019-06-06"]
    assert date_tokens("1,057,2660.21-1,057,2660.14") == []


def test_date_requires_explicit_field_and_cannot_be_assumed_from_ex_date():
    assert labelled_date("现金红利将于2013 年 6 月 21 日划入账户", "现金红利将于") == "2013-06-21"
    with pytest.raises(ValueError):
        labelled_date("除权除息日：2013年6月21日", "现金红利将于")
    with pytest.raises(ValueError):
        labelled_date("现金红利将于2013年6月21日，更正：现金红利将于2013年6月24日", "现金红利将于")


def test_b_share_table_is_not_evidence_for_a_share_dates():
    text = "股权登记日 除权日 新增股份上市日 现金红利发放日\nB股 2019/6/5 - 2019/6/6 2019/6/10 2019/6/6"
    with pytest.raises(ValueError):
        shanghai_schedule(text)


def test_conflicting_a_share_tables_require_review():
    text = "股权登记日 除权日 新增股份上市日 现金红利发放日\nA股 2019/6/5 - 2019/6/6 2019/6/10 2019/6/6\nA股 2019/6/5 - 2019/6/6 2019/6/11 2019/6/6"
    with pytest.raises(ValueError):
        shanghai_schedule(text)


def test_alias_does_not_double_credit_or_round_away_actual_terms():
    old = dict(security_id="sz.300114", ex_date="2021-06-04", record_date="2021-06-03",
               pay_date="2021-06-04", cash_per_share="0.0504002", stock_per_share="0")
    assert consistent_event(old, dict(old, code="sz.302132"))
    with pytest.raises(ValueError, match="cash_per_share"):
        consistent_event(old, dict(old, cash_per_share="0.05"))
    with pytest.raises(ValueError, match="pay_date"):
        consistent_event(old, dict(old, pay_date="2021-06-07"))
    with pytest.raises(ValueError, match="identities"):
        consistent_event(old, dict(old, security_id="other_issuer"))


def test_cash_only_schedule_does_not_fabricate_stock_dates():
    text = "股权登记日 最后交易日 除权（息）日 现金红利发放日\nA股 2022/6/23 - 2022/6/24 2022/6/24"
    assert shanghai_cash_schedule(text) == dict(record_date="2022-06-23", ex_date="2022-06-24", pay_date="2022-06-24")
    with pytest.raises(ValueError):
        shanghai_schedule(text)
