import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "enhancement/scripts/audit_reorganization_holder_share_allocations.py"
SPEC = importlib.util.spec_from_file_location("audit_reorganization_holder_share_allocations", SCRIPT)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def test_reorganization_share_partition_and_old_holder_zero_are_separate():
    clauses = [
        "前述转增股票不向原股东进行分配,其中882,970,129股用于引入重整投资人,并由投资人支付现金对价;剩余48,029,871股用于给债权人抵偿债务",
        "共计转增931,000,000股",
        "除权参考价格计算公式:投资人受让的转增股份数为882,970,129股,抵偿公司及子公司债务转增股份数量为48,029,871股,向原股东分配导致流通股增加数为0,不涉及现金红利",
    ]
    result = AUDIT.parse_event(clauses)
    assert result["reported_total_new_shares"] == 931_000_000
    assert result["investor_new_share_allocation"] == 882_970_129
    assert result["creditor_new_share_allocation"] == 48_029_871
    assert result["allocation_status"] == "TOTAL_EQUALS_INVESTOR_PLUS_CREDITOR"
    assert result["old_holder_new_share_status"] == "EXPLICIT_ZERO_NEW_SHARES_TO_OLD_HOLDERS"
    assert result["formula_old_holder_share_increase_zero_separately_stated"]
    assert result["explicit_cash_allocation_terms_present"]
    assert result["formula_cash_dividend_zero_separately_stated"]
    assert result["actual_cash_receipt_verified"] is False


def test_formula_cash_zero_does_not_count_as_cash_allocation_or_receipt():
    result = AUDIT.parse_event([
        "转增股票不向原股东分配,用于清偿债务和引入投资人",
        "除权参考价格计算公式中现金红利为0,向原股东分配导致流通股增加数为0",
    ])
    assert result["formula_cash_dividend_zero_separately_stated"]
    assert not result["explicit_cash_allocation_terms_present"]
    assert result["actual_cash_receipt_verified"] is False
    assert result["old_holder_new_share_status"] == "EXPLICIT_ZERO_NEW_SHARES_TO_OLD_HOLDERS"


def test_ambiguous_allocation_numbers_remain_review_required():
    result = AUDIT.parse_event([
        "转增股票不向原股东分配,其中203,600,000股由投资人受让",
        "共计转增266,992,691股",
        "调整公式中抵偿债务转增股份数为54,865,588股至54,887,343股",
    ])
    assert result["old_holder_new_share_status"] == "EXPLICIT_ZERO_NEW_SHARES_TO_OLD_HOLDERS"
    assert result["allocation_status"] == "AMBIGUOUS_OR_RANGED_ALLOCATION_COUNTS_REVIEW"
    assert result["creditor_new_share_allocation"] is None


def test_full_investor_allocation_uses_explicit_all_clause_and_reported_total():
    result = AUDIT.parse_event([
        "共计转增879,774,351股",
        "前述转增股票不向原股东分配,全部由重整投资人支付现金对价受让",
    ])
    assert result["investor_new_share_allocation"] == 879_774_351
    assert result["creditor_new_share_allocation"] == 0
    assert result["allocation_status"] == "TOTAL_EQUALS_INVESTOR_PLUS_CREDITOR"


def test_parent_distribution_pool_is_not_mistaken_for_old_holder_shares():
    result = AUDIT.parse_event([
        "转增股票中,对应向除控股股东外其他全体股东分配的690,414,276股股票,其中51,416,829股按其他股东各自持有公司股票数量比例分配该等股票,剩余638,997,447股用于引进投资人和以股抵债",
    ])
    assert result["old_holder_new_share_status"] == "EXPLICIT_POSITIVE_OLD_HOLDER_ALLOCATION"
    amounts = {r["shares"] for r in __import__("json").loads(result["old_holder_positive_allocation_json"])}
    assert amounts == {51_416_829}


def test_exclusion_and_positive_old_holder_terms_conflict_until_scoped():
    result = AUDIT.parse_event([
        "前述转增股票不向原股东分配",
        "其中51,416,829股将按其他股东各自持有公司股票数量分配",
    ])
    assert result["old_holder_new_share_status"] == "CONFLICTING_OR_DISTINCT_HOLDER_SCOPE_REVIEW"


def test_investor_suballocation_does_not_claim_all_new_shares():
    result = AUDIT.parse_event([
        "共计转增100股",
        "前述转增股票不向原股东分配,全部由管理人按照计划分配,其中20股全部由重整投资人有条件受让",
    ])
    assert result["investor_new_share_allocation"] == 20
    assert result["investor_new_share_allocation"] != result["reported_total_new_shares"]
    assert result["allocation_status"] != "TOTAL_EQUALS_INVESTOR_PLUS_CREDITOR"
