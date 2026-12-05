from decimal import Decimal
import pytest
from quant_research.distribution_terms import resolve_terms


def row(cash, kind="cninfo", leg="annual", stock="0"):
    return dict(
        dividCashPsBeforeTax=str(cash),
        dividStocksPs=str(stock),
        dividReserveToStockPs="0",
        source_kind=kind,
        source_path=kind,
        leg_id=leg,
        leg_type=leg,
    )


def test_annual_and_special_are_distinct_legs_and_vendor_subtotals_are_not_revisions():
    rows = [
        row("0.8"),
        row("0.5", leg="special"),
        row("0.8", "baostock"),
        row("1.3", "eastmoney"),
    ]
    assert resolve_terms(rows, []) == (Decimal("1.3"), Decimal(0))
    assert resolve_terms(rows + [rows[0]], []) == (Decimal("1.3"), Decimal(0))


def test_separate_independent_components_can_corroborate_total_without_double_credit():
    rows = [
        row("0.286"),
        row("0.091", leg="quarter"),
        row("0.286", "baostock"),
        row("0.091", "baostock"),
    ]
    assert resolve_terms(rows, []) == (Decimal("0.377"), Decimal(0))


def test_bonus_and_special_cash_sum_components_on_the_same_original_share_base():
    rows = [
        row("0.5", stock="0.3"),
        row("0.16", leg="special"),
        row("0.66", "baostock", stock="0.3"),
    ]
    assert resolve_terms(rows, []) == (Decimal("0.66"), Decimal("0.3"))


def test_conflicting_versions_of_the_same_leg_are_never_summed():
    with pytest.raises(ValueError, match="revisions"):
        resolve_terms([row("0.11"), row("0.11038")], [])


def test_one_partial_vendor_record_cannot_prove_two_identical_legs():
    with pytest.raises(ValueError, match="independent_complete"):
        resolve_terms(
            [row("0.5"), row("0.5", leg="special"), row("0.5", "baostock")], []
        )


def test_unexplained_vendor_value_requires_review_even_with_a_confirmed_total():
    with pytest.raises(ValueError, match="component"):
        resolve_terms(
            [
                row("0.8"),
                row("0.5", leg="special"),
                row("1.3", "eastmoney"),
                row("1.4", "baostock"),
            ],
            [],
        )


def test_restructuring_total_capital_ratio_is_not_a_shareholder_entitlement():
    r = row("0", leg="重整转增", stock="1.235")
    with pytest.raises(ValueError, match="original_holder_allocation"):
        resolve_terms([r], [])


def test_duplicate_sparse_vendor_rows_do_not_erase_confirmed_cash_and_stock():
    confirmed = row("0.15", "sina_calendar", stock="0.3")
    partial = row("", "baostock", stock="0")
    partial["dividReserveToStockPs"] = ""
    assert resolve_terms(
        [partial, confirmed, row("0.15", "baostock", stock="0.3")], []
    ) == (Decimal("0.15"), Decimal("0.3"))


def test_explicit_zero_is_not_treated_as_a_blank_field():
    with pytest.raises(ValueError, match="conflict"):
        resolve_terms([row("0.15"), row("0", "baostock")], [])


def test_unknown_fields_cannot_establish_actual_terms_on_their_own():
    partial = row("", "baostock")
    partial["dividReserveToStockPs"] = ""
    with pytest.raises(ValueError, match="complete_actual_terms"):
        resolve_terms([partial], [])


def test_known_stock_component_cannot_exceed_the_confirmed_total():
    partial = row("0.1", "baostock", stock="0.4")
    partial["dividReserveToStockPs"] = ""
    with pytest.raises(ValueError, match="conflict"):
        resolve_terms([row("0.1", stock="0.3"), partial], [])
