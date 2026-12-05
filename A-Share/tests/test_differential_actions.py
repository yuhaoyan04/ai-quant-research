"""Independent company-action terms must precede any price comparison."""

import pytest

from quant_research.differential_actions import (
    compact,
    dates,
    ex_dates,
    nominal_terms,
    reference_terms,
    rights_terms,
)


def test_adjacent_pdf_dates_and_split_table_headers():
    text = "相关日期 新增无限售 除权（息）现金红利发 股份类别 股权登记日 最后交易日 条件流通股 日 放日 份上市日 Ａ股 2023/6/20 - 2023/6/212023/6/212023/6/21"
    assert dates(text)[-3:] == ["2023-06-21"] * 3
    assert ex_dates(text) == {"2023-06-21"}


def test_treasury_dilution_uses_document_fraction_not_observed_gap():
    text = "虚拟分派的现金红利=（参与分配的股本总数×实际分派的每股现金红利）÷总股本=（228003704×0.045）÷231730104"
    terms = reference_terms(text, 0.045, 0.3)
    a = next(
        x for x in terms if x["method"] == "published_numeric_participation_formula"
    )
    assert a["cash"] == pytest.approx(0.045 * 228003704 / 231730104)
    assert a["bonus"] == pytest.approx(0.3 * 228003704 / 231730104)


def test_reference_formula_with_percent_stock_ratio():
    text = "除权参考价=（前收盘价－0.3472362）÷（1+19.842072%）"
    result = reference_terms(text, 0.35, 0.2)
    assert result[0]["cash"] == 0.3472362
    assert result[0]["bonus"] == pytest.approx(0.19842072)


def test_reference_components_and_zero_cash():
    text = (
        "除权除息价格计算时每股现金红利应以0.134333元/股计算。股份变动比例为0.296323。"
    )
    a = reference_terms(text, 0.136, 0.3)
    assert any(x["cash"] == 0.134333 and x["bonus"] == 0.296323 for x in a)
    assert reference_terms("收盘价÷（1+0.295）", 0.0, 0.3)[0]["bonus"] == 0.295


def test_actual_rights_allocation_requires_result_and_date():
    text = "配股发行结果公告 股票自2020年6月29日开市起复牌。发行价格为5.00元/股。本次实际配股比例相当于每10股配售2.690421股。发行成功的除权基准日。"
    terms = rights_terms(text, "2020-06-29")
    assert len(terms) == 1
    assert terms[0]["rights"] == pytest.approx(0.2690421)
    assert terms[0]["rights_price"] == 5
    assert rights_terms(text, "2020-06-30") == []
    assert (
        rights_terms(
            "配股发行公告 股票自2020年6月29日开市起复牌。发行价格为5元/股。按每10股配3股。",
            "2020-06-29",
        )
        == []
    )


def test_market_gap_alone_never_creates_action():
    text = "公司股价今早从100元跌到70元，市场交易原因。"
    assert rights_terms(text, "2020-06-29") == []
    assert reference_terms(text, 0.2, 0.3) == []
    assert nominal_terms(text) is None


def test_nominal_tax_example_does_not_replace_gross_distribution():
    text = "每10股派现金红利3.00元。扣税后每10股派2.70元。同时每10股转增2股。"
    a = nominal_terms(text)
    assert (a["cash"], a["bonus"]) == (0.3, 0.2)
    assert compact("收盘价–0.3") == "收盘价-0.3"
