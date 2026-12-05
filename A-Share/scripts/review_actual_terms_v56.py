"""Explicit issuer-reviewed shareholder terms for conflicting vendor records.

These are manually reviewed implementation clauses, not automatic PDF parsing or
reference-price inversion. The account owns ordinary unrestricted public shares.
"""

import json
import re

from collect_entitlement_calendar_v56 import P, save
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from review_actual_cash_v56 import contains_date

# code, record, ex/pay, actual cash, actual stock, article, actual clause.
CASES = [
    (
        "sh.600025",
        "2020-06-18",
        "2020-06-19",
        ".18",
        "0",
        "AN202006111384194389",
        "社会公众股每股实际分派现金红利0.18元",
    ),
    (
        "sh.600188",
        "2021-07-22",
        "2021-07-23",
        "1.00",
        "0",
        "AN202107141503778131",
        "A股每股现金股利1.00元",
    ),
    (
        "sh.600188",
        "2022-07-13",
        "2022-07-14",
        "2.00",
        "0",
        "AN202207071575915504",
        "A股每股现金红利2.00元",
    ),
    (
        "sh.600188",
        "2023-07-14",
        "2023-07-17",
        "4.30",
        ".5",
        "AN202307091592121538",
        "A股每股现金红利4.30元",
    ),
    (
        "sh.600600",
        "2023-07-13",
        "2023-07-14",
        "1.80",
        "0",
        "AN202307061592071824",
        "共计A股每股现金红利人民币1.80元",
    ),
    (
        "sh.600989",
        "2020-06-03",
        "2020-06-04",
        ".32091",
        "0",
        "AN202005281380413497",
        "每股分配现金红利0.32091元",
    ),
    (
        "sh.600989",
        "2021-05-19",
        "2021-05-20",
        ".32091",
        "0",
        "AN202105111491094056",
        "无限售股股东每股分配现金红利0.32091元",
    ),
    (
        "sh.600989",
        "2022-05-11",
        "2022-05-12",
        ".3210",
        "0",
        "AN202205041563491509",
        "无限售股股东每股分配现金红利0.3210元",
    ),
    (
        "sh.600989",
        "2022-12-26",
        "2022-12-27",
        ".1841",
        "0",
        "AN202212201581238778",
        "无限售股股东每股现金红利0.1841元",
    ),
    (
        "sh.600989",
        "2024-07-23",
        "2024-07-24",
        ".3158",
        "0",
        "AN202407171638009021",
        "中小股东每股派发现金红利0.3158元",
    ),
    (
        "sh.601601",
        "2021-06-29",
        "2021-06-30",
        "1.30",
        "0",
        "AN202106211499157648",
        "A股每股合计派发现金红利人民币1.30元",
    ),
    (
        "sh.601808",
        "2022-06-16",
        "2022-06-17",
        ".15",
        "0",
        "AN202206121571673714",
        "A股每股现金红利人民币0.15元",
    ),
    (
        "sh.601828",
        "2023-07-21",
        "2023-07-24",
        ".08",
        "0",
        "AN202307171592338806",
        "A股每股现金红利0.08元",
    ),
    (
        "sz.300743",
        "2021-06-15",
        "2021-06-16",
        ".2997205",
        ".3996274",
        "AN202106081496772644",
        "每10股派2.997205元人民币现金",
    ),
]


def main():
    if (P / "release.json").exists():
        raise RuntimeError("Frozen entitlement registry")
    folder = P / "actual_term_notices"
    records = []
    for code, record, ex, cash, stock, article, clause in CASES:
        query_file = folder / "queries" / f"{code[3:]}_{ex}.json"
        query = json.loads(query_file.read_text())
        notice = next(n for n in query["notices"] if n["article_code"] == article)
        assert any(c.get("stock_code") == code[3:] for c in notice["codes"])
        assert notice["notice_date"] < record < ex < "2025-01-01"
        pdf = folder / "pdf" / f"{article}.pdf"
        text = folder / "text" / f"{article}.txt"
        receipt = json.loads(pdf.with_suffix(".json").read_text())
        assert receipt["ok"] and digest(pdf) == receipt["sha256"]
        raw = text.read_text()
        compact = re.sub(r"\s+", "", raw)
        assert code[3:] in compact and clause in compact, (code, ex, clause)
        assert contains_date(raw, record) and contains_date(raw, ex)
        # All reviewed payment schedules explicitly pay on ex. The two stock
        # notices also explicitly list unrestricted new shares on that day.
        listing = credit = None
        extra = {}
        if stock != "0":
            listing = ex
            credit = ex if code == "sz.300743" else None
            cn = P / "cninfo" / f"{code}.json"
            cnrows = json.loads(cn.read_text())["records"]
            if credit is not None:
                assert any(
                    str(r["F020D"])[:10] == ex and str(r.get("F025D"))[:10] == credit
                    for r in cnrows
                )
            extra = dict(
                credit_source=str(cn.relative_to(ROOT)), credit_source_sha256=digest(cn)
            )
            assert (
                "每股派送红股0.5股" if code == "sh.600188" else "每10股转增3.996274股"
            ) in compact
        records.append(
            dict(
                code=code,
                record_date=record,
                ex_date=ex,
                pay_date=ex,
                cash_per_share=cash,
                stock_per_share=stock,
                stock_listing_date=listing,
                stock_credit_date=credit,
                article_code=article,
                actual_clause=clause,
                shareholder_class="ordinary_unrestricted_public_shareholder",
                notice_date=notice["notice_date"],
                pdf_path=str(pdf.relative_to(ROOT)),
                pdf_url=receipt["url"],
                pdf_sha256=digest(pdf),
                text_sha256=digest(text),
                query_sha256=digest(query_file),
                fields_authority="issuer_actual_shareholder_terms_and_dates",
                reference_price_virtual_terms_not_used=True,
                **extra,
            )
        )
    save(
        P / "actual_distribution_reviews.json",
        dict(
            status="ISSUER_ACTUAL_DISTRIBUTIONS_VERIFIED",
            records=records,
            source_sha256=digest(__file__),
            holdout_outcomes_accessed=False,
        ),
    )
    print("Actual distributions reviewed", len(records), flush=True)


if __name__ == "__main__":
    main()
