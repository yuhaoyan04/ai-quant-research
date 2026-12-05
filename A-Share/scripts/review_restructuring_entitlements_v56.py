"""Issuer-proof review: capital increases which credit NO original shareholder.

These records never normalize away the original holder's price loss. They apply
only to the reviewed restructuring leg, not other same-day distributions.
"""

import json
import re
import pandas as pd

from collect_entitlement_calendar_v56 import P, save
from quant_research.ingest import ROOT
from quant_research.research_review import digest

CASES = [
    ("sh.600306", "2023-12-26", "AN202312221614829410"),
    ("sh.600375", "2024-12-26", "AN202412241641416955"),
    ("sh.600589", "2023-12-29", "AN202312271615031665"),
    ("sh.600601", "2022-12-23", "AN202212211581276850"),
    ("sh.600734", "2022-02-15", "AN202202111546365035"),
    ("sh.603030", "2023-12-26", "AN202312221614825873"),
    ("sh.603559", "2024-12-26", "AN202412241641417484"),
    ("sz.000796", "2023-12-20", "AN202312181614464977"),
    ("sz.002076", "2022-12-21", "AN202212191581209637"),
    ("sz.002219", "2022-06-23", "AN202206211573714888"),
    ("sz.002321", "2022-01-04", "AN202112301537553682"),
    ("sz.300010", "2023-12-27", "AN202312251614898117"),
    ("sz.300209", "2024-12-20", "AN202412131641299765"),
    ("sz.300278", "2021-12-31", "AN202112291537363006"),
    ("sz.300370", "2022-12-20", "AN202212151581127621"),
]


def main():
    corpus = ROOT / "data/processed/a_share_actions_v52"
    calendar_path = ROOT / "data/a_share_full/calendar.parquet"
    calendar = pd.read_parquet(calendar_path, filters=[("cal_date", "<", "2025-01-01")])
    sessions = sorted(
        pd.to_datetime(
            calendar.loc[calendar.is_open.astype(str).eq("1"), "cal_date"]
        ).dt.strftime("%Y-%m-%d")
    )
    rows, pending = [], []
    for sid, ex, article in CASES:
        pdf = corpus / "pdf" / f"{article}.pdf"
        text = corpus / "text" / f"{article}.txt"
        query = corpus / "queries" / f"{sid.split('.')[1]}_{ex}.json"
        receipt = json.loads((corpus / "pdf" / f"{article}.json").read_text())
        q = json.loads(query.read_text())
        assert q["security_id"] == sid and q["trade_date"] == ex
        notices = [r for r in q["notices"] if r["article_code"] == article]
        assert len(notices) == 1
        assert any(c["stock_code"] == sid.split(".")[1] for c in notices[0]["codes"])
        assert digest(pdf) == receipt["sha256"]
        compact = re.sub(r"\s+", "", text.read_text())
        clause = re.search(r"不(?:再)?向.{0,12}(?:原股东|原出资人).{0,8}分配", compact)
        y, m, d = map(int, ex.split("-"))
        date_present = f"{y}年{m}月{d}日" in compact or ex in compact
        date_basis = "explicit_ex_date_in_document"
        if not date_present and article == "AN202112291537363006":
            # The dated legal opinion states the 2021-12-30 record date and
            # explicitly says adjustment is on its next trading day.
            assert "股权登记日（2021年12月30日）" in compact
            assert "股权登记日次一交易日" in compact
            date_present = sessions[sessions.index("2021-12-30") + 1] == ex
            date_basis = "explicit_record_date_plus_explicit_next_trading_day_clause"
        if not clause or not date_present:
            pending.append(
                dict(
                    security_id=sid,
                    ex_date=ex,
                    article_code=article,
                    no_credit_clause_found=bool(clause),
                    ex_date_found=date_present,
                )
            )
            continue
        rows.append(
            dict(
                security_id=sid,
                ex_date=ex,
                article_code=article,
                classification="restructuring_no_credit_to_original_shareholder",
                stock_per_original_share="0",
                cash_for_this_leg="0",
                clause=clause.group(),
                pdf_url=receipt["url"],
                pdf_path=str(pdf.relative_to(ROOT)),
                pdf_sha256=digest(pdf),
                text_sha256=digest(text),
                query_sha256=digest(query),
                date_basis=date_basis,
                reference_adjustment_is_not_investor_cashflow=True,
            )
        )
    P.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(P / "restructuring_reviews.parquet", index=False)
    pd.DataFrame(pending).to_csv(
        P / "restructuring_date_review_pending.csv", index=False
    )
    save(
        P / "restructuring_reviews.json",
        dict(
            confirmed=len(rows),
            pending=len(pending),
            records=rows,
            holdout_outcomes_accessed=False,
            source_sha256=digest(__file__),
            calendar_sha256=digest(calendar_path),
            note="Zero credit for the reviewed restructuring leg only. Other same-day cash/stock actions remain separately payable.",
        ),
    )
    print(
        "No-original-holder-credit reviews", len(rows), "pending", pending, flush=True
    )


if __name__ == "__main__":
    main()
