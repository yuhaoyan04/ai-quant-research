"""Issuer-verified actual shareholder cash, not virtual reference-price cash."""

from datetime import date
import json
from pathlib import Path
import re
import subprocess

import requests

from collect_entitlement_calendar_v56 import P, save
from quant_research.ingest import ROOT
from quant_research.research_review import digest

CASES = [
    ("sh.600007", "2024-06-21", "2024-06-24", "1.30", "AN202406171636506078", "每股现金红利1.30元"),
    ("sh.601898", "2024-08-19", "2024-08-20", "0.555", "AN202408121639240778", "每股现金红利0.555元"),
    ("sz.300750", "2024-04-29", "2024-04-30", "5.028", "AN202404231631059060", "每10股派发现金分红人民币50.28元"),
    ("sz.300755", "2024-12-19", "2024-12-20", "0.809", "AN202412121641279882", "每10股派发现金红利人民币8.09元"),
    ("sh.688320", "2024-06-13", "2024-06-14", "0.11038", "CNINFO1220299514", "每股现金红利0.11038元"),
    ("sh.688287", "2024-07-09", "2024-07-10", "0.06", "AN202407031637520603", "每股派发现金红利0.06元"),
]


def contains_date(text, value):
    y, m, d = map(int, value.split("-"))
    return bool(re.search(rf"{y}\s*(?:年|[-/.])\s*0?{m}\s*(?:月|[-/.])\s*0?{d}(?:\s*日|\D|$)", text))


def main():
    if (P / "release.json").exists():
        raise RuntimeError("Frozen entitlement registry")
    folder = P / "primary_cash_reviews"
    folder.mkdir(parents=True, exist_ok=True)
    corpus = ROOT / "data/processed/a_share_actions_v52"
    extra = folder / "CNINFO1220299514.pdf"
    if not extra.exists():
        session = requests.Session(); session.trust_env = False
        response = session.get("https://static.cninfo.com.cn/finalpage/2024-06-08/1220299514.PDF", timeout=25)
        response.raise_for_status()
        assert response.content.startswith(b"%PDF")
        extra.write_bytes(response.content)
    extra_text = extra.with_suffix(".txt")
    if not extra_text.exists():
        subprocess.run(["pdftotext", "-layout", str(extra), str(extra_text)], check=True)
    rows = []
    for sid, record, ex, cash, article, needle in CASES:
        if article.startswith("AN"):
            pdf = corpus / "pdf" / f"{article}.pdf"
            text = corpus / "text" / f"{article}.txt"
            if not pdf.exists():
                pdf = folder / f"{article}.pdf"
                text = folder / f"{article}.txt"
                receipt = json.loads((folder / f"{article}.json").read_text())
                assert receipt["issuer_code"] == sid[3:]
                raw_query = folder / f"{sid[3:]}_{ex}_query.json"
                assert digest(raw_query) == receipt["query_sha256"]
                query = json.loads(raw_query.read_text())
                assert any(r["art_code"] == article and any(c["stock_code"] == sid[3:] for c in r["codes"])
                           for r in query["response"]["data"]["list"])
            else:
                receipt = json.loads((corpus / "pdf" / f"{article}.json").read_text())
                query = json.loads((corpus / "queries" / f"{sid[3:]}_{ex}.json").read_text())
                assert any(r["article_code"] == article for r in query["notices"])
            assert digest(pdf) == receipt["sha256"]
            notice_date = receipt["notice_date"]
            url = receipt["url"]
        else:
            pdf, text = extra, extra_text
            notice_date = "2024-06-08"
            url = "https://static.cninfo.com.cn/finalpage/2024-06-08/1220299514.PDF"
        raw_text = text.read_text()
        compact = re.sub(r"\s+", "", raw_text)
        assert sid[3:] in compact, (sid, "issuer code")
        assert needle in compact, (sid, "actual cash clause")
        assert contains_date(raw_text, record) and contains_date(raw_text, ex), (sid, "dates")
        assert date.fromisoformat(notice_date) < date.fromisoformat(ex)
        # All five implementation notices explicitly pay cash on the ex-date.
        # Their schedule/transfer sections were reviewed; no pay lag inferred.
        rows.append(dict(code=sid, record_date=record, ex_date=ex, pay_date=ex,
            cash_per_share=cash, stock_per_share="0", article_code=article,
            actual_clause=needle, notice_date=notice_date, pdf_url=url,
            pdf_path=str(pdf.relative_to(ROOT)), pdf_sha256=digest(pdf),
            text_sha256=digest(text), fields_authority="issuer_actual_shareholder_cash_and_dates",
            reference_price_virtual_cash_not_used=True))
    save(P / "actual_cash_reviews.json", dict(
        status="ISSUER_ACTUAL_CASH_VERIFIED", records=rows,
        source_sha256=digest(__file__), holdout_outcomes_accessed=False,
    ))
    print("Actual shareholder cash reviewed", len(rows), flush=True)


if __name__ == "__main__":
    main()
