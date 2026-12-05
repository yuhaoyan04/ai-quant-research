"""Issuer-reviewed exchange-exit dates; never infer delisting from a price gap.

The zero terminal mark is the user's declared conservative financial-delisting
scenario, not evidence that the legal share or OTC residual value disappears.
"""

import json
import re

import pandas as pd

from collect_entitlement_calendar_v56 import P, save
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from review_actual_cash_v56 import contains_date

CASES = {
    "sz.300090": ("2020-08-25", "AN202008241401014234"),
    "sz.300156": ("2020-08-25", "AN202008241401002891"),
    "sz.300362": ("2021-08-30", "AN202108271512784281"),
}


def main():
    folder = P / "closure_reviews"
    candidates = json.loads((folder / "candidates.json").read_text())["records"]
    original = (
        ROOT / "data/a_share_full/delisting_notices_research_v2/listing_notices.csv"
    )
    old = pd.read_csv(original)
    records, notices = [], []
    for sid, (closed, article) in CASES.items():
        r = next(
            x
            for x in candidates
            if x["security_id"] == sid and x["article_code"] == article
        )
        receipt_file = folder / "pdf" / f"{article}.json"
        receipt = json.loads(receipt_file.read_text())
        pdf, text = receipt_file.with_suffix(".pdf"), folder / "text" / f"{article}.txt"
        assert receipt["ok"] and digest(pdf) == receipt["sha256"]
        raw = text.read_text()
        compact = re.sub(r"\s+", "", raw)
        assert sid[3:] in compact and contains_date(raw, closed)
        assert "摘牌" in compact and "退市整理期" in compact
        assert not any(t in r["title"] for t in ("吸收合并", "换股", "转板"))
        prior = old.loc[old.security_id.eq(sid)]
        assert len(prior) and prior.published_on.min() < r["notice_date"]
        assert r["notice_date"] < "2025-01-01" and closed < "2025-01-01"
        # Keep the established date-only availability convention. API eiTime
        # is an ingestion timestamp, not a certified public-release clock.
        # Hence Aug25 notices become usable Aug26; no backdated knowledge.
        notices.append(
            dict(
                security_id=sid,
                published_on=r["notice_date"],
                closed_on=closed,
                source_url=receipt["url"],
            )
        )
        records.append(
            dict(
                **notices[-1],
                article_code=article,
                original_no_buy_published_on=prior.published_on.min(),
                classification="financial_delisting_zero_terminal_scenario",
                availability="Date-only notice usable next trading session; no backdating from unverified ingestion time",
                pdf_path=str(pdf.relative_to(ROOT)),
                pdf_sha256=digest(pdf),
                text_sha256=digest(text),
                query_sha256=digest(ROOT / r["query_file"]),
                not_a_merger_or_share_exchange=True,
            )
        )
    pd.DataFrame(notices).to_csv(folder / "closure_notices.csv", index=False)
    save(
        folder / "closure_reviews.json",
        dict(
            status="THREE_ISSUER_CLOSURES_VERIFIED",
            records=records,
            original_listing_tape_sha256=digest(original),
            overlay_sha256=digest(folder / "closure_notices.csv"),
            source_sha256=digest(__file__),
            holdout_accessed=False,
            zero_mark_is_a_declared_valuation_scenario=True,
        ),
    )
    print("Reviewed financial closures", len(records), flush=True)


if __name__ == "__main__":
    main()
