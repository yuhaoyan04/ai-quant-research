"""Free issuer exit notices for the three independently detected date gaps."""

from datetime import date, timedelta

import collect_differential_actions_v52 as public
from collect_entitlement_calendar_v56 import P, save
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from review_closure_dates_v58 import CASES


def main():
    folder = P / "closure_reviews"
    for name in ("queries", "pdf", "text"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    public.P = folder  # Separate archive; frozen Data52 is never written.
    rows = []
    for sid, (closed, article) in CASES.items():
        end = str(date.fromisoformat(closed) + timedelta(days=1))
        query = public.query((sid, sid[3:], end))
        assert query["ok"], query.get("error")
        r = next(
            n
            for n in query["all_announcements"]
            if n["article_code"] == article
            and any(c.get("stock_code") == sid[3:] for c in n["codes"])
        )
        assert "摘牌" in r["title"] and r["notice_date"] < end < "2025-01-01"
        receipt = public.download((article, r["notice_date"]))
        assert receipt["ok"], receipt.get("error")
        rows.append(
            dict(
                r,
                security_id=sid,
                query_file=str(
                    (folder / "queries" / f"{sid[3:]}_{end}.json").relative_to(ROOT)
                ),
            )
        )
    save(
        folder / "candidates.json",
        dict(
            records=rows,
            holdout_accessed=False,
            source_sha256=digest(__file__),
            helper_sha256=digest(public.__file__),
        ),
    )
    print("Closure notice PDFs archived", len(rows), flush=True)


if __name__ == "__main__":
    main()
