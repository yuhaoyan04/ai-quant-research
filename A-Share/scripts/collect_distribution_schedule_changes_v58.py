"""Bounded, free 2019-2024 search for superseded distribution schedules.

Candidates require dated issuer review. Never turn a missing price adjustment
into cancellation evidence or mutate a running account's numerical inputs.
"""

import collect_rights_offers_v58 as search
import collect_differential_actions_v52 as public
import pandas as pd
from collect_entitlement_calendar_v56 import save
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from review_actual_cash_v56 import contains_date


def replacement_documents():
    """A cancelled document can be replaced while its distribution stays valid."""
    folder = search.OUT / "versions"
    for sub in ("queries", "pdf", "text"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    public.P = folder
    targets = {
        "sz.300690": "2019-04-17",
        "sz.300469": "2019-07-20",
        "sz.002861": "2020-04-23",
        "sz.300937": "2021-05-22",
        "sz.300158": "2021-09-14",
        "sz.300787": "2022-05-13",
    }
    queries, downloads = [], []
    for sid, day in targets.items():
        q = public.query((sid, sid[3:], day))
        assert q["ok"]
        queries.append(q)
        for row in q["notices"]:
            if "权益分派" not in row["title"] or "实施" not in row["title"]:
                continue
            assert row["notice_date"] < day < "2025-01-01"
            assert any(c.get("stock_code") == sid[3:] for c in row["codes"])
            receipt = public.download((row["article_code"], row["notice_date"]))
            downloads.append(dict(security_id=sid, title=row["title"], **receipt))
    registry_path = search.OUT.parent / "distributions_working.parquet"
    registry = pd.read_parquet(registry_path)
    confirmed = []
    for sid, record, ex in (
        ("sz.002861", "2020-04-21", "2020-04-22"),
        ("sz.300937", "2021-05-20", "2021-05-21"),
        ("sz.300158", "2021-09-10", "2021-09-13"),
        ("sz.300787", "2022-05-11", "2022-05-12"),
    ):
        updated = [
            r
            for r in downloads
            if r["security_id"] == sid and r["ok"] and "更新后" in r["title"]
        ]
        assert len(updated) == 1
        proof = updated[0]
        text = folder / "text" / f"{proof['article_code']}.txt"
        assert contains_date(text.read_text(), record) and contains_date(
            text.read_text(), ex
        )
        row = registry.loc[registry.security_id.eq(sid) & registry.ex_date.eq(ex)]
        assert len(row) == 1
        assert row.record_date.iloc[0] == record and row.pay_date.iloc[0] == ex
        confirmed.append(
            dict(
                security_id=sid,
                record_date=record,
                ex_date=ex,
                pay_date=ex,
                updated_pdf_sha256=proof["sha256"],
                text_sha256=digest(text),
                existing_registry_already_matches_updated_dates=True,
            )
        )
    save(
        search.OUT / "version_collection.json",
        dict(
            queries=queries,
            downloads=downloads,
            recent_corrected_date_checks=confirmed,
            registry_sha256=digest(registry_path),
            source_sha256=digest(__file__),
            holdout_accessed=False,
            numerical_inputs_unchanged=True,
            cancelled_document_never_automatically_cancels_distribution=True,
        ),
    )
    print(
        "Replacement-document PDFs",
        sum(r["ok"] for r in downloads),
        "/",
        len(downloads),
        flush=True,
    )


if __name__ == "__main__":
    search.OUT = (
        ROOT / "data/processed/a_share_entitlements_v56/distribution_schedule_changes"
    )
    search.WORDS = (
        "推迟利润分配",
        "推迟权益分派",
        "暂缓权益分派",
        "取消权益分派",
        "终止权益分派",
    )
    search.main()
    replacement_documents()
