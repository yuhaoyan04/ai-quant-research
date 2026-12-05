"""Reproduce the free issuer evidence for the withdrawn 600157 schedule."""

import collect_differential_actions_v52 as public
from collect_entitlement_calendar_v56 import P, save
from quant_research.research_review import digest


def main():
    folder = P / "held_term_notices_v58"
    for name in ("queries", "pdf", "text"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    public.P = folder  # Never write into the frozen Data52 announcement corpus.
    tasks = (
        (
            "2024-08-26",
            "collection.json",
            {"AN202408201639364478", "AN202408191639336943", "AN202408191639336944"},
        ),
        (
            "2024-11-15",
            "november_collection.json",
            {"AN202411061640747589", "AN202411061640747591"},
        ),
    )
    for day, filename, articles in tasks:
        query = public.query(("sh.600157", "600157", day))
        assert query["ok"]
        notices = [r for r in query["notices"] if r["article_code"] in articles]
        assert {r["article_code"] for r in notices} == articles
        downloads = []
        for row in notices:
            assert row["notice_date"] < day < "2025-01-01"
            assert any(c.get("stock_code") == "600157" for c in row["codes"])
            receipt = public.download((row["article_code"], row["notice_date"]))
            assert receipt["ok"], receipt.get("error")
            downloads.append(receipt)
        save(
            folder / filename,
            dict(
                query=query,
                downloads=downloads,
                holdout_accessed=False,
                numerical_registry_unchanged=True,
                source_sha256=digest(__file__),
            ),
        )
    print("Five implementation/withdrawal issuer PDFs archived", flush=True)


if __name__ == "__main__":
    main()
