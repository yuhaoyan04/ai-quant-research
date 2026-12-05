"""Archive free issuer notices for unresolved actual terms, before 2025 only.

This collects evidence, not terms inferred from prices or automatic acceptance.
Frozen earlier source archives are read and copied; never mutated.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import shutil

import pandas as pd

import collect_differential_actions_v52 as public
from collect_entitlement_calendar_v56 import P, save
from quant_research.ingest import ROOT
from quant_research.research_review import digest


def main():
    out = P / "actual_term_notices"
    old = ROOT / "data/processed/a_share_actions_v52"
    for sub in ("queries", "pdf", "text"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    public.P = out  # Separate working archive; do not write to frozen Data52.
    queue = pd.read_csv(P / "calendar_review_queue.csv")
    tasks = sorted(
        {
            (r.code, r.code[3:], r.ex_date)
            for r in queue.itertuples()
            if "2020-01-01" <= r.ex_date < "2025-01-01"
            and r.reason
            in {
                "actual_terms_source_conflict",
                "multi_leg_total_needs_independent_complete_evidence",
            }
        }
    )
    for sid, code, ex in tasks:
        source = old / "queries" / f"{code}_{ex}.json"
        target = out / "queries" / source.name
        if source.exists() and not target.exists():
            shutil.copy2(source, target)
    with ThreadPoolExecutor(max_workers=4) as pool:
        queries = list(pool.map(public.query, tasks))
    notices = {}
    for q in queries:
        for r in q.get("notices", []):
            if not any(c.get("stock_code") == q["code"] for c in r.get("codes", [])):
                continue
            assert r["notice_date"] < q["trade_date"] < "2025-01-01"
            notices[r["article_code"]] = r["notice_date"]
    for article in notices:
        receipt = old / "pdf" / f"{article}.json"
        pdf = old / "pdf" / f"{article}.pdf"
        text = old / "text" / f"{article}.txt"
        if receipt.exists() and pdf.exists() and text.exists():
            meta = json.loads(receipt.read_text())
            if meta.get("ok") and digest(pdf) == meta["sha256"]:
                for source, folder in ((receipt, "pdf"), (pdf, "pdf"), (text, "text")):
                    shutil.copy2(source, out / folder / source.name)
    with ThreadPoolExecutor(max_workers=4) as pool:
        downloads = list(pool.map(public.download, sorted(notices.items())))
    status = dict(
        status="COLLECTED_NOT_YET_TERMS_REVIEWED",
        tasks=len(tasks),
        queries_ok=sum(q["ok"] for q in queries),
        notices=len(notices),
        pdf_ok=sum(r["ok"] for r in downloads),
        holdout_outcomes_accessed=False,
        source_sha256=digest(__file__),
        helper_sha256=digest(public.__file__),
        files={
            str(f.relative_to(out)): digest(f)
            for sub in ("queries", "pdf", "text")
            for f in (out / sub).iterdir()
            if f.is_file()
        },
    )
    save(out / "collection.json", status)
    print({k: v for k, v in status.items() if k != "files"}, flush=True)


if __name__ == "__main__":
    main()
