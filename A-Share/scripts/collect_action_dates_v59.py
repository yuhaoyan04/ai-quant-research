"""Archive pre-2025 issuer notices in a new, independent evidence directory.

Search aliases are candidates only. An issuer's code printed in a dated PDF
must be reviewed before an action can be attached to a historical security.
Neither frozen releases nor the running account's numerical inputs are changed.
"""

from concurrent.futures import ThreadPoolExecutor
import json

import pandas as pd

import collect_differential_actions_v52 as public
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json


OUT = ROOT / "data/processed/a_share_actions_v59"
SEARCH_ALIASES = {"sz.302132": "sz.300114", "sz.001872": "sz.000022",
                  "sz.001914": "sz.000043", "sz.301192": "bj.833874"}
RULES = {
    "shanghai_2006": "https://www.sse.com.cn/lawandrules/sselawsrules/repeal/rules/c/c_20230418_5720136.shtml",
    "shanghai_2018_notice": "https://www.sse.com.cn/lawandrules/sselawsrules2025/repeal/rules/c/c_20180806_10784917.shtml",
    "shanghai_2018_explanation": "https://edu.sse.com.cn/attention/c/4747950.shtml",
}


def archive_closing_rules():
    folder = OUT / "closing_rules"
    folder.mkdir(exist_ok=True)
    records = []
    for name, url in RULES.items():
        path = folder / f"{name}.html"
        if not path.exists():
            response = public.get(url)
            assert response.status_code == 200 and len(response.content) > 1000
            path.write_bytes(response.content)
        records.append(dict(url=url, path=str(path.relative_to(ROOT)), sha256=digest(path)))
    write_json(folder / "sources.json", dict(records=records,
        stock_closing_auction_effective_date="2018-08-20",
        earlier_official_close_is_last_minute_volume_weighted_price=True,
        a_minute_close_field_is_not_necessarily_the_exchange_official_close=True,
        no_rule_implies_every_vendor_difference_is_correct=True,
        holdout_outcomes_accessed=False))


def main():
    archive_closing_rules()
    public.P = OUT / "issuer_notices"
    for name in ("queries", "pdf", "text"):
        (public.P / name).mkdir(parents=True, exist_ok=True)
    queue = pd.read_csv(ROOT / "data/processed/a_share_entitlements_v56/calendar_review_queue.csv")
    cached_dates = []
    corpus = ROOT / "data/processed/a_share_actions_v52"
    for r in queue.loc[queue.reason.str.startswith("Positive")].itertuples():
        path = corpus / "queries" / f"{r.code[3:]}_{r.ex_date}.json"
        if not path.exists():
            continue
        obj = json.loads(path.read_text())
        notices = [n for n in obj["notices"] if "实施" in n["title"] and
                   any(s in n["title"] for s in ("权益", "利润", "分红", "转增"))]
        if notices:
            cached_dates.append(dict(code=r.code, ex_date=r.ex_date, reason=r.reason, notices=notices))
    write_json(OUT / "cached_calendar_candidates.json", cached_dates)
    queue = queue.loc[queue.reason.eq("ambiguous_or_missing_record_date_identity")]
    tasks = sorted({(SEARCH_ALIASES.get(r.code, r.code),
                     SEARCH_ALIASES.get(r.code, r.code)[3:], r.ex_date)
                    for r in queue.itertuples()
                    if r.code in SEARCH_ALIASES or r.code == "sh.600387"})
    assert all("2006-01-01" <= d < "2025-01-01" for _, _, d in tasks)
    with ThreadPoolExecutor(max_workers=3) as pool:
        queries = list(pool.map(public.query, tasks))
    notices = {n["article_code"]: n["notice_date"]
               for q in queries for n in q["notices"]}
    with ThreadPoolExecutor(max_workers=3) as pool:
        downloads = list(pool.map(public.download, sorted(notices.items())))
    write_json(OUT / "identity_collection.json", dict(
        queries=len(queries), query_success=sum(q["ok"] for q in queries),
        pdf_candidates=len(notices), pdf_success=sum(d["ok"] for d in downloads),
        search_aliases_are_not_accepted_identity_proofs=True,
        holdout_outcomes_accessed=False, frozen_inputs_changed=False,
        source_sha256=digest(__file__),
        files={str(p.relative_to(ROOT)): digest(p) for p in public.P.rglob("*") if p.is_file()},
    ))
    print("Issuer identity search", len(queries), "PDFs", len(downloads),
          "downloaded", sum(d["ok"] for d in downloads), flush=True)


if __name__ == "__main__":
    main()
