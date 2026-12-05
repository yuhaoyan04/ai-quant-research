"""Free, pre-2025 issuer offer/result search independent of ex-date price links.

A successful-offer calendar alone cannot detect failed paid offers. Archive
the complete paginated title search, including zero-result queries. Candidates
need human review; cancellation of an unlaunched plan is not a paid failure.
This never updates the numerical registry used by a running account matrix.
"""

from datetime import datetime, timezone
import hashlib
import json
import time
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

API = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
OUT = ROOT / "data/processed/a_share_entitlements_v56/rights_offer_review"
WORDS = ("配股发行公告", "配股发行结果", "配股失败", "配股发行失败", "配股退款")


def query(session, year, word, page):
    payload = dict(
        pageNum=page,
        pageSize=30,
        column="szse",
        tabName="fulltext",
        plate="",
        stock="",
        searchkey=word,
        secid="",
        category="",
        trade="",
        seDate=f"{year}-01-01~{year}-12-31",
        sortName="",
        sortType="",
        isHLtitle="false",
    )
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    path = OUT / "queries" / f"{year}_{key}.json"
    if path.exists():
        cached = json.loads(path.read_text())
        assert cached["payload"] == payload
        return cached["response"]
    for attempt in range(3):
        try:
            time.sleep(0.6 + attempt)
            r = session.post(API, data=payload, timeout=25)
            r.raise_for_status()
            obj = r.json()
            assert "totalAnnouncement" in obj and "announcements" in obj
            write_json(path, dict(api=API, payload=payload, response=obj))
            return obj
        except Exception:
            if attempt == 2:
                raise


def main():
    (OUT / "queries").mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.trust_env = False
    session.headers.update(
        {"User-Agent": "Mozilla/5.0", "Referer": "https://www.cninfo.com.cn/"}
    )
    records, queries = {}, []
    for year in range(2019, 2025):
        for word in WORDS:
            rows, page, total = [], 1, None
            while True:
                obj = query(session, year, word, page)
                if total is None:
                    total = int(obj["totalAnnouncement"])
                assert total == int(obj["totalAnnouncement"])
                rows.extend(obj["announcements"] or [])
                if len(rows) >= total:
                    break
                assert obj["announcements"], "Pagination stopped before total"
                page += 1
            assert len(rows) == total
            for r in rows:
                stamp = datetime.fromtimestamp(
                    r["announcementTime"] / 1000, timezone.utc
                )
                published = (
                    stamp.astimezone(ZoneInfo("Asia/Shanghai")).date().isoformat()
                )
                assert f"{year}-01-01" <= published <= f"{year}-12-31" < "2025-01-01"
                key = r["secCode"], str(r["announcementId"])
                row = dict(
                    code=r["secCode"],
                    issuer=r["secName"],
                    article_id=str(r["announcementId"]),
                    notice_date=published,
                    title=r["announcementTitle"],
                    url="https://static.cninfo.com.cn/" + r["adjunctUrl"],
                )
                assert records.get(key, row) == row
                records[key] = row
            queries.append(dict(year=year, keyword=word, pages=page, total=total))
            print(year, word, total, flush=True)
    frame = pd.DataFrame(records.values()).sort_values(
        ["notice_date", "code", "article_id"]
    )
    frame.to_csv(OUT / "candidates.csv", index=False)
    write_json(
        OUT / "collection.json",
        dict(
            status="COMPLETE_TITLE_SEARCH_CANDIDATES_REQUIRE_REVIEW",
            scope="CNINFO reported title matches, 2019-2024; not a proof that no unindexed offer exists",
            candidates=len(frame),
            queries=queries,
            holdout_accessed=False,
            original_account_inputs_changed=False,
            source_sha256=digest(__file__),
            files={
                str(p.relative_to(OUT)): digest(p)
                for p in (OUT / "queries").glob("*.json")
            },
        ),
    )
    print("Offer search archived", len(frame), flush=True)


if __name__ == "__main__":
    main()
