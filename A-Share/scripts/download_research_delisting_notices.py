"""Archive historical listing-status disclosures from CNINFO for the study window."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from functools import partial
import hashlib
import json
from pathlib import Path
import re
from time import sleep

import pandas as pd
import requests

from build_minute_qfq import save_json
from quant_research.ingest import ROOT


OUTPUT = ROOT / "data/a_share_full/delisting_notices_research_v2"
QUERY = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
START, END = date(2009, 1, 1), date(2024, 12, 31)
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.cninfo.com.cn/", "X-Requested-With": "XMLHttpRequest",
           "Origin": "https://www.cninfo.com.cn", "Accept": "application/json"}


def page(start, end, keyword, number):
    request = {"pageNum": number, "pageSize": 30, "column": "szse", "tabName": "fulltext",
               "searchkey": keyword, "seDate": f"{start}~{end}", "isHLtitle": "true"}
    for attempt in range(3):
        try:
            with requests.post(QUERY, data=request, headers=HEADERS, timeout=40) as response:
                response.raise_for_status()
                result = response.json()
            if "announcements" not in result or "totalAnnouncement" not in result:
                raise ValueError("Unexpected CNINFO search payload")
            return result
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def collect(job, output, reuse):
    start, end, keyword = job
    archive = output / f"{start}_{keyword}.json"
    cached = archive if archive.exists() else reuse / archive.name if reuse is not None else None
    if cached is not None and cached.exists():
        receipt = json.loads(cached.read_text(encoding="utf-8"))
        if (receipt["source"], receipt["start"], receipt["end"], receipt["keyword"]) != (QUERY, str(start), str(end), keyword):
            raise ValueError(f"Cached query differs from the requested archive: {cached}")
        return receipt["records"]
    n, values = 1, []
    while True:
        result = page(start, end, keyword, n)
        chunk = result["announcements"] or []
        values.extend(chunk)
        total = int(result["totalAnnouncement"])
        if len(values) >= total:
            break
        if not chunk:
            raise ValueError(f"Incomplete announcement search: {job} page {n}/{total}")
        n += 1
        sleep(.4)
    if len({(r["announcementId"], r["secCode"]) for r in values}) != len(values):
        raise ValueError(f"Duplicate page results: {job}")
    save_json(archive, {"source": QUERY, "start": str(start), "end": str(end), "keyword": keyword,
                        "records": values})
    print(f"{start} {keyword}: {len(values)}", flush=True)
    return values


def main(output=OUTPUT, start=START, reuse=None):
    if start != date(start.year, 1, 1) or start > END:
        raise ValueError("The archive must start at the beginning of a research year")
    output.mkdir(parents=True, exist_ok=True)
    quarters = [t.date() for t in pd.date_range(start, END + timedelta(days=1), freq="QS")]
    jobs = [(a, b - timedelta(days=1), k) for a, b in zip(quarters[:-1], quarters[1:], strict=True)
            for k in ("终止上市", "退市整理期")]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [row for batch in pool.map(partial(collect, output=output, reuse=reuse), jobs) for row in batch]
    rows = pd.DataFrame(rows).drop_duplicates(["announcementId", "secCode"])
    rows["published_date"] = pd.to_datetime(rows.announcementTime, unit="ms", utc=True).dt.tz_convert("Asia/Shanghai").dt.date
    if not rows.published_date.between(start, END).all():
        raise ValueError("Fetched disclosure outside the research dates")
    rows["title"] = rows.announcementTitle.map(lambda v: re.sub(r"<[^>]*>", "", v))
    rows["source_url"] = "https://static.cninfo.com.cn/" + rows.adjunctUrl.str.lstrip("/")
    path = output / "announcements.parquet"
    rows[["secCode", "secName", "orgId", "announcementId", "title", "published_date", "source_url"]].to_parquet(path, index=False)
    save_json(output / "download_manifest.json", {"source": QUERY, "start": str(start), "end": str(END), "rows": len(rows),
                                                 "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--start", type=date.fromisoformat, default=START)
    parser.add_argument("--reuse", type=Path)
    args = parser.parse_args()
    main(args.output, args.start, args.reuse)
