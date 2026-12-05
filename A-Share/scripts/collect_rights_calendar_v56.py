"""Fetch explicit rights record/payment/listing calendars from the free issuer table."""

from concurrent.futures import ThreadPoolExecutor
from io import StringIO
import hashlib
import json
import threading
import time

import pandas as pd
import requests

from collect_entitlement_calendar_v56 import P, save
from quant_research.ingest import ROOT
from quant_research.research_review import digest

LOCK = threading.Lock()
LAST = [0.0]
LOCAL = threading.local()


def fetch(code):
    path = P / "rights_sina" / f"{code}.json"
    if path.exists() and json.loads(path.read_text()).get("ok"):
        return
    url = f"https://vip.stock.finance.sina.com.cn/corp/go.php/vISSUE_ShareBonus/stockid/{code.split('.')[1]}.phtml"
    for attempt in range(4):
        try:
            with LOCK:
                time.sleep(max(0, LAST[0]+0.9-time.monotonic()))
                LAST[0] = time.monotonic()
            if not hasattr(LOCAL, "http"):
                LOCAL.http = requests.Session()
                LOCAL.http.trust_env = False
            r = LOCAL.http.get(url, timeout=25)
            r.raise_for_status()
            r.encoding = "gb18030"
            tables = pd.read_html(StringIO(r.text), attrs={"id": "sharebonus_2"})
            rows = []
            for v in tables[0].itertuples(index=False, name=None):
                if len(v) < 9:
                    continue
                notice, ratio, price, _, ex, record, start, end, listing = v[:9]
                ex = pd.to_datetime(ex, errors="coerce")
                if pd.isna(ex) or not pd.Timestamp("2006-01-01") <= ex < pd.Timestamp("2025-01-01"):
                    continue
                def ds(value):
                    t = pd.to_datetime(value, errors="coerce")
                    return None if pd.isna(t) else str(t.date())
                rows.append(dict(code=code, notice_date=ds(notice), ex_date=ds(ex),
                    record_date=ds(record), payment_start=ds(start), payment_deadline=ds(end),
                    listing_date=ds(listing), actual_quota_per_share=str(float(ratio)/10),
                    subscription_price=str(float(price))))
            save(path, dict(ok=True, source=url, rows=rows,
                            response_sha256=hashlib.sha256(r.content).hexdigest(),
                            holdout_outcomes_accessed=False))
            return
        except Exception as error:
            if attempt == 3:
                save(P / "errors" / f"rights_{code}.json", dict(code=code, error=str(error)))
            time.sleep(2 ** (attempt+1))


def main():
    if (P / "release.json").exists():
        raise RuntimeError("Frozen entitlement registry")
    parent = ROOT / "data/processed/a_share_audited_research_v54/evidence/supplemental_actions.parquet"
    f = pd.read_parquet(parent)
    codes = set(f.loc[f.rights.gt(0) & f.instrument_id.str.startswith(("sh.", "sz.")), "instrument_id"])
    codes.add("sz.002466")
    bulk = P / "probes/eastmoney_rights_universe.json"
    if bulk.exists():
        metadata = json.loads(bulk.read_text())["payload"]["result"]
        assert metadata["pages"] == 1 and len(metadata["data"]) == metadata["count"]
        for row in metadata["data"]:
            code = row["SECURITY_CODE"]
            if code.startswith(("0", "3", "6")):
                codes.add(("sh." if code.startswith("6") else "sz.") + code)
    print("Rights-calendar issuers", len(codes), flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for n, _ in enumerate(pool.map(fetch, sorted(codes)), 1):
            if n % 20 == 0 or n == len(codes):
                print("Rights calendars", n, "/", len(codes), flush=True)
    rows = []
    for path in (P / "rights_sina").glob("*.json"):
        obj = json.loads(path.read_text())
        rows.extend(dict(r, evidence=str(path.relative_to(ROOT)), evidence_sha256=digest(path))
                    for r in obj.get("rows", []))
    pd.DataFrame(rows).to_parquet(P / "rights_calendar_candidates.parquet", index=False)
    save(P / "rights_calendar_collection.json", dict(
        issuers=len(codes), rows=len(rows), holdout_outcomes_accessed=False,
        source_sha256=digest(__file__), status="CANDIDATES_NOT_YET_ISSUER_RECONCILED"))


if __name__ == "__main__":
    main()
