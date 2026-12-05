"""Cross-check payment and listing schedules with CNINFO issuance metadata.

F048D is a CONDITIONAL/planned refund date, and is not proof of failure.
F023D is the issuer's fund-arrival date, and is not investor share credit.
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import threading
import time

import pandas as pd
import requests

from collect_entitlement_calendar_v56 import P, save
from quant_research.research_review import digest

LOCAL = threading.local()
LOCK = threading.Lock()
LAST = [0.0]


def fetch(code):
    path = P / "rights_cninfo" / f"{code}.json"
    if path.exists() and json.loads(path.read_text()).get("ok"):
        return
    from akshare.stock.stock_dividend_cninfo import _get_file_content_ths
    from py_mini_racer import MiniRacer

    if not hasattr(LOCAL, "js"):
        LOCAL.js = MiniRacer()
        LOCAL.js.eval(_get_file_content_ths("cninfo.js"))
        LOCAL.http = requests.Session()
        LOCAL.http.trust_env = False
    for attempt in range(4):
        try:
            with LOCK:
                time.sleep(max(0, LAST[0]+0.9-time.monotonic()))
                LAST[0] = time.monotonic()
            url = "https://webapi.cninfo.com.cn/api/stock/p_stock2232"
            r = LOCAL.http.post(url, params=dict(scode=code.split(".")[1], sdate="2006-01-01", edate="2024-12-31"),
                headers={"Accept-Enckey": LOCAL.js.call("getResCode1"),
                         "Referer": "https://webapi.cninfo.com.cn/"}, timeout=25)
            r.raise_for_status()
            obj = r.json()
            if obj.get("resultcode") != 200:
                raise ValueError(obj.get("resultmsg"))
            rows = [v for v in obj["records"] if "2006-01-01" <= str(v.get("F011D") or "")[:10] < "2025-01-01"]
            if int(obj.get("total", len(obj["records"]))) > len(obj["records"]):
                raise ValueError("Incomplete issuer metadata page")
            save(path, dict(ok=True, code=code, source=url, records=rows,
                            response_sha256=hashlib.sha256(r.content).hexdigest(),
                            holdout_outcomes_accessed=False))
            return
        except Exception as error:
            if attempt == 3:
                save(P / "errors" / f"rights_cninfo_{code}.json", dict(code=code, error=str(error)))
            time.sleep(2 ** (attempt+1))


def main():
    if (P / "release.json").exists():
        raise RuntimeError("Frozen physical entitlement registry")
    frame = pd.read_parquet(P / "rights_calendar_candidates.parquet")
    codes = sorted(frame.code.unique())
    with ThreadPoolExecutor(max_workers=3) as pool:
        for n, _ in enumerate(pool.map(fetch, codes), 1):
            if n % 20 == 0 or n == len(codes):
                print("CNINFO rights", n, "/", len(codes), flush=True)
    files = list((P / "rights_cninfo").glob("*.json"))
    save(P / "rights_cninfo_collection.json", dict(
        requested=len(codes), received=len(files),
        files={str(f):digest(f) for f in files}, source_sha256=digest(__file__),
        holdout_outcomes_accessed=False,
        semantics="F048D is conditional refund date, not failure evidence; F023D is issuer fund arrival, not investor share credit."
    ))


if __name__ == "__main__":
    main()
