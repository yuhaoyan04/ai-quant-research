"""Free CNINFO payment calendar and Sina explicit bonus-share listing dates.

Only pre-2025 action metadata is persisted. CNINFO's share-credit date is NOT
relabeled a share-listing date. The public page's ordinary request header is
generated with the installed AKShare implementation; no login is required.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from io import StringIO
import hashlib
import json
import threading
import time

import pandas as pd
import requests

from collect_entitlement_calendar_v56 import P, BULK, save

LOCAL = threading.local()
LOCK = threading.Lock()
LAST = [0.0]
CN_FIELDS = ["F006D", "F044V", "F011N", "F010N", "F012N", "F018D", "F020D",
             "F023D", "F025D", "F007V", "F001V"]


def client():
    if not hasattr(LOCAL, "http"):
        LOCAL.http = requests.Session()
        LOCAL.http.trust_env = False
    return LOCAL.http


def get_cninfo(code):
    from akshare.stock.stock_dividend_cninfo import _get_file_content_ths
    from py_mini_racer import MiniRacer

    if not hasattr(LOCAL, "js"):
        LOCAL.js = MiniRacer()
        LOCAL.js.eval(_get_file_content_ths("cninfo.js"))
    url = "https://webapi.cninfo.com.cn/api/sysapi/p_sysapi1139"
    response = client().post(url, params={"scode": code.split(".")[1]},
        headers={"Accept-Enckey": LOCAL.js.call("getResCode1"),
                 "Referer": "https://webapi.cninfo.com.cn/", "User-Agent": "Mozilla/5.0"}, timeout=25)
    response.raise_for_status()
    obj = response.json()
    if "records" not in obj:
        raise ValueError(f"No corporate-action records: {obj.get('resultmsg')}")
    # A count mismatch signals pagination; never silently certify a truncated list.
    count = obj.get("count")
    if count is not None and int(count) > len(obj["records"]):
        raise ValueError("CNINFO response is truncated")
    records = [{k: r.get(k) for k in CN_FIELDS} for r in obj["records"]
               if "2006-01-01" <= str(r.get("F020D") or "")[:10] < "2025-01-01"]
    return dict(source=url, code=code, records=records,
                response_sha256=hashlib.sha256(response.content).hexdigest(),
                all_response_records_received=len(obj["records"]),
                source_semantics="F023D=pay date; F025D=share CREDIT date, not listing date")


def get_sina(code):
    url = f"https://vip.stock.finance.sina.com.cn/corp/go.php/vISSUE_ShareBonus/stockid/{code.split('.')[1]}.phtml"
    response = client().get(url, timeout=25)
    response.raise_for_status()
    response.encoding = "gb18030"
    tables = pd.read_html(StringIO(response.text), attrs={"id": "sharebonus_1"})
    table = tables[0]
    records = []
    for values in table.itertuples(index=False, name=None):
        if len(values) < 8 or str(values[4]) != "实施":
            continue
        notice, bonus, reserve, cash, _, ex, record, listing = values[:8]
        ex = pd.to_datetime(ex, errors="coerce")
        if pd.isna(ex) or not pd.Timestamp("2006-01-01") <= ex < pd.Timestamp("2025-01-01"):
            continue
        def ds(value):
            t = pd.to_datetime(value, errors="coerce")
            return None if pd.isna(t) else str(t.date())
        records.append(dict(notice_date=ds(notice), ex_date=ds(ex),
                            record_date=ds(record), stock_listing_date=ds(listing),
                            cash_per_ten=float(cash), bonus_per_ten=float(bonus),
                            reserve_per_ten=float(reserve)))
    return dict(source=url, code=code, records=records,
                response_sha256=hashlib.sha256(response.content).hexdigest(),
                source_semantics="Explicit 红股上市日 column; no pay date is inferred")


def fetch(task):
    source, code = task
    path = P / source / f"{code}.json"
    if path.exists():
        obj = json.loads(path.read_text())
        if obj.get("ok"):
            return True
    error = ""
    for attempt in range(4):
        try:
            with LOCK:
                time.sleep(max(0, LAST[0] + 0.6 - time.monotonic()))
                LAST[0] = time.monotonic()
            obj = (get_cninfo if source == "cninfo" else get_sina)(code)
            save(path, dict(obj, ok=True, holdout_outcomes_accessed=False,
                            downloaded_at=datetime.now(timezone.utc).isoformat()))
            return True
        except Exception as exc:
            error = str(exc)
            time.sleep(min(30, 2 ** (attempt + 1)))
    save(P / "errors" / f"{source}_{code}.json", dict(source=source, code=code, error=error))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["cninfo", "sina_calendar"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--full-history-universe", action="store_true")
    args = ap.parse_args()
    if (P / "release.json").exists():
        raise RuntimeError("Frozen entitlement registry; use a new version")
    f = pd.read_parquet(BULK)
    f = f.loc[f.SECUCODE.str.endswith((".SH", ".SZ"))].copy()
    f["code"] = f.SECUCODE.str[-2:].str.lower() + "." + f.SECURITY_CODE
    if args.source == "sina_calendar" and not args.full_history_universe:
        f = f.loc[f.BONUS_RATIO.fillna(0).gt(0) | f.IT_RATIO.fillna(0).gt(0)]
    recent = set(f.loc[f.EX_DIVIDEND_DATE.ge("2020-01-01"), "code"])
    codes = set(f.code)
    if args.full_history_universe:
        from quant_research.ingest import ROOT
        history = pd.read_parquet(ROOT / "data/processed/a_share_audited_research_v54/history.parquet",
                                  columns=["instrument_id"])
        extra = set(history.instrument_id.loc[history.instrument_id.str.startswith(("sh.", "sz."))])
        codes |= extra
        market = pd.read_parquet(ROOT / "data/processed/a_share_audited_research_v54/market.parquet", columns=["instrument_id"])
        recent |= set(market.instrument_id)
        # Known implemented actions get first priority, including issuers not
        # represented in Eastmoney's dividend catalog (e.g. 688287).
        proofs = pd.read_parquet(ROOT / "data/processed/a_share_audited_research_v54/dated_action_proofs.parquet")
        proved_recent = set(proofs.loc[proofs.trade_date.astype(str).ge("2020-01-01"), "instrument_id"])
        codes = sorted(codes, key=lambda c:(c not in proved_recent, c not in recent, c))
    else:
        codes = sorted(codes, key=lambda c: (c not in recent, c))
    if args.limit:
        codes = codes[:args.limit]
    print(args.source, "issuer histories", len(codes), flush=True)
    succeeded = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n, ok in enumerate(pool.map(fetch, [(args.source, c) for c in codes]), 1):
            succeeded += int(ok)
            if n % 100 == 0 or n == len(codes):
                status = dict(source=args.source, requested=len(codes), finished=n,
                              succeeded=succeeded, failed=n-succeeded,
                              holdout_outcomes_accessed=False,
                              updated_at=datetime.now(timezone.utc).isoformat())
                save(P / f"{args.source}_collection_status.json", status)
                print(status, flush=True)


if __name__ == "__main__":
    main()
