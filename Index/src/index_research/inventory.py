"""Exchange/provider download inventory, kept separate from historical PIT pools."""

import argparse
import json
import re
import socket
import time
from pathlib import Path
import pandas as pd


def collect(cache):
    """Cache public responses. A partial official list stays visibly partial."""
    import requests
    import baostock as bs

    root = Path(cache)
    root.mkdir(parents=True, exist_ok=True)
    socket.setdefaulttimeout(20)
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    failures = []

    def get(name, url, params, referer):
        p = root / name
        if p.exists():
            return p.read_text()
        r = session.get(url, params=params, headers={"Referer": referer}, timeout=20)
        r.raise_for_status()
        p.write_bytes(r.content)
        return r.text

    if not (root / "baostock_basic.json").exists():
        result = bs.login()
        if result.error_code != "0":
            raise RuntimeError(result.error_msg)
        try:
            result = bs.query_stock_basic()
            rows = []
            if result.error_code != "0":
                raise RuntimeError(result.error_msg)
            while result.next():
                rows.append(result.get_row_data())
            (root / "baostock_basic.json").write_text(
                json.dumps(dict(columns=result.fields, rows=rows), ensure_ascii=False)
            )
        finally:
            bs.logout()
    for name, kind, status in [
        ("sse_main", "1", "2,4,5,7,8"),
        ("sse_star", "8", "2,4,5,7,8"),
        ("sse_delisted", "1,2,8", "3"),
    ]:
        try:
            params = {
                "sqlId": "COMMON_SSE_CP_GPJCTPZ_GPLB_GP_L",
                "COMPANY_STATUS": status,
                "STOCK_TYPE": kind,
                "ST_TYPE": kind,
                "isPagination": "true",
                "pageHelp.pageSize": 10000,
                "pageHelp.pageNo": 1,
            }
            endpoint = (
                "https://query.sse.com.cn/commonQuery.do"
                if status == "3"
                else "https://query.sse.com.cn/sseQuery/commonQuery.do"
            )
            get(name + ".bin", endpoint, params, "https://www.sse.com.cn/")
        except Exception as e:
            failures.append(dict(source=name, error=str(e)))
    if not (root / "bse_all.json").exists():
        rows = []
        expected = None
        try:
            page = 0
            while True:
                r = session.post(
                    "https://www.bse.cn/nqxxController/nqxxCnzq.do",
                    data={
                        "page": str(page),
                        "typejb": "T",
                        "xxfcbj[]": "2",
                        "xxzqdm": "",
                        "sortfield": "xxzqdm",
                        "sorttype": "asc",
                    },
                    timeout=20,
                )
                r.raise_for_status()
                t = r.text
                data = json.JSONDecoder().raw_decode(t[t.index("[") :])[0][0]
                (root / f"bse-page-{page}.bin").write_bytes(r.content)
                rows.extend(data["content"])
                expected = data["totalElements"]
                page += 1
                if page >= data["totalPages"]:
                    break
                time.sleep(0.2)
            (root / "bse_all.json").write_text(
                json.dumps(dict(expected=expected, rows=rows), ensure_ascii=False)
            )
        except Exception as e:
            failures.append(dict(source="bse_current", error=str(e)))
    for cat, tab in [("1110", "tab1"), ("1793_ssgs", "tab2")]:
        try:
            first = json.loads(
                get(
                    f"{cat}-{tab}-1.json",
                    "https://www.szse.cn/api/report/ShowReport/data",
                    dict(SHOWTYPE="JSON", CATALOGID=cat, TABKEY=tab, PAGENO=1),
                    "https://www.szse.cn/",
                )
            )
            # Probe caches store the normalized first envelope; fresh replies are lists.
            first = first[0] if isinstance(first, list) else first
            for page in range(2, int(first["metadata"]["pagecount"]) + 1):
                try:
                    get(
                        f"{cat}-{tab}-{page}.json",
                        "https://www.szse.cn/api/report/ShowReport/data",
                        dict(SHOWTYPE="JSON", CATALOGID=cat, TABKEY=tab, PAGENO=page),
                        "https://www.szse.cn/",
                    )
                except Exception as e:
                    failures.append(dict(source=cat, page=page, error=str(e)))
        except Exception as e:
            failures.append(dict(source=cat, error=str(e)))
    (root / "collection_failures.json").write_text(
        json.dumps(failures, ensure_ascii=False, indent=2) + "\n"
    )


def build(cache, coverage, output):
    root = Path(cache)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    status = {}

    def date(value):
        result = pd.to_datetime(value, errors="coerce")
        return "" if pd.isna(result) else result.date().isoformat()

    def add(code, name, listing=None, ending=None, active=None, source="", **extra):
        if not re.fullmatch(r"sh\.6\d{5}|sz\.(?:00|30)\d{4}|bj\.\d{6}", code):
            return
        records.append(
            dict(
                instrument_id=code,
                exchange=code[:2],
                name=re.sub("<[^>]+>", "", str(name)),
                listing_date=date(listing),
                delisting_date=date(ending),
                currently_listed=active,
                source=source,
                **extra,
            )
        )

    d = json.loads((root / "baostock_basic.json").read_text())
    for q in pd.DataFrame(d["rows"], columns=d["columns"]).to_dict("records"):
        if q["type"] == "1":
            add(
                q["code"],
                q["code_name"],
                q["ipoDate"],
                q["outDate"],
                q["status"] == "1",
                source="BaoStock query_stock_basic",
            )
    for name in ["sse_main", "sse_star", "sse_delisted"]:
        p = root / (name + ".bin")
        if not p.exists():
            continue
        source = json.loads(p.read_text())
        rows = source["result"]
        status[name] = dict(
            rows=len(rows), declared_total=source.get("pageHelp", {}).get("total")
        )
        for q in rows:
            code = q.get("A_STOCK_CODE")
            if not code or code == "-":
                code = q.get("COMPANY_CODE", "")
            add(
                "sh." + code,
                q.get("COMPANY_ABBR"),
                q.get("LIST_DATE"),
                q.get("DELIST_DATE"),
                name != "sse_delisted",
                source="SSE " + name,
                company_name=q.get("FULL_NAME", ""),
            )
    p = root / "bse_all.json"
    if p.exists():
        d = json.loads(p.read_text())
        status["bse_current"] = dict(
            rows=len(d["rows"]),
            expected=d["expected"],
            complete=len(d["rows"]) == d["expected"],
        )
        for q in d["rows"]:
            original = date(q.get("fxssrq"))
            add(
                "bj." + q["xxzqdm"],
                q["xxzqjc"],
                max(original, "2021-11-15"),
                None,
                True,
                source="BSE listedcompany",
                original_listing_date=original,
                listing_date_convention="not before BSE opening; old selected-tier date retained",
                isin=q.get("xxisin", ""),
            )
    for cat, tab, name in [
        ("1110", "tab1", "szse_current"),
        ("1793_ssgs", "tab2", "szse_delisted"),
    ]:
        paths = list(root.glob(f"{cat}-{tab}-*.json"))
        rows = []
        meta = {}
        seen = set()
        for p in paths:
            d = json.loads(p.read_text())
            d = d[0] if isinstance(d, list) else d
            meta = d.get("metadata", meta)
            for q in d.get("data", []):
                code = str(q.get("agdm", q.get("zqdm", ""))).zfill(6)
                if code in seen:
                    continue
                seen.add(code)
                rows.append(q)
        status[name] = dict(
            parsed_rows=len(rows),
            expected=meta.get("recordcount"),
            cached_pages=len(paths),
            complete=len(rows) == meta.get("recordcount"),
        )
        for q in rows:
            add(
                "sz." + str(q.get("agdm", q.get("zqdm", ""))).zfill(6),
                q.get("agjc", q.get("zqjc", "")),
                q.get("agssrq", q.get("ssrq")),
                q.get("zsssrq", q.get("zzssrq")),
                name == "szse_current",
                source=name,
            )
    if coverage:
        known = {q["instrument_id"] for q in records}
        for q in pd.read_parquet(coverage).to_dict("records"):
            if q["instrument_id"] not in known:
                add(
                    q["instrument_id"],
                    "",
                    source="historical PIT quote coverage",
                    first_observed=str(q.get("first_trade_date", "")),
                    last_observed=str(q.get("last_trade_date", "")),
                )
    frame = pd.DataFrame(records)
    frame.to_csv(out / "security_source_records.csv", index=False)
    merged = []
    for code, g in frame.groupby("instrument_id", sort=True):
        row = {"instrument_id": code, "exchange": code[:2]}
        for col in frame.columns:
            if col in row:
                continue
            values = g[col].dropna()
            values = values.loc[values.astype(str).ne("")]
            row[col] = values.iloc[-1] if len(values) else ""
        row["sources"] = " | ".join(dict.fromkeys(g.source))
        merged.append(row)
    master = pd.DataFrame(merged)
    master.to_csv(out / "securities.csv", index=False)
    summary = dict(
        securities=len(master),
        by_exchange=master.groupby("exchange").size().to_dict(),
        current_listed_by_exchange=master.loc[master.currently_listed.eq(True)]
        .groupby("exchange")
        .size()
        .to_dict(),
        source_status=status,
        created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        universe_rule="Download inventory only. Keep historical PIT memberships and dated security_id/instrument_id aliases separately.",
        lifecycle_rule="An old code out-date does not imply company failure. No last-bar-derived delisting dates.",
    )
    (out / "master_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--coverage")
    p.add_argument("--refresh", action="store_true")
    args = p.parse_args()
    if args.refresh:
        collect(args.cache)
    print(
        json.dumps(
            build(args.cache, args.coverage, args.output), ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
