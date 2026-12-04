"""Download only historical action fields, never quote/forward-return fields."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import requests
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

P = ROOT / "data/processed/a_share_audited_research_v48/evidence"
URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
FIELDS = [
    "SECURITY_CODE",
    "SECUCODE",
    "EX_DIVIDEND_DATE",
    "EQUITY_RECORD_DATE",
    "PLAN_NOTICE_DATE",
    "NOTICE_DATE",
    "BONUS_RATIO",
    "IT_RATIO",
    "PRETAX_BONUS_RMB",
    "ASSIGN_PROGRESS",
    "IMPL_PLAN_PROFILE",
]


def page(n):
    dest = P / "eastmoney" / f"page_{n:04}.json"
    if dest.exists():
        return json.loads(dest.read_text())
    params = dict(
        reportName="RPT_SHAREBONUS_DET",
        columns=",".join(FIELDS),
        quoteColumns="",
        source="WEB",
        client="WEB",
        sortColumns="EX_DIVIDEND_DATE,SECURITY_CODE",
        sortTypes="1,1",
        pageSize=500,
        pageNumber=n,
        filter="(EX_DIVIDEND_DATE>='2006-01-01')(EX_DIVIDEND_DATE<'2025-01-01')",
    )
    last = None
    for attempt in range(5):
        try:
            time.sleep(0.4 + attempt)
            r = requests.get(URL, params=params, timeout=25)
            r.raise_for_status()
            obj = r.json()
            assert obj.get("success") is True, obj.get("message")
            for row in obj["result"]["data"]:
                assert set(row) <= set(FIELDS), "Unexpected unrequested fields"
                assert "2006-01-01" <= row["EX_DIVIDEND_DATE"][:10] < "2025-01-01"
            write_json(dest, obj)
            return obj
        except Exception as e:
            last = e
    raise RuntimeError(f"Public action page{n} failed: {last}")


def run():
    P.mkdir(parents=True, exist_ok=True)
    first = page(1)
    pages = first["result"]["pages"]
    allpages = [first]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for n, result in enumerate(pool.map(page, range(2, pages + 1)), 2):
            allpages.append(result)
            if n % 10 == 0 or n == pages:
                print("Public action pages", n, "/", pages, flush=True)
    raw = pd.DataFrame([row for obj in allpages for row in obj["result"]["data"]])
    assert len(raw) == first["result"]["count"]
    raw.to_parquet(P / "eastmoney_events.parquet", index=False)
    ex = raw.SECUCODE.str.rsplit(".", n=1).str[-1].str.lower()
    out = pd.DataFrame(
        dict(
            code=ex + "." + raw.SECURITY_CODE,
            dividOperateDate=raw.EX_DIVIDEND_DATE.str[:10],
            dividPlanDate=raw.NOTICE_DATE.fillna(raw.PLAN_NOTICE_DATE).str[:10],
            dividCashPsBeforeTax=pd.to_numeric(
                raw.PRETAX_BONUS_RMB, errors="coerce"
            ).fillna(0)
            / 10,
            dividStocksPs=pd.to_numeric(raw.BONUS_RATIO, errors="coerce").fillna(0)
            / 10,
            dividReserveToStockPs=pd.to_numeric(raw.IT_RATIO, errors="coerce").fillna(0)
            / 10,
            evidence_source="eastmoney_implemented_action",
        )
    )
    # BaoStock is a supplemental dated implementation record, not a quote source.
    records = []
    for file in (P / "dividends").glob("*.json"):
        try:
            r = json.loads(file.read_text())
        except json.JSONDecodeError:
            continue
        if r.get("error_code") == "0":
            records.extend(dict(zip(r["fields"], row)) for row in r["rows"])
    supplemental = pd.DataFrame(records)
    if len(supplemental):
        supplemental = supplemental.loc[
            supplemental.dividOperateDate.str.len().eq(10)
        ].copy()
        supplemental["evidence_source"] = "baostock_implemented_action"
        for c in ["dividCashPsBeforeTax", "dividStocksPs", "dividReserveToStockPs"]:
            supplemental[c] = pd.to_numeric(supplemental[c], errors="coerce").fillna(0)
        keys = pd.MultiIndex.from_frame(out[["code", "dividOperateDate"]])
        supplemental = supplemental.loc[
            ~pd.MultiIndex.from_frame(supplemental[["code", "dividOperateDate"]]).isin(
                keys
            )
        ]
        out = pd.concat([out, supplemental[out.columns]], ignore_index=True)
    terms = ["dividCashPsBeforeTax", "dividStocksPs", "dividReserveToStockPs"]
    conflicting = (
        out.groupby(["code", "dividOperateDate"])[terms].nunique().gt(1).any(axis=1)
    )
    bad_keys = conflicting[conflicting].index
    bad = pd.MultiIndex.from_frame(out[["code", "dividOperateDate"]]).isin(bad_keys)
    out.loc[bad].to_csv(P / "ambiguous_action_terms.csv", index=False)
    out = out.loc[~bad].drop_duplicates(["code", "dividOperateDate"])
    out.to_parquet(P / "dividend_events.parquet", index=False)
    write_json(
        P / "dividend_manifest.json",
        dict(
            source=URL,
            fields=FIELDS,
            filter="2006<=ex_date<2025",
            pages=pages,
            downloaded_rows=len(raw),
            merged_rows=len(out),
            holdout_accessed=False,
            quote_or_future_return_columns_requested=False,
            source_sha256=digest(Path(__file__)),
            files={
                str(f.relative_to(P)): digest(f)
                for f in (P / "eastmoney").glob("*.json")
            },
            dividend_events_sha256=digest(P / "dividend_events.parquet"),
        ),
    )
    print("Historical implemented actions ready", len(out), flush=True)


if __name__ == "__main__":
    run()
