"""Rate-limited public BaoStock dividend evidence, cached per security/year."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import socket
import time
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

P = ROOT / "data/processed/a_share_audited_research_v48/evidence"
CONNECTED = False


def worker(task):
    import baostock as bs

    code, year = task
    global CONNECTED
    path = P / "dividends" / f"{code}__{year}.json"
    if path.exists():
        try:
            cached = json.loads(path.read_text())
            if cached.get("error_code") == "0":
                return cached
            path.unlink()
        except json.JSONDecodeError:
            path.unlink()
    socket.setdefaulttimeout(8)
    time.sleep(0.2)
    result = dict(
        code=code,
        year=year,
        source="BaoStock query_dividend_data(yearType=operate)",
        rows=[],
        fields=[],
    )
    try:
        with redirect_stdout(io.StringIO()):
            if not CONNECTED:
                login = bs.login()
                if login.error_code != "0":
                    raise RuntimeError(login.error_msg)
                CONNECTED = True
            r = bs.query_dividend_data(code=code, year=str(year), yearType="operate")
            if r.error_code == "10001001":
                bs.login()
                r = bs.query_dividend_data(
                    code=code, year=str(year), yearType="operate"
                )
            result["fields"] = r.fields
            while r.error_code == "0" and r.next():
                result["rows"].append(r.get_row_data())
            result["error_code"] = r.error_code
            result["error_msg"] = r.error_msg
        assert all(
            not row[result["fields"].index("dividOperateDate")]
            or row[result["fields"].index("dividOperateDate")] < "2025-01-01"
            for row in result["rows"]
        )
    except Exception as e:
        CONNECTED = False
        result["error_code"] = "request_failed"
        result["error_msg"] = str(e)
    write_json(path, result)
    return result


def main():
    P.mkdir(parents=True, exist_ok=True)
    q = pd.read_csv(
        ROOT / "data/processed/a_share_report_review_v46/adjustment_candidates.csv"
    )
    wanted = q.loc[
        q.audit_status.isin(
            [
                "missing_vendor_factor",
                "unconfirmed_reference_change",
                "vendor_event_ratio_mismatch",
            ]
        )
        & ~q.instrument_id.str.startswith("bj.")
    ].copy()
    wanted["year"] = wanted.trade_date.str[:4].astype(int)
    tasks = list(
        wanted[["instrument_id", "year"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    tasks.sort(key=lambda t: (t[1] < 2010, -t[1], t[0]))
    records = []
    # Anonymous BaoStock sessions invalidate one another; use one persistent client.
    with ProcessPoolExecutor(max_workers=1) as pool:
        pending = {pool.submit(worker, t): t for t in tasks}
        for n, f in enumerate(as_completed(pending), 1):
            r = f.result()
            records.append(r)
            if n % 100 == 0 or n == len(tasks):
                print(
                    "Dividend evidence",
                    n,
                    "/",
                    len(tasks),
                    "last",
                    r["code"],
                    r["year"],
                    flush=True,
                )
    rows = []
    for r in records:
        if r.get("error_code") == "0":
            rows.extend(dict(zip(r["fields"], row)) for row in r["rows"])
    frame = pd.DataFrame(rows)
    if len(frame):
        frame.to_parquet(P / "dividend_events.parquet", index=False)
    write_json(
        P / "dividend_manifest.json",
        dict(
            tasks=len(tasks),
            succeeded=sum(r.get("error_code") == "0" for r in records),
            failed=sum(r.get("error_code") != "0" for r in records),
            rows=len(frame),
            holdout_accessed=False,
            source_sha256=digest(Path(__file__)),
            files={
                str(f.relative_to(P)): digest(f)
                for f in (P / "dividends").glob("*.json")
            },
        ),
    )


if __name__ == "__main__":
    main()
