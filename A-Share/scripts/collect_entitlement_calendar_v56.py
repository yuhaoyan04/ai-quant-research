"""Resume a single rate-limited BaoStock session for physical entitlements.

Only corporate-action metadata for ex-dates before 2025 is retained. Existing
frozen evidence is read, never overwritten. Failed calls remain retryable.
"""

import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import time

import pandas as pd

from quant_research.ingest import ROOT
from quant_research.providers.baostock import BaoStockProvider
from quant_research.research_review import digest

P = ROOT / "data/processed/a_share_entitlements_v56"
PARENT = ROOT / "data/processed/a_share_audited_research_v54/evidence"
BULK = ROOT / "data/processed/a_share_audited_research_v48/evidence/eastmoney_events.parquet"
SCOPE_PREFIX = ""


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def cached(code, year):
    paths = [
        P / "baostock" / f"{code}__{year}.json",
        PARENT / "dividends" / f"{code}__{year}.json",
    ]
    for path in paths:
        if not path.exists():
            continue
        obj = json.loads(path.read_text())
        if obj.get("error_code") == "0":
            return obj, path
    return None, None


def tasks():
    f = pd.read_parquet(BULK)
    f = f.loc[f.SECUCODE.str.endswith((".SH", ".SZ"))].copy()
    f["code"] = f.SECUCODE.str[-2:].str.lower() + "." + f.SECURITY_CODE
    f["year"] = f.EX_DIVIDEND_DATE.str[:4].astype(int)
    result = set(f[["code", "year"]].itertuples(index=False, name=None))
    # Also refresh known supplementary source years absent from the bulk source.
    for file in (PARENT / "dividends").glob("*.json"):
        code, year = file.stem.split("__")
        if code.startswith(("sh.", "sz.")) and 2006 <= int(year) < 2025:
            result.add((code, int(year)))
    assert all(2006 <= y < 2025 for _, y in result)
    return sorted(result, key=lambda t: (t[1] < 2020, -t[1], t[0]))


def summarize(wanted):
    rows, files, missing, errors = [], {}, [], []
    for code, year in wanted:
        obj, path = cached(code, year)
        if obj is None:
            missing.append((code, year))
            error = P / "errors" / f"{code}__{year}.json"
            if error.exists():
                errors.append(json.loads(error.read_text()))
            continue
        files[str(path.relative_to(ROOT))] = digest(path)
        for values in obj["rows"]:
            row = dict(zip(obj["fields"], values))
            ex = row.get("dividOperateDate", "")
            if not ex:
                continue
            assert "2006-01-01" <= ex < "2025-01-01", (code, year, ex)
            rows.append(dict(row, source_path=str(path.relative_to(ROOT))))
    out = pd.DataFrame(rows)
    out.to_parquet(P / "calendar_candidates.parquet", index=False)
    pd.DataFrame(missing, columns=["code", "year"]).to_csv(P / "pending.csv", index=False)
    result = dict(
        requested_symbol_years=len(wanted),
        succeeded=len(files),
        pending=len(missing),
        backtest_2020_2024_pending=sum(y >= 2020 for _, y in missing),
        rows=len(out),
        error_responses=len(errors),
        holdout_outcomes_accessed=False,
        status="COMPLETE_COLLECTION_NOT_YET_RECONCILED" if not missing else "COLLECTING",
        updated_at=datetime.now(timezone.utc).isoformat(),
        source_sha256=digest(Path(__file__)),
        files=files,
    )
    save(P / f"{SCOPE_PREFIX}collection_status.json", result)
    print({k: v for k, v in result.items() if k != "files"}, flush=True)
    return missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=0.6)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--backtest-pending-only", action="store_true")
    args = ap.parse_args()
    if args.interval < 0.6:
        raise ValueError("At least 0.6s between sequential requests")
    P.mkdir(parents=True, exist_ok=True)
    if (P / "release.json").exists():
        raise RuntimeError("Frozen entitlement registry; use a new version")
    global SCOPE_PREFIX
    wanted = tasks()
    if args.backtest_pending_only:
        review = pd.read_csv(P / "calendar_review_queue.csv")
        review = review.loc[review.ex_date.ge("2020-01-01")
                            & ~review.reason.str.contains("calendar_not_downloaded")]
        wanted = sorted({(r.code, int(r.ex_date[:4])) for r in review.itertuples()},
                        key=lambda t: (-t[1], t[0]))
        SCOPE_PREFIX = "targeted_"
        print("Targeted missing-date/term-conflict symbol-years", len(wanted), flush=True)
    if args.summary_only:
        summarize(wanted)
        return
    pending = [(c, y) for c, y in wanted if cached(c, y)[0] is None]
    if args.limit:
        pending = pending[: args.limit]
    save(P / f"{SCOPE_PREFIX}collection_plan.json", dict(
        source="BaoStock query_dividend_data(yearType=operate)",
        tasks=[list(t) for t in wanted],
        single_persistent_session=True,
        min_request_interval_seconds=args.interval,
        metadata_only=True,
        holdout_outcomes_accessed=False,
        collection_scope="2020-2024 unresolved calendar records" if args.backtest_pending_only else "all historical symbol-years",
        note="Candidate records require reconciliation before use in a physical account. Missing dates are never replaced by ex-date or assumed T+1.",
    ))
    provider, previous_request = None, 0.0
    for n, (code, year) in enumerate(pending, 1):
        try:
            time.sleep(max(0, args.interval - (time.monotonic() - previous_request)))
            with redirect_stdout(io.StringIO()):
                if provider is None:
                    provider = BaoStockProvider(socket_timeout_seconds=15, max_attempts=1)
                    provider.__enter__()
                previous_request = time.monotonic()
                r = provider._bs.query_dividend_data(code, str(year), "operate")
                rows = []
                while r.error_code == "0" and r.next():
                    rows.append(r.get_row_data())
            obj = dict(code=code, year=year, fields=r.fields, rows=rows,
                       error_code=r.error_code, error_msg=r.error_msg,
                       source="BaoStock query_dividend_data(yearType=operate)",
                       downloaded_at=datetime.now(timezone.utc).isoformat())
            if r.error_code != "0":
                raise RuntimeError(f"{r.error_code}: {r.error_msg}")
            for row in rows:
                ex = row[r.fields.index("dividOperateDate")]
                if ex and not "2006-01-01" <= ex < "2025-01-01":
                    raise ValueError("Ex-date outside metadata access boundary")
            save(P / "baostock" / f"{code}__{year}.json", obj)
        except Exception as error:
            save(P / "errors" / f"{code}__{year}.json", dict(code=code, year=year,
                 error=str(error), at=datetime.now(timezone.utc).isoformat()))
            # Reconnect once after backoff; never hammer an invalidated session.
            if provider is not None:
                try:
                    with redirect_stdout(io.StringIO()):
                        provider.__exit__()
                except Exception:
                    pass
            provider = None
            time.sleep(30 if "10001011" not in str(error) else 3600)
        if n % 100 == 0:
            print("Entitlement calendar", n, "/", len(pending), code, year, flush=True)
        if n % 1000 == 0:
            summarize(wanted)
    if provider is not None:
        with redirect_stdout(io.StringIO()):
            provider.__exit__()
    summarize(wanted)


if __name__ == "__main__":
    main()
