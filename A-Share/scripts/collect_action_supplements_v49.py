"""Free, rate-limited second-source checks for every unresolved action security.

Only implemented action terms before 2025 are retained. No price/return table
is read, and current/historical reserved-period strategy outcomes are not used.
"""

from concurrent.futures import ThreadPoolExecutor
from io import StringIO
import hashlib
import json
from pathlib import Path
import threading
import time
import pandas as pd
import requests
import yaml
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

P = ROOT / "data/processed/a_share_audited_research_v49"
PARENT = ROOT / "data/processed/a_share_audited_research_v48"
LOCK = threading.Lock()
LAST = [0.0]
CLIENT = threading.local()


def parse_html(text, code):
    frames = []
    for table_id, kind in [("sharebonus_1", "dividend"), ("sharebonus_2", "rights")]:
        try:
            table = pd.read_html(StringIO(text), attrs={"id": table_id})[0]
        except ValueError:
            continue
        for values in table.itertuples(index=False, name=None):
            if kind == "dividend":
                if len(values) < 7 or str(values[4]) != "实施":
                    continue
                notice, bonus, reserve, cash, _, effective = values[:6]
                fields = dict(
                    cash=cash, bonus=bonus, reserve=reserve, rights=0, rights_price=0
                )
            else:
                if len(values) < 5:
                    continue
                notice, ratio, price, _, effective = values[:5]
                fields = dict(
                    cash=0, bonus=0, reserve=0, rights=ratio, rights_price=price
                )
            effective = pd.to_datetime(effective, errors="coerce")
            notice = pd.to_datetime(notice, errors="coerce")
            if (
                pd.isna(effective)
                or pd.isna(notice)
                or not pd.Timestamp("2006-01-01")
                <= effective
                < pd.Timestamp("2025-01-01")
                or notice > effective
            ):
                continue
            try:
                fields = {k: float(v) for k, v in fields.items()}
            except (ValueError, TypeError):
                continue
            for key in ["cash", "bonus", "reserve", "rights"]:
                fields[key] /= 10
            frames.append(
                dict(
                    instrument_id=code,
                    effective_date=effective.strftime("%Y-%m-%d"),
                    notice_date=notice.strftime("%Y-%m-%d"),
                    source="sina",
                    **fields,
                )
            )
    return frames


def fetch(code):
    path = P / "evidence/sina" / f"{code}.json"
    if path.exists():
        cached = json.loads(path.read_text())
        if cached.get("ok"):
            return cached
    url = f"https://vip.stock.finance.sina.com.cn/corp/go.php/vISSUE_ShareBonus/stockid/{code.split('.')[1]}.phtml"
    error = ""
    for attempt in range(4):
        try:
            with LOCK:
                pause = max(0, LAST[0] + 0.18 - time.monotonic())
                time.sleep(pause)
                LAST[0] = time.monotonic()
            if not hasattr(CLIENT, "session"):
                CLIENT.session = requests.Session()
            response = CLIENT.session.get(url, timeout=25)
            response.raise_for_status()
            response.encoding = "gb18030"
            if "sharebonus_1" not in response.text:
                raise ValueError("Missing dividend table")
            rows = parse_html(response.text, code)
            obj = dict(
                ok=True,
                instrument_id=code,
                url=url,
                response_sha256=hashlib.sha256(response.content).hexdigest(),
                rows=rows,
            )
            write_json(path, obj)
            return obj
        except Exception as exc:
            error = str(exc)
            time.sleep(min(8, 2**attempt))
    obj = dict(ok=False, instrument_id=code, url=url, error=error, rows=[])
    write_json(path, obj)
    return obj


def run():
    import shutil

    (P / "evidence/sina").mkdir(parents=True, exist_ok=True)
    for name in ["dividend_events.parquet", "dividend_manifest.json"]:
        if not (P / "evidence" / name).exists():
            shutil.copy2(PARENT / "evidence" / name, P / "evidence" / name)
    if not (P / "evidence/manual").exists():
        shutil.copytree(PARENT / "evidence/manual", P / "evidence/manual")
    audit = pd.read_csv(PARENT / "action_audit.csv")
    flags = pd.read_parquet(
        PARENT / "history.parquet",
        columns=["security_id", "trade_date", "return_reference_consistent"],
    )
    audit.trade_date = pd.to_datetime(audit.trade_date).astype("datetime64[ns]")
    audit = audit.merge(flags, on=["security_id", "trade_date"], validate="one_to_one")
    selected = audit.loc[
        audit.return_reference_consistent
        & audit.action_evidence.eq("unconfirmed_break"),
        "instrument_id",
    ]
    codes = sorted(set(selected) | {"sh.600519"})
    objects = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for index, obj in enumerate(pool.map(fetch, codes)):
            objects.append(obj)
            if index % 100 == 0:
                print(
                    "Supplemented",
                    index,
                    len(codes),
                    "failures",
                    sum(not x["ok"] for x in objects),
                    flush=True,
                )
    rows = [row for obj in objects for row in obj["rows"]]
    frame = pd.DataFrame(rows).drop_duplicates()
    frame.to_parquet(P / "evidence/supplemental_actions.parquet", index=False)
    write_json(
        P / "evidence/supplement_manifest.json",
        dict(
            parent_evidence_sha256=digest(PARENT / "evidence/dividend_events.parquet"),
            attempted=len(codes),
            completed=sum(x["ok"] for x in objects),
            rows=len(frame),
            holdout_outcomes_accessed=False,
            only_action_metadata_before_2025_retained=True,
            files={f.name: digest(f) for f in (P / "evidence/sina").glob("*.json")},
            source_sha256=digest(Path(__file__)),
        ),
    )
    print("Action supplements ready", len(frame), flush=True)


if __name__ == "__main__":
    run()
