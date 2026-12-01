"""Validate or download exact month-end weights with an authorized Tushare token."""

import argparse
import getpass
import json
import os
import sys
import time
from datetime import datetime, timezone
from urllib.request import Request, urlopen

import pandas as pd

from build_rebalance_inputs import INDICES, PROJECT

API = "https://api.tushare.pro"
DATA = PROJECT / "data" / "rebalance" / "20261125"
SYMBOLS = {
    "000300": ("000300.SH", "399300.SZ"),
    "000852": ("000852.SH", "399852.SZ"),
    "000688": ("000688.SH",),
}
FIELDS = ("index_code", "con_code", "trade_date", "weight")


def fetch_month(token: str, index_code: str, day: str) -> dict | None:
    expected = INDICES[index_code][1]
    for symbol in SYMBOLS[index_code]:
        time.sleep(0.4)
        month_start = day[:7].replace("-", "") + "01"
        exact = day.replace("-", "")
        body = json.dumps({
            "api_name": "index_weight",
            "token": token,
            "params": {"index_code": symbol, "start_date": month_start, "end_date": exact},
            "fields": ",".join(FIELDS),
        }).encode()
        request = Request(API, data=body, headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=20) as response:
            payload = json.load(response)
        if payload.get("code") == 2002:
            raise PermissionError("Tushare denied index_weight access. Check the account's API permissions.")
        if payload.get("code") != 0:
            raise ValueError(f"Tushare index_weight returned status {payload.get('code')}")
        data = payload.get("data")
        if not data or not data["items"]:
            continue
        if set(data["fields"]) != set(FIELDS):
            raise ValueError(f"Unexpected response fields for {symbol}")
        names = [data["fields"].index(field) for field in FIELDS]
        rows = [[row[i] for i in names] for row in data["items"]]
        rows = [row for row in rows if row[0] == symbol and str(row[2]) == exact]
        if len(rows) != expected or len({row[1] for row in rows}) != expected:
            continue
        weights = [float(row[3]) for row in rows]
        if not all(0 < weight <= 100 for weight in weights) or abs(sum(weights) - 100) > 0.1:
            continue
        rows = [[str(row[0]), str(row[1]), str(row[2]), weight] for row, weight in zip(rows, weights)]
        return {"index_code": index_code, "weight_as_of": day, "provider_symbol": symbol,
                "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                "fields": FIELDS, "items": rows}
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true", help="Check one month for all three indices.")
    parser.add_argument("--date", default="2025-12-31", help="Exact trading month-end for --probe.")
    args = parser.parse_args()
    token = os.environ.get("TUSHARE_TOKEN", "").strip()
    if not token and sys.stdin.isatty():
        token = getpass.getpass("Tushare Token（输入不回显）: ").strip()
    if not token:
        parser.error("Set TUSHARE_TOKEN or run from an interactive terminal.")

    schedule = pd.read_csv(DATA / "rebalance_calendar.csv", dtype={"index_code": str})
    if args.probe:
        schedule = schedule.loc[schedule["signal_date"].eq(args.date)]
    else:
        schedule = schedule.loc[schedule["exact_weight_rows"].eq(0)]
    if schedule.empty:
        print("No matching unfinished rebalance dates.")
        return int(args.probe)

    target = DATA / "tushare"
    missing = 0
    for row in schedule.itertuples(index=False):
        path = target / f"{row.index_code}-{row.signal_date}.json"
        if path.exists() and not args.probe:
            continue
        try:
            snapshot = fetch_month(token, row.index_code, row.signal_date)
        except (PermissionError, OSError, ValueError) as exc:
            print(f"{row.index_code} {row.signal_date}: {exc}", file=sys.stderr)
            return 2
        if snapshot is None:
            print(f"{row.index_code} {row.signal_date}: no complete snapshot with the exact date")
            missing += 1
            continue
        print(f"{row.index_code} {row.signal_date}: {len(snapshot['items'])} validated rows", flush=True)
        if not args.probe:
            target.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".partial")
            temporary.write_text(json.dumps(snapshot, ensure_ascii=False) + "\n", encoding="utf-8")
            temporary.rename(path)
    return int(bool(missing))


if __name__ == "__main__":
    raise SystemExit(main())
