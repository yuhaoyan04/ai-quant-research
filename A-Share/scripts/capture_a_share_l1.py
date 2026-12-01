"""Save the latest published five-level Tencent quote for each daily-universe code."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from time import sleep

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
SERVICE = "https://qt.gtimg.cn/q="
BASE_FIELDS = {3: "close", 4: "pre_close", 5: "open", 6: "volume_lots", 33: "high", 34: "low", 38: "turn"}
BOOK_FIELDS = {
    base + 2 * level + part: f"{side}_{kind}{level + 1}"
    for side, base in (("bid", 9), ("ask", 19))
    for level in range(5)
    for part, kind in ((0, "px"), (1, "lots"))
}


def read_batch(codes: list[str], raw: Path) -> tuple[list[dict], dict]:
    tickers = ",".join(code.replace(".", "") for code in codes)
    for attempt in range(3):
        try:
            response = requests.get(SERVICE + tickers, headers={"Referer": "https://gu.qq.com/"}, timeout=(10, 40))
            response.raise_for_status()
            break
        except requests.RequestException as error:
            if attempt == 2:
                return [], {"requested": len(codes), "received": 0, "error": str(error)}
            sleep(2 ** attempt)
    body = response.content
    fingerprint = hashlib.sha256(body).hexdigest()
    (raw / f"{fingerprint}.txt").write_bytes(body)
    records = []
    for ticker, payload in re.findall(r'v_([a-z]{2}\d{6})="([^"]+)"', body.decode("gb18030")):
        code = f"{ticker[:2]}.{ticker[2:]}"
        values = payload.split("~")
        if len(values) < 39 or code not in codes or values[2] != ticker[2:]:
            continue
        row = {"instrument_id": code, "name": values[1], "vendor_quote_time": values[30]}
        row.update({name: values[index] for index, name in {**BASE_FIELDS, **BOOK_FIELDS}.items()})
        packed = values[35].split("/")
        row["amount"] = packed[2] if len(packed) == 3 else None
        records.append(row)
    return records, {"requested": len(codes), "received": len(records), "sha256": fingerprint}


def capture(root: Path, day: str) -> None:
    daily = root / "source_lake" / "curated" / "daily_bars_market_validated" / f"key={day}" / "data.parquet"
    mainland = pd.read_parquet(daily, columns=["instrument_id"])
    bse = pd.read_csv(root / "bse_security_reference.csv", dtype={"symbol": str})
    known = sorted(set(mainland["instrument_id"]) | {f"bj.{c}" for c in bse.loc[bse["currently_listed"], "symbol"]})
    destination = root / "latest_five_level" / f"date={day.replace('-', '')}"
    raw = destination / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    batches = [known[start:start + 70] for start in range(0, len(known), 70)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda values: read_batch(values, raw), batches))
    frame = pd.DataFrame(row for records, _ in results for row in records)
    if frame.empty or frame["instrument_id"].duplicated().any():
        raise ValueError("Missing or duplicate five-level quote keys")
    clock = pd.to_datetime(frame.pop("vendor_quote_time"), format="%Y%m%d%H%M%S", errors="coerce")
    frame["quote_at"] = clock.dt.tz_localize("Asia/Shanghai")
    frame["trade_date"] = clock.dt.strftime("%Y-%m-%d")
    frame = frame.loc[frame["trade_date"].eq(day)].copy()
    if frame.empty:
        raise ValueError(f"Tencent no longer serves quotes for requested session {day}")
    for field in [*BASE_FIELDS.values(), *BOOK_FIELDS.values(), "amount"]:
        frame[field] = pd.to_numeric(frame[field], errors="coerce")
    frame = frame.sort_values("instrument_id")
    parquet = destination / "data.parquet"
    temp = parquet.with_suffix(".tmp.parquet")
    frame.to_parquet(temp, compression="zstd", index=False)
    temp.replace(parquet)
    missing = sorted(set(known) - set(frame["instrument_id"]))
    meta = {"trade_date": day, "pulled_at_utc": datetime.now(timezone.utc).isoformat(), "source": SERVICE,
            "rows": len(frame), "requested": len(known), "missing_or_stale": missing,
            "sha256": hashlib.sha256(parquet.read_bytes()).hexdigest(), "batches": [info for _, info in results]}
    (destination / "source.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"{day}: {len(frame):,} same-date five-level quotes from {len(known):,} requested codes", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=date.fromisoformat, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "a_share_full")
    args = parser.parse_args()
    capture(args.output, args.date.isoformat())


if __name__ == "__main__":
    main()
