"""Build a BSE daily supplement using historical and current security lists."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from time import sleep

import pandas as pd
import requests

from quant_research.ingest import ROOT, Lake


MARKET = "https://www.lvzen.top/bse-market.php"
COVERAGE = "https://huggingface.co/datasets/neigezhu/china-a-share-1min-ohlcv/resolve/main/viewer/instrument_coverage.parquet"
MINUTE = "https://huggingface.co/datasets/neigezhu/china-a-share-1min-ohlcv/resolve/ba589a11534825044fe5a6b84838f50ba8d8d188/"
SOHU = "https://q.stock.sohu.com/hisHq"
SINA = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
OPENING = "2021-11-15"
CODE_CHANGE = "2025-10-09"
HIST_FIELDS = ["trade_date", "open", "close", "change", "pct_chg", "low", "high", "lots", "amount_10k", "turn"]


def get(url: str, params: dict | None = None) -> requests.Response:
    for attempt in range(3):
        try:
            response = requests.get(url, params=params, timeout=(9, 35))
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 2:
                raise
            sleep(2 ** attempt)
    raise AssertionError("Unreachable request retry state")


def security_list(output: Path) -> pd.DataFrame:
    reference = output / "hf_instrument_coverage.parquet"
    if not reference.is_file():
        response = get(COVERAGE)
        reference.write_bytes(response.content)
    history = pd.read_parquet(reference)
    history = history.loc[history["exchange"].eq("BJ"),
                          ["symbol", "listing_date", "delisting_date", "universe_status"]]
    page = 1
    current: set[str] = set()
    while True:
        html = get(MARKET, {"sort": "code", "order": "asc", "page": page}).text
        (output / f"market_page_{page}.html").write_text(html, encoding="utf-8")
        expected = re.search(r"共\s+(\d+)\s+只", html)
        codes = set(re.findall(r'class="quote-code"[^>]*><a href="/stock/(920\d{3})\.html"', html))
        if expected is None or not codes or current & codes:
            raise ValueError(f"Unexpected BSE market listing page {page}")
        current.update(codes)
        if len(current) >= int(expected[1]):
            if len(current) != int(expected[1]):
                raise ValueError("BSE listing pages disagree with reported total")
            break
        page += 1
    union = pd.DataFrame({"symbol": sorted(current | set(history["symbol"]))})
    union["currently_listed"] = union["symbol"].isin(current)
    return union.merge(history, on="symbol", how="left", validate="one_to_one")


def load_bars(row, end: str, cache: Path) -> tuple[pd.DataFrame, str, dict]:
    code = row.symbol
    start = max(OPENING, row.listing_date.isoformat() if pd.notna(row.listing_date) else OPENING)
    last = min(end, row.delisting_date.isoformat() if pd.notna(row.delisting_date) else end)
    params = {"code": f"cn_{code}", "start": start.replace("-", ""), "end": last.replace("-", ""),
              "stat": 1, "order": "D", "period": "d", "rt": "jsonp"}
    path = cache / f"{code}_{last}.json"
    source = "sohu_bse"
    if path.exists():
        body = path.read_bytes()
    else:
        try:
            body = get(SOHU, params).content
        except requests.RequestException:
            body = b""
        if body:
            path.write_bytes(body)
    try:
        text = body.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = body.decode("gb18030")
    collection = re.search(r"\[.*\]", text, flags=re.DOTALL)
    data = json.loads(collection[0]) if collection else []
    rows = data[0].get("hq", []) if data else []
    if rows:
        frame = pd.DataFrame([values[:len(HIST_FIELDS)] for values in rows], columns=HIST_FIELDS)
        for column in ["pct_chg", "turn"]:
            frame[column] = frame[column].str.rstrip("%")
        for column in HIST_FIELDS[1:]:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame["volume"] = (frame.pop("lots") * 100).round().astype("Int64")
        frame["amount"] = frame.pop("amount_10k") * 10_000
        ref = frame["close"] - frame.pop("change")
        implied = (frame["close"] / ref - 1) * 100
        frame["pre_close"] = ref.where(ref.gt(0) & implied.sub(frame["pct_chg"]).abs().le(0.05))
    else:
        source = "sina_bse"
        response = get(SINA, {"symbol": f"bj{code}", "scale": 240, "ma": "no", "datalen": 1600})
        body = response.content
        frame = pd.DataFrame(response.json() or [])
        if frame.empty:
            return frame, source, {"instrument_id": f"bj.{code}", "source": source, "status": "empty"}
        path = cache / f"{code}_{last}_sina.json"
        path.write_bytes(body)
        frame = frame.rename(columns={"day": "trade_date"})
        frame["volume"] = pd.to_numeric(frame["volume"], errors="raise").astype("Int64")
        for column in ["open", "close", "low", "high"]:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame = frame.loc[frame["trade_date"].between(start, last)].sort_values("trade_date").copy()
    if frame["trade_date"].duplicated().any():
        raise ValueError(f"Duplicate history date for {code}")
    frame["instrument_id"] = f"bj.{code}"
    frame["ticker_at_trade_date"] = code
    if code.startswith("920") and start < "2024-05-30":
        frame.loc[frame["trade_date"].lt(CODE_CHANGE), "ticker_at_trade_date"] = None
    frame["adjustflag"] = "3"
    frame["trade_status"] = frame["volume"].gt(0).astype("Int8")
    valid = (frame[["open", "high", "low", "close"]].gt(0).all(axis=1)
             & frame["high"].ge(frame[["open", "close"]].max(axis=1))
             & frame["low"].le(frame[["open", "close"]].min(axis=1)) & frame["volume"].ge(0))
    frame["quality_status"] = "warn"
    frame["quality_flags"] = "missing_historical_st_status"
    frame.loc[~valid.fillna(False), ["quality_status", "quality_flags"]] = ["fail", "invalid_bar"]
    return frame, source, {"instrument_id": f"bj.{code}", "source": source,
                           "status": "ok" if len(frame) else "empty", "rows": len(frame),
                           "first": frame["trade_date"].min() if len(frame) else None,
                           "last": frame["trade_date"].max() if len(frame) else None,
                           "raw_sha256": hashlib.sha256(body).hexdigest()}


def capture(output: Path, end: str, retry_missing: bool = False) -> None:
    references = output / "bse_sources"
    references.mkdir(parents=True, exist_ok=True)
    cache = references / "raw"
    cache.mkdir(exist_ok=True)
    lake = Lake(output / "source_lake")
    security_path = output / "bse_security_reference.csv"
    report_path = output / "bse_source_coverage.csv"
    if retry_missing:
        universe = pd.read_csv(security_path, dtype={"symbol": str})
        for column in ["listing_date", "delisting_date"]:
            universe[column] = pd.to_datetime(universe[column], errors="coerce").dt.date
        previous = pd.read_csv(report_path)
        missing = previous.loc[previous["status"].ne("ok"), "instrument_id"].str[3:]
        universe = universe.loc[universe["symbol"].isin(missing)]
    else:
        universe = security_list(references)
        universe.to_csv(security_path, index=False)
        previous = pd.DataFrame()
    print(f"BSE reference: {len(universe):,} requested codes, {int(universe['currently_listed'].sum()):,} current", flush=True)

    def process(row):
        try:
            return load_bars(row, end, cache)
        except (requests.RequestException, ValueError, KeyError) as error:
            return pd.DataFrame(), "unavailable", {"instrument_id": f"bj.{row.symbol}", "status": "error",
                                                  "error": str(error)}

    records = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for row, (frame, source, record) in zip(universe.itertuples(), pool.map(process, universe.itertuples()), strict=True):
            if not frame.empty:
                frame["vendor_source"] = source
                if retry_missing:
                    old = lake.read("daily_bars_bse_validated", f"bj.{row.symbol}")
                    if not old.empty:
                        frame = pd.concat([old, frame], ignore_index=True).drop_duplicates("trade_date", keep="last")
                        frame = frame.sort_values("trade_date")
                        record.update(rows=len(frame), first=frame["trade_date"].min(), last=frame["trade_date"].max())
                lake.write("daily_bars_bse_validated", frame, key=f"bj.{row.symbol}", source=source,
                           request={"end": end, "raw_sha256": record["raw_sha256"]})
            records.append(record)
            if len(records) % 50 == 0:
                print(f"BSE downloads processed: {len(records)}/{len(universe)}", flush=True)
    report = pd.DataFrame(records)
    if retry_missing and not report.empty:
        successful = report.loc[report["status"].eq("ok")]
        report = pd.concat([previous.loc[~previous["instrument_id"].isin(successful["instrument_id"])], successful])
    if report.empty:
        return
    report.sort_values("instrument_id").to_csv(report_path, index=False)
    print(report["status"].value_counts().to_dict(), flush=True)


def recover_from_minutes(output: Path, end: str) -> None:
    root = output / "bse_sources"
    lake = Lake(output / "source_lake")
    report_path = output / "bse_source_coverage.csv"
    report = pd.read_csv(report_path, dtype={"first": str, "last": str}).set_index("instrument_id")
    inventory = pd.read_parquet(root / "hf_instrument_coverage.parquet")
    inventory = inventory.loc[inventory["exchange"].eq("BJ")].set_index("symbol")
    for code in report.index[report["status"].ne("ok")]:
        ticker = code.split(".")[1]
        if ticker not in inventory.index:
            continue
        item = inventory.loc[ticker]
        path = root / f"{ticker}_minute.parquet"
        url = MINUTE + item["file"]
        if not path.exists():
            path.write_bytes(get(url).content)
        minute = pd.read_parquet(path).sort_values("timestamp")
        minute["trade_date"] = minute["timestamp"].dt.strftime("%Y-%m-%d")
        start = max(OPENING, item["listing_date"].isoformat() if pd.notna(item["listing_date"]) else OPENING)
        minute = minute.loc[minute["trade_date"].between(start, min(end, "2026-08-06"))]
        daily = minute.groupby("trade_date", as_index=False).agg(
            open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
            volume=("volume", "sum"), amount=("turnover", "sum"), bars=("timestamp", "size"),
        )
        daily = daily.loc[daily["bars"].eq(241)]
        if daily.empty:
            continue
        for field in ["open", "high", "low", "close"]:
            daily[field] = daily[field].round(3)
        source = "neigezhu_bse_minute_aggregate"
        daily = daily.assign(instrument_id=code, ticker_at_trade_date=ticker, adjustflag="3",
                             trade_status=daily["volume"].gt(0).astype("Int8"), quality_status="warn",
                             quality_flags="minute_aggregate_missing_st_and_turnover", vendor_source=source)
        if ticker.startswith("920") and start < "2024-05-30":
            daily.loc[daily["trade_date"].lt(CODE_CHANGE), "ticker_at_trade_date"] = None
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lake.write("daily_bars_bse_validated", daily, key=code, source=source,
                   request={"url": url, "raw_sha256": digest, "expected_bars_per_day": 241})
        report.loc[code, ["source", "status", "rows", "first", "last", "raw_sha256"]] = [
            source, "partial_minute_backfill", len(daily), daily["trade_date"].min(), daily["trade_date"].max(), digest,
        ]
    report.to_csv(report_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "a_share_full")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--minute-fallback", action="store_true", help="try minute archives for failed symbols")
    modes.add_argument("--retry-missing", action="store_true", help="retry brokerage daily data for incomplete symbols")
    args = parser.parse_args()
    if args.minute_fallback:
        recover_from_minutes(args.output, args.end.isoformat())
    else:
        capture(args.output, args.end.isoformat(), args.retry_missing)


if __name__ == "__main__":
    main()
