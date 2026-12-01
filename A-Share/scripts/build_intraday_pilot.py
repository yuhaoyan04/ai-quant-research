"""Build a 2024 A-share minute-bar sample and reconcile it to the frozen daily lake."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from time import sleep
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

from quant_research.ingest import ROOT, Lake
from quant_research.panel import instrument_type


REPOSITORY = "OpenFinMind/stock_dataset"
REVISION = "51f2e1ea9c53fa9a8c47412724ff18559440521d"
SOURCE_DIRECTORY = "A股分钟/2000-2024/2024/1分钟"
MARKET_TZ = "Asia/Shanghai"
PRICE_COLUMNS = ["open", "high", "low", "close"]
BAR_FIELDS = {
    "日期": "trade_date", "时间": "bar_end_time", "开盘": "open", "最高": "high",
    "最低": "low", "收盘": "close", "成交量": "volume_lots", "成交额": "amount_cny",
}
DAILY_FIELDS = ["trade_date", *PRICE_COLUMNS, "volume", "amount", "turn", "trade_status",
                "is_st", "quality_status"]
EXPECTED_TIMES = {
    moment.strftime("%H:%M")
    for start, end in [("09:31", "11:30"), ("13:01", "15:00")]
    for moment in pd.date_range(f"2024-01-02 {start}", f"2024-01-02 {end}", freq="min")
}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_inventory(output: Path) -> dict[str, dict]:
    cache = output / f"source_inventory_{REVISION}.json"
    if cache.exists():
        items = json.loads(cache.read_text(encoding="utf-8"))
    else:
        items = []
        url = (f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/{REVISION}/"
               f"{quote(SOURCE_DIRECTORY)}?limit=1000")
        with requests.Session() as session:
            while url:
                response = session.get(url, timeout=(10, 45))
                response.raise_for_status()
                items.extend(response.json())
                url = response.links.get("next", {}).get("url")
        cache.write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        f"{stem[:2]}.{stem[2:]}": item
        for item in items if item["type"] == "file" and item["path"].endswith(".csv")
        for stem in [Path(item["path"]).stem]
    }


def download_csv(item: dict, raw_dir: Path) -> tuple[Path, str]:
    path = raw_dir / Path(item["path"]).name
    expected_hash = item["lfs"]["oid"]
    url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{quote(item['path'])}"
    if path.exists() and file_sha256(path) == expected_hash:
        return path, url
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=(10, 60))
            response.raise_for_status()
            content = response.content
            if len(content) != item["size"] or hashlib.sha256(content).hexdigest() != expected_hash:
                raise ValueError(f"Source size or SHA-256 mismatch for {item['path']}")
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(content)
            temporary.replace(path)
            return path, url
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            sleep(2 ** attempt)
    raise AssertionError("Download retry loop terminated unexpectedly")


def load_bars(path: Path, code: str, calendar_dates: set[str]) -> pd.DataFrame:
    bars = pd.read_csv(path, encoding="utf-8-sig", dtype={"日期": str, "时间": str})
    if set(bars.columns) != set(BAR_FIELDS) or bars.empty:
        raise ValueError(f"Unexpected or empty minute schema for {code}")
    bars = bars.rename(columns=BAR_FIELDS)
    if not bars["bar_end_time"].isin(EXPECTED_TIMES).all():
        raise ValueError(f"Unexpected 1-minute timestamp for {code}")
    if not bars["trade_date"].isin(calendar_dates).all():
        raise ValueError(f"Observed date outside the 2024 exchange calendar for {code}")
    bars["bar_end_at"] = pd.to_datetime(
        bars["trade_date"] + " " + bars.pop("bar_end_time"), format="%Y-%m-%d %H:%M"
    ).dt.tz_localize(MARKET_TZ)
    if bars["bar_end_at"].duplicated().any():
        raise ValueError(f"Duplicate minute bars for {code}")
    numbers = [*PRICE_COLUMNS, "volume_lots", "amount_cny"]
    bars[numbers] = bars[numbers].apply(pd.to_numeric, errors="raise")
    bars["quality_pass"] = (
        np.isfinite(bars[numbers]).all(axis=1)
        & bars[PRICE_COLUMNS].gt(0).all(axis=1)
        & bars[["volume_lots", "amount_cny"]].ge(0).all(axis=1)
        & bars["low"].le(bars[["open", "close"]].min(axis=1))
        & bars["high"].ge(bars[["open", "close"]].max(axis=1))
    )
    bars["volume_shares_est"] = bars["volume_lots"] * 100
    bars.insert(0, "instrument_id", code)
    return bars[["instrument_id", "trade_date", "bar_end_at", *numbers,
                 "volume_shares_est", "quality_pass"]].sort_values("bar_end_at")


def reconcile(bars: pd.DataFrame, daily: pd.DataFrame, next_day: dict[str, str]) -> pd.DataFrame:
    minute = bars.groupby("trade_date").agg(
        bar_count=("bar_end_at", "size"), valid_bar_count=("quality_pass", "sum"),
        minute_open=("open", "first"), minute_high=("high", "max"),
        minute_low=("low", "min"), minute_close=("close", "last"),
        minute_volume_shares_est=("volume_shares_est", "sum"), minute_amount_cny=("amount_cny", "sum"),
    ).reset_index()
    daily = daily.rename(columns={column: f"daily_{column}" for column in DAILY_FIELDS[1:]})
    result = daily.merge(minute, on="trade_date", how="outer", validate="one_to_one", indicator=True)
    result["daily_available_date"] = result["trade_date"].map(next_day)
    result["daily_trade_expected"] = result["daily_trade_status"].eq(1)
    result["bar_count"] = result["bar_count"].fillna(0).astype("int16")
    result["valid_bar_count"] = result["valid_bar_count"].fillna(0).astype("int16")
    result["complete_minute_grid"] = result["valid_bar_count"].eq(len(EXPECTED_TIMES))
    for field in PRICE_COLUMNS:
        result[f"{field}_abs_diff"] = (result[f"minute_{field}"] - result[f"daily_{field}"]).abs()
    result["volume_share_ratio"] = result["minute_volume_shares_est"] / result["daily_volume"].where(
        result["daily_volume"].gt(0)
    )
    result["amount_ratio"] = result["minute_amount_cny"] / result["daily_amount"].where(
        result["daily_amount"].gt(0)
    )
    return result.rename(columns={"_merge": "coverage_status", "daily_turn": "daily_turn_pct"})


def snapshot_coverage(lake: Lake, inventory: dict[str, dict]) -> list[dict]:
    rows = []
    first, last = set(), set()
    union: set[str] = set()
    for path in sorted((lake.curated / "security_snapshot").glob("key=2024-*/data.parquet")):
        ids = pd.read_parquet(path, columns=["instrument_id"])["instrument_id"]
        codes = {code for code in ids if code.startswith(("sh.", "sz.")) and instrument_type(code) == "a_share"}
        if not rows:
            first = codes
        last = codes
        union.update(codes)
        rows.append({"sample": path.parent.name.removeprefix("key="), "securities": len(codes),
                     "securities_with_any_file_in_year": len(codes.intersection(inventory))})
    if not rows:
        raise ValueError("No 2024 weekly security snapshots in the daily lake")
    for name, codes in [("union", union), ("first_minus_last", first - last), ("last_minus_first", last - first)]:
        rows.append({"sample": name, "securities": len(codes),
                     "securities_with_any_file_in_year": len(codes.intersection(inventory))})
    return rows


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(".tmp.parquet")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(path)


def build(lake: Lake, output: Path, codes: list[str]) -> None:
    raw_dir = output / "raw" / "2024" / "1min"
    raw_dir.mkdir(parents=True, exist_ok=True)
    inventory = source_inventory(output)
    calendar = lake.read("calendar", "SSE")
    all_open_days = sorted(calendar.loc[calendar["is_open"].astype(str).eq("1"), "cal_date"].unique())
    next_day = dict(zip(all_open_days[:-1], all_open_days[1:], strict=True))
    days_2024 = {day for day in all_open_days if day.startswith("2024-")}
    if not days_2024 or not days_2024.issubset(next_day):
        raise ValueError("The daily lake calendar must cover 2024 and its next trading day")
    coverage_path = output / "weekly_inventory_coverage.csv"
    pd.DataFrame(snapshot_coverage(lake, inventory)).to_csv(coverage_path, index=False)

    def process(code: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        daily_path = lake.table_path("daily_bars_validated", code)
        daily = pd.read_parquet(daily_path, columns=DAILY_FIELDS)
        daily = daily.loc[daily["trade_date"].isin(days_2024)]
        item = inventory.get(code)
        source = {"instrument_id": code, "source_revision": REVISION, "in_source_inventory": item is not None,
                  "daily_input_sha256": file_sha256(daily_path)}
        if item is None:
            bars = pd.DataFrame(columns=["trade_date", "bar_end_at", "quality_pass", *PRICE_COLUMNS,
                                         "volume_shares_est", "amount_cny"])
        else:
            path, url = download_csv(item, raw_dir)
            bars = load_bars(path, code, days_2024)
            source.update(source_url=url, raw_bytes=item["size"], raw_sha256=item["lfs"]["oid"])
        comparison = reconcile(bars, daily, next_day)
        comparison.insert(0, "instrument_id", code)
        source.update(minute_rows=len(bars), minute_days=int(comparison["bar_count"].gt(0).sum()),
                      daily_active_days=int(comparison["daily_trade_expected"].sum()),
                      missing_active_days=int((comparison["daily_trade_expected"] & comparison["bar_count"].eq(0)).sum()))
        return bars, comparison, source

    with ThreadPoolExecutor(max_workers=5) as pool:
        outputs = list(pool.map(process, codes))
    bars, comparisons, manifests = zip(*outputs, strict=True)
    observed = [frame for frame in bars if not frame.empty]
    if not observed:
        raise ValueError("No requested instruments have a minute file")
    bars_path = output / "bars_1min_2024.parquet"
    reconciliation_path = output / "daily_reconciliation_2024.parquet"
    manifest_path = output / "minute_source_manifest_2024.csv"
    write_parquet(pd.concat(observed, ignore_index=True), bars_path)
    write_parquet(pd.concat(comparisons, ignore_index=True), reconciliation_path)
    pd.DataFrame(manifests).to_csv(manifest_path, index=False)
    metadata = {
        "repository": REPOSITORY, "revision": REVISION, "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "calendar_sha256": file_sha256(lake.table_path("calendar", "SSE")),
        "timezone": MARKET_TZ, "timestamp_semantics": "bar end, earliest market availability proxy",
        "volume_semantics": "vendor lots; estimated shares = lots * 100, reconciled to frozen daily volume",
        "listed_csv_files": len(inventory), "listed_csv_bytes": sum(item["size"] for item in inventory.values()),
        "outputs": {p.name: file_sha256(p) for p in (bars_path, reconciliation_path, manifest_path, coverage_path)},
    }
    (output / "build_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Requested {len(codes)} instruments, loaded {len(observed)} minute files, "
          f"wrote {sum(len(frame) for frame in observed):,} bars to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=ROOT / "config" / "intraday_pilot_2024.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "intraday_pilot")
    parser.add_argument("--lake", type=Path, default=ROOT / "data" / "lake")
    args = parser.parse_args()
    codes = pd.read_csv(args.selection, dtype=str)["instrument_id"].dropna().tolist()
    if not codes or len(codes) != len(set(codes)) or any(
        not code.startswith(("sh.", "sz.")) or instrument_type(code) != "a_share" for code in codes
    ):
        parser.error("Selection must contain unique Shanghai or Shenzhen A-share instrument_id values")
    build(Lake(args.lake), args.output, codes)


if __name__ == "__main__":
    main()
