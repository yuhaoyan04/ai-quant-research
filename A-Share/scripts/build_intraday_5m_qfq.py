"""Build one five-minute panel from aligned historical bars and recent executions."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT

from build_minute_qfq import BASE, DEFAULT as MINUTE_ROOT, PRICE, align, save_json, save_parquet, save_partition_error


DEFAULT = ROOT / "data/processed/intraday_5m_qfq_v1"
DAY_KEYS = ["instrument_id", "trade_date"]
META = ["security_id", "qfq_segment_start_session", "anchor_date", "qfq_multiplier"]
BAR_COLS = [*DAY_KEYS, *META, "timestamp", *PRICE, "shares", "amount"]
SOURCES = ("trades_1m", "bj_5m", "fallback_5m", "fallback_1m", "early_5m", "archive_1m", "early_supplement")
NATIVE_5M = ("early_5m", "bj_5m", "fallback_5m")
SPARSE_SOURCES = ("trades_1m", "fallback_5m")
FALLBACK_PARTITIONS = ("source=fallback_5m", "source=fallback_1m")


def standard_types(frame: pd.DataFrame) -> pd.DataFrame:
    frame["shares"] = frame["shares"].where(np.isfinite(frame["shares"]) & frame["shares"].eq(frame["shares"].round()))
    return frame.astype({"trade_date": "datetime64[ms]", "timestamp": "datetime64[us]", "anchor_date": "datetime64[ms]",
                         "shares": "Int64", "amount": "float64", "qfq_segment_start_session": "int32"})


def collapse(bars: pd.DataFrame, source: str) -> pd.DataFrame:
    bars = bars[BAR_COLS].sort_values([*DAY_KEYS, "timestamp"]).copy()
    if bars.duplicated(["instrument_id", "timestamp"]).any():
        raise ValueError("Duplicate intraday marks in source partition")
    minute = bars["timestamp"].dt.hour * 60 + bars["timestamp"].dt.minute
    trading = minute.between(570, 690) | minute.between(780, 900)
    exact = bars["timestamp"].eq(bars["timestamp"].dt.floor("min"))
    if not (trading & exact).all():
        raise ValueError("Unexpected intraday session timestamp")
    bucket = ((minute + 4) // 5 * 5).mask(minute.isin((570, 780)), minute + 5)
    if source in NATIVE_5M and not bucket.eq(minute).all():
        raise ValueError("Native five-minute file contains nonstandard time marks")
    bars["timestamp"] = bars["trade_date"] + pd.to_timedelta(bucket, unit="min")
    prices = bars[PRICE]
    bars["quote_valid"] = np.isfinite(prices).all(axis=1) & prices.gt(0).all(axis=1)
    bars["trades_valid"] = (np.isfinite(bars[["amount", "shares"]]).all(axis=1) & bars["amount"].ge(0)
                            & bars["shares"].ge(0) & bars["amount"].eq(0).eq(bars["shares"].eq(0)))
    by = bars.groupby([*DAY_KEYS, "timestamp"], sort=False)
    result = by.agg(**{n: (n, "first") for n in META}, open=("open", "first"), high=("high", "max"),
                    low=("low", "min"), close=("close", "last"), quote_valid=("quote_valid", "all"),
                    trades_valid=("trades_valid", "all"), input_bars=("close", "size")).reset_index()
    amounts = by[["shares", "amount"]].sum(min_count=1).reset_index()
    result = result.merge(amounts, on=[*DAY_KEYS, "timestamp"], sort=False, validate="one_to_one")
    expected = np.ones(len(result), dtype=np.int64) if source in NATIVE_5M else np.full(len(result), 5)
    if source in ("archive_1m", "fallback_1m"):
        expected += (result["timestamp"].dt.hour.eq(9) & result["timestamp"].dt.minute.eq(35)).to_numpy()
    # The archive can optionally contain an explicit 13:00 mark, grouped into 13:05.
    expected += (result["timestamp"].dt.strftime("%H:%M").eq("13:05") & result["input_bars"].eq(6)).to_numpy()
    result["complete_grid"] = (pd.Series(pd.NA, index=result.index, dtype="boolean") if source in SPARSE_SOURCES
                               else result["input_bars"].eq(expected).astype("boolean"))
    for col in PRICE:
        result[f"qfq_{col}"] = result[col] * result["qfq_multiplier"]
    lag = result.groupby(DAY_KEYS, sort=False)["timestamp"].diff().eq(pd.Timedelta(minutes=5))
    prior = result.groupby(DAY_KEYS, sort=False)["qfq_close"].shift()
    previous_valid = result.groupby(DAY_KEYS, sort=False)["quote_valid"].shift().eq(True)
    result["return_5m"] = (result["qfq_close"] / prior - 1).where(lag & result["quote_valid"] & previous_valid)
    return standard_types(result)


def collapse_partition(bars: pd.DataFrame, source: str) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    try:
        return collapse(bars, source), None
    except ValueError:
        time = bars["timestamp"]
        clock = time.dt.hour * 60 + time.dt.minute
        valid_clock = (clock.between(570, 690) | clock.between(780, 900)) & time.eq(time.dt.floor("min"))
        if source in NATIVE_5M:
            valid_clock &= clock.mod(5).eq(0) & ~clock.isin([570, 780])
        duplicates = bars.duplicated(["instrument_id", "timestamp"], keep=False)
        bad_days = bars.loc[~valid_clock | duplicates, DAY_KEYS].drop_duplicates()
        if bad_days.empty:
            raise
        reject = pd.MultiIndex.from_frame(bars[DAY_KEYS]).isin(pd.MultiIndex.from_frame(bad_days))
        if reject.all():
            raise
        return collapse(bars.loc[~reject], source), bad_days


def quote_endpoints(bars: pd.DataFrame, audit: pd.DataFrame, sparse: bool, *,
                    allow_daily_difference: bool = False) -> pd.DataFrame:
    keys = DAY_KEYS
    clock = bars["timestamp"].dt.hour * 60 + bars["timestamp"].dt.minute
    by = bars.groupby(keys, sort=False)
    out = by.agg(multiplier=("qfq_multiplier", "first"), bars_present=("timestamp", "size")).reset_index()
    columns = [*keys, "share_relative_error", "amount_relative_error"]
    audit = audit[columns].copy()
    audit["trade_date"] = audit["trade_date"].astype(out["trade_date"].dtype)
    out = out.merge(audit, on=keys, validate="one_to_one", how="left")
    out["daily_volume_compatible"] = (out["share_relative_error"].abs().le(0.005)
                                      & out["amount_relative_error"].abs().le(0.005))
    window_ok = bars["complete_grid"].fillna(sparse)
    near = bars.loc[clock.eq(895) & bars["quote_valid"] & window_ok, [*keys, "qfq_close"]]
    out = out.merge(near.rename(columns={"qfq_close": "preclose1455"}), how="left", on=keys, validate="one_to_one")
    if sparse and not allow_daily_difference:
        out["preclose1455"] = out["preclose1455"].where(out["daily_volume_compatible"])
    tail = bars.loc[clock.isin((895, 900)), [*keys, "shares", "amount", "trades_valid"]].copy()
    tail["usable"] = tail["trades_valid"] & window_ok.loc[tail.index]
    grouped = tail.groupby(keys).agg(tail_bars=("usable", "size"), usable=("usable", "all"),
                                     shares=("shares", "sum"), amount=("amount", "sum")).reset_index()
    out = out.merge(grouped, how="left", on=keys, validate="one_to_one")
    windows_observed = out["tail_bars"].eq(2) | (sparse & out["daily_volume_compatible"])
    valid = (out["usable"].eq(True) & out["shares"].gt(0) & out["amount"].gt(0)
             & (out["daily_volume_compatible"] | allow_daily_difference) & windows_observed)
    out["tail_vwap"] = (out["amount"] / out["shares"] * out["multiplier"]).where(valid)
    return out[[*keys, "preclose1455", "tail_vwap", "bars_present", "daily_volume_compatible",
                "share_relative_error", "amount_relative_error"]]


def ready(root: Path, latest: Path, source: str, candidate: Path | None = None):
    folder = candidate or (latest if source == "trades_1m" else root / f"minute/source={source}")
    for receipt in sorted(folder.glob("**/manifest.json")):
        info = json.loads(receipt.read_text())
        yield receipt.parent, receipt.parent.relative_to(folder), info


def active_upstreams(minute: Path, latest: Path) -> bool:
    return any(p.exists() for p in (minute / ".build.lock", latest / ".build.lock",
                                   minute / "minute/source=early_supplement/.build.lock",
                                   minute / "minute/source=bj_5m/.build.lock",
                                   minute / "minute/source=fallback_5m/.build.lock",
                                   minute / "minute/source=fallback_1m/.build.lock"))


def coverage_by_year(minute: Path, aligned: pd.DataFrame) -> list[dict]:
    groups = ["year", "exchange"]
    aligned = aligned.assign(year=aligned["trade_date"].dt.year, exchange=aligned["instrument_id"].str[:2])
    actual = aligned.groupby(groups, sort=False).agg(
        with_bars=("instrument_id", "size"), preclose1455=("preclose1455", "count"), tail_vwap=("tail_vwap", "count"))
    expected = []
    for part in sorted(minute.glob("daily/year=*/data.parquet")):
        year = int(part.parent.name.removeprefix("year="))
        daily = pq.ParquetFile(part).read(columns=["instrument_id"]).to_pandas()
        expected.append(daily.assign(year=year, exchange=daily["instrument_id"].str[:2])
                        .groupby(groups)["instrument_id"].size())
    daily = pd.concat(expected).rename("expected_stock_days").to_frame()
    coverage = daily.join(actual, how="left").fillna(0).reset_index()
    coverage = coverage.astype({col: "int64" for col in ("with_bars", "preclose1455", "tail_vwap")})
    coverage["missing_stock_days"] = coverage["expected_stock_days"] - coverage["with_bars"]
    if coverage["missing_stock_days"].lt(0).any():
        raise ValueError("Five-minute coverage exceeds the daily reference")
    return coverage.to_dict("records")


def publish_endpoints(output: Path, minute: Path, qfq_hash: str, name: str, counts: dict, *, working: bool = False) -> None:
    parts = []
    fallback = {source: [] for source in FALLBACK_PARTITIONS}
    for receipt in sorted(output.glob("audit/source=*/**/manifest.json")):
        endpoints = pd.read_parquet(receipt.parent / "endpoints.parquet", columns=[*DAY_KEYS, "preclose1455", "tail_vwap"])
        source = receipt.relative_to(output).parts[1]
        (fallback[source] if working and source in fallback else parts).append(endpoints)
    partitions = len(parts) + sum(map(len, fallback.values()))
    if not partitions:
        return
    groups = [pd.concat(group, ignore_index=True) for group in [parts, *fallback.values()] if group]
    if any(group.duplicated(DAY_KEYS).any() for group in groups):
        raise ValueError("Five-minute shards from the same priority group overlap by security-day")
    aligned = pd.concat(groups, ignore_index=True).drop_duplicates(DAY_KEYS) if len(groups) > 1 else groups[0]
    coverage = coverage_by_year(minute, aligned)
    prices = aligned.dropna(subset=["preclose1455", "tail_vwap"], how="all")
    path = output / name
    save_parquet(path, prices)
    save_json(path.with_suffix(".json"), {"qfq_manifest_sha256": qfq_hash, "frequency_minutes": 5,
              "sha256": sha256_file(path), "partitions": partitions, "covered_stock_days": len(prices),
              "sources": counts, "coverage_by_year_exchange": coverage,
              "non_null": {col: int(prices[col].notna().sum()) for col in ("preclose1455", "tail_vwap")}})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minute", type=Path, default=MINUTE_ROOT)
    parser.add_argument("--latest", type=Path, default=BASE / "minute_latest_2026_v1")
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--limit-per-source", type=int)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--publish", action="store_true", help="publish the canonical endpoint and coverage manifests in one pass")
    parser.add_argument("--candidate", type=Path, help="align a staged fallback archive in a separate output directory")
    parser.add_argument("--candidate-source", choices=("fallback_5m", "fallback_1m", "early_5m", "early_supplement", "bj_5m", "trades_1m"),
                        default="fallback_5m")
    args = parser.parse_args()
    if args.limit_per_source and (args.follow or args.publish):
        parser.error("Partition limits are only available for previews")
    if args.candidate and (args.output == DEFAULT or args.publish or args.follow):
        parser.error("Candidates require a separate output directory and a one-pass build")
    args.output.mkdir(parents=True, exist_ok=True)
    qfq = json.loads((args.minute / "daily_manifest.json").read_text())["upstream_manifest_sha256"]
    with exclusive_lock(args.output / ".build.lock"):
        identity = args.output / "settings.json"
        if identity.exists() and json.loads(identity.read_text())["qfq_manifest_sha256"] != qfq:
            raise ValueError("Five-minute dataset belongs to another daily snapshot")
        save_json(identity, {"frequency_minutes": 5, "qfq_manifest_sha256": qfq, "bar_timestamp": "session-local end",
                             "tail_vwap": "(14:50,15:00]", "daily_amount_and_volume_tolerance": 0.005})
        counts = {}
        sources = (args.candidate_source,) if args.candidate else SOURCES
        for source in sources:
            finished = [json.loads(p.read_text()) for p in args.output.glob(f"audit/source={source}/**/manifest.json")]
            counts[source] = {k: sum(d[k] for d in finished) for k in ("rows", "stock_days", "preclose1455", "tail_vwap")}
            counts[source]["partitions"] = len(finished)
        while True:
            was_working = args.follow and active_upstreams(args.minute, args.latest)
            more_ready = False
            for source in sources:
                new = 0
                is_trade_archive = source == "trades_1m" and args.candidate is None
                sparse = source in SPARSE_SOURCES
                for origin, key, receipt in ready(args.minute, args.latest, source, args.candidate):
                    dest = args.output / f"bars/source={source}" / key
                    info_path = args.output / f"audit/source={source}" / key
                    done = info_path / "manifest.json"
                    error = info_path / "error.json"
                    digest = receipt["files"]["minutes.parquet"] if is_trade_archive else receipt["input_digest"]
                    if done.exists():
                        if json.loads(done.read_text())["source_digest"] != digest:
                            if not error.exists() or json.loads(error.read_text())["input_digest"] != digest:
                                save_partition_error(error, digest, f"Changed minute source: {origin}")
                        continue
                    if error.exists() and json.loads(error.read_text())["input_digest"] == digest:
                        continue
                    try:
                        if is_trade_archive:
                            day = pd.Timestamp(key.name)
                            daily = pq.read_table(args.minute / f"daily/year={day.year}/data.parquet",
                                                  filters=[("trade_date", "=", day)], columns=[*DAY_KEYS, *META,
                                                  "close", "volume", "amount"]).to_pandas(date_as_object=False)
                            minute, audit = align(pd.read_parquet(origin / "minutes.parquet"), daily, 1, sparse=True)
                        else:
                            minute = pd.read_parquet(origin / "bars.parquet", columns=BAR_COLS)
                            audit = pd.read_parquet(origin / "endpoints.parquet", columns=[*DAY_KEYS,
                                                    "share_relative_error", "amount_relative_error"])
                        five, rejected = collapse_partition(minute, source)
                        endpoints = quote_endpoints(five, audit, sparse)
                    except (ValueError, OSError, KeyError, TypeError) as exc:
                        save_partition_error(error, digest, f"{type(exc).__name__}: {exc}")
                        continue
                    q = {"rows": len(five), "stock_days": len(endpoints),
                         "preclose1455": int(endpoints["preclose1455"].notna().sum()),
                         "tail_vwap": int(endpoints["tail_vwap"].notna().sum())}
                    save_parquet(dest / "data.parquet", five)
                    save_parquet(info_path / "endpoints.parquet", endpoints)
                    if rejected is not None:
                        save_parquet(info_path / "rejected_stock_days.parquet", rejected)
                    save_json(done, {**q, "source_digest": digest, "bars_sha256": sha256_file(dest / "data.parquet"),
                                     "endpoints_sha256": sha256_file(info_path / "endpoints.parquet"),
                                     "rejected_stock_days": len(rejected) if rejected is not None else 0})
                    error.unlink(missing_ok=True)
                    for col, value in q.items():
                        counts[source][col] += value
                    counts[source]["partitions"] += 1
                    new += 1
                    if new % 25 == 0 or sparse:
                        save_json(args.output / "progress.json", {"state": "building", "sources": counts})
                        print(source, counts[source], flush=True)
                    if args.limit_per_source and new >= args.limit_per_source:
                        break
                    if args.follow and new >= 100:
                        more_ready = True
                        break
            working = args.follow and active_upstreams(args.minute, args.latest)
            if not was_working and not working and not more_ready:
                if not args.candidate:
                    publish_endpoints(args.output, args.minute, qfq,
                                      "endpoints.parquet" if args.follow or args.publish else "preview_endpoints.parquet", counts, working=True)
                save_json(args.output / "progress.json", {"state": "pass_finished", "sources": counts})
                break
            save_json(args.output / "progress.json", {"state": "building", "sources": counts})
            if working and not more_ready:
                time.sleep(30)


if __name__ == "__main__":
    main()
