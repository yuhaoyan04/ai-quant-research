"""Scheduled 1-/5-session labels at the open, close, and observed tail prices."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from quant_research.daily_label_candidates import KEYS, PRICES
from quant_research.daily_pit import checked_hash
from quant_research.daily_qfq import DEFAULT_OUTPUT as ORIGINAL_QFQ
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT


VERSION = "daily_execution_labels_v2"
PROCESSED = ORIGINAL_QFQ.parent
QFQ = PROCESSED / "daily_qfq_rebuilt_v1"
FACTORS = PROCESSED / "daily_factors_v5"
DEFAULT_OUTPUT = PROCESSED / VERSION
FALLBACK_VERSION = "daily_execution_labels_v3"
MINUTE_VERSION = "daily_execution_labels_v4"
FIVE_MINUTE_VERSION = "daily_execution_labels_v5"
HORIZONS = (1, 5)
LAGS = (1, 2, 6)
LABELS = {f"{price}{n}d": (price, 1, price, 1 + n)
          for price in ("open", "close", "auction", "tail_vwap") for n in HORIZONS}
LABELS.update(signal_close1d=("close", 0, "close", 1),
              overnight_to_entry=("close", 0, "open", 1), intraday_t1=("open", 1, "close", 1))
DAILY_FALLBACKS = {f"{name}{n}d": (buy, 1, sell, 1 + n)
                   for name, buy, sell in (("open_to_close", "open", "close"),
                                           ("daily_vwap", "daily_vwap", "daily_vwap")) for n in HORIZONS}
NEAR_CLOSE_LABELS = {f"preclose1455_{n}d": ("preclose1455", 1, "preclose1455", 1 + n) for n in HORIZONS}
TAIL_BAR_ENDS = {"145500000", "150000000"}


def tail_prices(path: Path) -> pd.DataFrame:
    bars = pd.read_parquet(path)
    keys = ["instrument_id", "trade_date"]
    if (bars[[*keys, "bar_end", "shares", "amount"]].isna().any().any()
            or not set(bars["bar_end"]).issubset(TAIL_BAR_ENDS)
            or bars.duplicated([*keys, "bar_end"]).any()
            or not np.isfinite(bars[["shares", "amount"]]).all().all()
            or bars[["shares", "amount"]].lt(0).any().any()
            or bars["shares"].eq(0).ne(bars["amount"].eq(0)).any()):
        raise ValueError("Invalid 5-minute VWAP inputs")
    grouped = bars.groupby(keys, sort=False).agg(bars=("bar_end", "size"), shares=("shares", "sum"),
                                                amount=("amount", "sum"))
    complete = grouped.loc[grouped["bars"].eq(2) & grouped["shares"].gt(0) & grouped["amount"].gt(0)].copy()
    complete["tail_vwap"] = complete["amount"] / complete["shares"]
    return complete.reset_index()[[*keys, "tail_vwap"]]


def align_prices(data: pa.Table, open_dates: np.ndarray, quotes: pd.DataFrame | None, field: str) -> np.ndarray:
    result = np.full(len(data), np.nan)
    if quotes is None or quotes.empty:
        return result
    symbols = pd.Index(data["instrument_id"].unique().to_pylist())
    code = symbols.get_indexer(quotes["instrument_id"])
    dates = pd.to_datetime(quotes["trade_date"]).to_numpy(dtype="datetime64[D]")
    day = pd.Index(open_dates).get_indexer(dates)
    values = quotes[field].to_numpy(dtype=float)
    if np.any(code < 0) or np.any(day < 0) or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f"Invalid quote keys or values: {field}")
    stride = len(open_dates)
    source = pd.Series(values, index=code * stride + day)
    if source.index.has_duplicates:
        raise ValueError(f"Duplicate intraday endpoint: {field}")
    keys = symbols.get_indexer(data["instrument_id"].to_pandas()) * stride + data["session_id"].to_numpy()
    result = source.reindex(keys).to_numpy()
    if int(np.isfinite(result).sum()) != len(source):
        raise ValueError(f"Intraday records do not match the daily price universe: {field}")
    return result


def scheduled(data: pa.Table, open_dates: np.ndarray, prices: dict[str, pd.DataFrame | None], *,
              daily_fallbacks: bool = False, adjusted_minute: bool = False) -> pa.Table:
    sessions = data["session_id"].to_numpy().astype(np.int64)
    if (not len(sessions) or np.any(sessions < 0) or np.any(sessions + 1 >= len(open_dates))
            or not np.array_equal(data["trade_date"].to_numpy(), open_dates[sessions])
            or not np.array_equal(data["available_date"].to_numpy(), open_dates[sessions + 1])):
        raise ValueError("Input market sessions or availability disagree with the calendar")
    canonical = data["canonical_security_day"].to_numpy()
    observed = data["observed_trade"].to_numpy()
    signal = canonical & observed
    stride = len(open_dates) + max(LAGS) + 1
    ids = pd.factorize(data["security_id"].to_pandas(), sort=False)[0]
    if np.any(ids < 0):
        raise ValueError("Missing security identity")
    keys = ids * stride + sessions
    positions = np.flatnonzero(canonical)
    order = positions[np.argsort(keys[positions])]
    sorted_keys = keys[order]
    if not len(order) or np.any(np.diff(sorted_keys) <= 0):
        raise ValueError("Expected unique canonical security-session keys")

    output = data.select(KEYS)
    indices = {0: np.arange(len(data))}
    present = {0: signal}
    for lag, name in zip(LAGS, ("entry", "exit1d", "exit5d"), strict=True):
        loc = np.searchsorted(sorted_keys, keys + lag)
        matched = order[np.minimum(loc, len(order) - 1)]
        found = (loc < len(order)) & (keys[matched] == keys + lag)
        indices[lag] = matched
        present[lag] = found & observed[matched]
        output = output.append_column(f"{name}_bar_observed", pa.array(present[lag]))
    for name, lag in (("entry_date", 1), ("exit1d_date", 2), ("exit5d_date", 6), ("diagnostic_known_date", 2),
                      ("label1d_known_date", 3), ("label5d_known_date", 7)):
        dates = np.full(len(data), np.datetime64("NaT", "D"), dtype="datetime64[D]")
        valid = sessions + lag < len(open_dates)
        dates[valid] = open_dates[sessions[valid] + lag]
        output = output.append_column(name, pa.array(dates, type=pa.date32()))

    quotes = {name: data[name].to_numpy() for name in ("open", "close")}
    if daily_fallbacks:
        quotes["daily_vwap"] = data["vwap_est"].to_numpy()
    for name, intraday in prices.items():
        quotes[name] = align_prices(data, open_dates, intraday, name)
    confirmed_auction = np.isfinite(quotes["auction"])
    if np.any(confirmed_auction & (~observed | ~np.isclose(quotes["auction"], quotes["close"], atol=0.005, rtol=0))):
        raise ValueError("Closing auction quote does not match the observed official close")
    scale = data["qfq_log_scale"].to_numpy()
    segment = data["qfq_segment_start_session"].to_numpy()
    labels = {**LABELS, **DAILY_FALLBACKS} if daily_fallbacks else LABELS
    if adjusted_minute:
        labels = {**labels, **NEAR_CLOSE_LABELS}
    for name, (buy, start, sell, end) in labels.items():
        a, b = indices[start], indices[end]
        p0, p1 = quotes[buy][a], quotes[sell][b]
        valid = signal & present[start] & present[end] & (segment[a] == segment[b]) & (p0 > 0) & (p1 > 0)
        values = np.full(len(data), np.nan)
        ratio = p1[valid] / p0[valid]
        if not (adjusted_minute and buy in ("preclose1455", "tail_vwap")):
            ratio *= np.exp(scale[b[valid]] - scale[a[valid]])
        values[valid] = ratio - 1
        if np.isinf(values).any():
            raise ValueError(f"Infinite execution label: {name}")
        output = output.append_column(name, pa.array(values, from_pandas=True))
    return output


def build(stage: Path, qfq: Path, factor_root: Path | None, tail: Path | None, auction: Path | None, *,
          daily_fallbacks: bool = False, minute_endpoints: Path | None = None) -> dict:
    qfq_path = qfq / "manifest.json"
    factor_path = factor_root / "manifest.json" if factor_root is not None else None
    source = json.loads(qfq_path.read_text(encoding="utf-8"))
    factors = json.loads(factor_path.read_text(encoding="utf-8")) if factor_path is not None else None
    if factors is not None and (source["raw_manifest_sha256"] != factors["raw_manifest_sha256"]
            or factors["qfq_manifest_sha256"] != sha256_file(qfq_path)
            or source["partitions"].keys() != factors["partitions"].keys()):
        raise ValueError("Factor and price inputs do not share the rebuilt daily data")
    calendar = ROOT / "data/a_share_full/calendar.parquet"
    sessions = np.sort(np.asarray(pq.read_table(calendar, filters=[("is_open", "=", "1")])["cal_date"].to_pylist(),
                                  dtype="datetime64[D]"))
    if len(np.unique(sessions)) != len(sessions):
        raise ValueError("Duplicate market sessions")
    parts = {}
    labels = {**LABELS, **DAILY_FALLBACKS} if daily_fallbacks else LABELS
    if minute_endpoints:
        labels = {**labels, **NEAR_CLOSE_LABELS}
    columns = [*KEYS, *PRICES, "vwap_est"] if daily_fallbacks else [*KEYS, *PRICES]
    for relative, entry in sorted(source["partitions"].items()):
        path = qfq / relative
        checked_hash(path, entry["sha256"])
        parts[relative] = pq.ParquetFile(path).read(columns=columns)
    intraday = {"tail_vwap": tail_prices(tail) if tail else None,
                "auction": pd.read_parquet(auction) if auction else None}
    if minute_endpoints:
        receipt = json.loads(minute_endpoints.with_suffix(".json").read_text(encoding="utf-8"))
        if receipt["qfq_manifest_sha256"] != sha256_file(qfq_path):
            raise ValueError("Minute endpoints use a different daily adjustment snapshot")
        checked_hash(minute_endpoints, receipt["sha256"])
        keys = ["instrument_id", "trade_date"]
        for name in ("tail_vwap", "preclose1455"):
            quotes = pd.read_parquet(minute_endpoints, columns=[*keys, name])
            intraday[name] = quotes.dropna(subset=[name])
    table = scheduled(pa.concat_tables(list(parts.values())), sessions, intraday, daily_fallbacks=daily_fallbacks,
                      adjusted_minute=minute_endpoints is not None)
    counts: Counter = Counter()
    partitions = {}
    offset = 0
    observed_rows = 0
    for relative, part in parts.items():
        batch = table.slice(offset, len(part))
        offset += len(part)
        if factors is not None:
            factor = factor_root / relative
            checked_hash(factor, factors["partitions"][relative]["sha256"])
            if not batch.select(KEYS).equals(pq.ParquetFile(factor).read(columns=list(KEYS))):
                raise ValueError(f"Different indicator and label keys: {relative}")
        else:
            observed_rows += pc.sum(pc.and_(batch["canonical_security_day"], batch["observed_trade"])).as_py() or 0
        coverage = {name: len(batch) - batch[name].null_count for name in labels}
        counts.update(coverage)
        dest = stage / relative
        dest.parent.mkdir(parents=True)
        pq.write_table(batch, dest, compression="zstd", row_group_size=65_536)
        partitions[relative] = {"rows": len(batch), "non_null": coverage, "sha256": sha256_file(dest)}
        print(f"{dest.parent.name}  {len(batch):,} rows", flush=True)
    settings = {"entry": "t+1", "exit_1d": "t+2", "exit_5d": "t+6",
                "tail_vwap": "sum trade amount / sum shares for five-minute bars ending 14:55 and 15:00",
                "close": "daily official close, distinct from verified auction quotes",
                "availability": "labels available first market session after their last bar"}
    if daily_fallbacks:
        settings.update(open_to_close="official next-session open to official close on the scheduled exit",
                        daily_vwap="full-session daily reported amount divided by daily reported shares on each endpoint")
    if minute_endpoints:
        settings.update(preclose1455="close of the bar ending at 14:55 on the common daily adjustment scale",
                        minute_return="adjusted exit divided by adjusted entry, with no additional adjustment")
    version = MINUTE_VERSION if minute_endpoints else FALLBACK_VERSION if daily_fallbacks else VERSION
    if minute_endpoints and receipt.get("frequency_minutes") == 5:
        version = FIVE_MINUTE_VERSION
        settings["frequency_minutes"] = 5
    return {"version": version, "rows": offset,
            "observed_signal_rows": factors["observed_rows"] if factors is not None else observed_rows,
            "builder_sha256": sha256_file(Path(__file__)), "qfq_manifest_sha256": sha256_file(qfq_path),
            "factor_manifest_sha256": sha256_file(factor_path) if factor_path is not None else None,
            "calendar_sha256": sha256_file(calendar),
            "intraday_source_sha256": {"tail_vwap": sha256_file(tail) if tail else None,
                                       "auction": sha256_file(auction) if auction else None,
                                       "adjusted_minute_endpoints": receipt["sha256"] if minute_endpoints else None},
            "intraday_quote_rows": {name: len(data) if data is not None else 0 for name, data in intraday.items()},
            "settings": settings, "labels": labels, "non_null": counts, "partitions": partitions}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--qfq-source", type=Path, default=QFQ)
    factor_input = parser.add_mutually_exclusive_group()
    factor_input.add_argument("--factor-source", type=Path, default=FACTORS)
    factor_input.add_argument("--from-prices-only", action="store_true", help="build on the pinned daily price keys")
    parser.add_argument("--tail-bars", type=Path)
    parser.add_argument("--auction-prices", type=Path)
    parser.add_argument("--minute-endpoints", type=Path, help="pre-adjusted 14:55 prices and tail VWAP")
    parser.add_argument("--daily-fallbacks", action="store_true", help="add daily VWAP and next-open to exit-close labels")
    args = parser.parse_args()
    if args.minute_endpoints and args.tail_bars:
        parser.error("Use either adjusted minute endpoints or unadjusted tail bars for this build")
    default = PROCESSED / (MINUTE_VERSION if args.minute_endpoints else FALLBACK_VERSION if args.daily_fallbacks else VERSION)
    if args.minute_endpoints and json.loads(args.minute_endpoints.with_suffix(".json").read_text()).get("frequency_minutes") == 5:
        default = PROCESSED / FIVE_MINUTE_VERSION
    output = (args.output or default).resolve()
    with exclusive_lock(output.parent / f".{output.name}.lock"):
        if output.exists():
            parser.error(f"Output already exists: {output}")
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
            stage = Path(temporary)
            factor_root = None if args.from_prices_only else args.factor_source
            manifest = build(stage, args.qfq_source, factor_root, args.tail_bars, args.auction_prices,
                             daily_fallbacks=args.daily_fallbacks, minute_endpoints=args.minute_endpoints)
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            output.mkdir()
            try:
                for relative in manifest["partitions"]:
                    target = output / relative
                    target.parent.mkdir(parents=True)
                    (stage / relative).replace(target)
                (stage / "manifest.json").replace(output / "manifest.json")
            except BaseException:
                rmtree(output)
                raise


if __name__ == "__main__":
    main()
