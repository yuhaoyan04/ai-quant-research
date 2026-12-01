"""Build raw, point-in-time cross-sectional factor observations from daily_qfq_v1."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.signal import lfilter

from quant_research.daily_pit import checked_hash
from quant_research.daily_qfq import DEFAULT_OUTPUT as QFQ_ROOT, VERSION as QFQ_VERSION
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock


VERSION = "daily_factors_v1"
DEFAULT_OUTPUT = QFQ_ROOT.parent / VERSION
MOMENTUM_WINDOWS = (5, 20, 60, 120)
FACTOR_GROUPS = {
    "value": ("earnings_yield_ttm", "book_to_price_mrq", "sales_yield_ttm", "net_cashflow_yield_ttm"),
    "size": ("float_mcap_est", "log_float_mcap", "log_float_shares"),
    "momentum": (*(f"momentum_{n}d" for n in MOMENTUM_WINDOWS), "momentum_252d_skip21d", "reversal_1d"),
    "volatility": ("volatility_20d", "volatility_60d", "downside_volatility_60d",
                   "amplitude_20d", "parkinson_volatility_20d"),
    "quality": ("roe_proxy", "net_margin_proxy", "net_cashflow_margin_proxy", "net_cashflow_to_earnings_proxy"),
    "technical": ("ma_gap_20d", "ma_gap_60d", "rsi_14d", "macd_12_26_pct", "macd_signal_9_pct",
                  "macd_hist_pct", "bollinger_pct_b_20d", "atr_14d_pct"),
    "liquidity": ("amount_mean_20d", "turnover_mean_20d", "amihud_20d", "volume_ratio_5_20d"),
}
FACTORS = tuple(name for group in FACTOR_GROUPS.values() for name in group)
KEY_COLUMNS = (
    "instrument_id", "security_id", "exchange", "trade_date", "available_date", "session_id",
    "observed_trade", "canonical_security_day", "is_st", "industry_broad_code", "qfq_segment_start_session",
)
VALUE_INPUTS = ("close", "pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm", "float_shares_est")
ROLLING_INPUTS = ("qfq_log_scale", "high", "low", "amount", "volume", "turnover_ratio")


def positive(values: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(values) & (values > 0), values, np.nan)


def ratio(numerator: np.ndarray | float, denominator: np.ndarray) -> np.ndarray:
    result = np.full(denominator.shape, np.nan)
    valid = np.isfinite(numerator) & np.isfinite(denominator) & (denominator != 0)
    return np.divide(numerator, denominator, out=result, where=valid)


def point_factors(bars: pd.DataFrame) -> dict[str, np.ndarray]:
    close, pe, pb, ps, pcf, shares = (bars[name].to_numpy(dtype=float) for name in VALUE_INPUTS)
    pb, ps, shares = positive(pb), positive(ps), positive(shares)
    mcap = close * shares
    return {
        "earnings_yield_ttm": ratio(1, pe),
        "book_to_price_mrq": ratio(1, pb),
        "sales_yield_ttm": ratio(1, ps),
        "net_cashflow_yield_ttm": ratio(1, pcf),
        "float_mcap_est": mcap,
        "log_float_mcap": np.log(mcap),
        "log_float_shares": np.log(shares),
        "roe_proxy": ratio(pb, pe),
        "net_margin_proxy": ratio(ps, pe),
        "net_cashflow_margin_proxy": ratio(ps, pcf),
        "net_cashflow_to_earnings_proxy": ratio(positive(pe), pcf),
    }


def smooth_average(values: np.ndarray, window: int, alpha: float) -> np.ndarray:
    """Recursive moving average initialized by the first complete arithmetic mean."""
    result = np.full(len(values), np.nan)
    present = np.flatnonzero(np.isfinite(values))
    if len(present) < window:
        return result
    start = present[0] + window - 1
    seed = values[present[0]:start + 1].mean()
    result[start] = seed
    result[start + 1:], _ = lfilter([alpha], [1.0, alpha - 1.0], values[start + 1:], zi=[(1 - alpha) * seed])
    return result


def window_factors(bars: pd.DataFrame) -> dict[str, np.ndarray]:
    scale = np.exp(bars["qfq_log_scale"].to_numpy(dtype=float))
    close = pd.Series(bars["close"].to_numpy(dtype=float) * scale)
    high = pd.Series(bars["high"].to_numpy(dtype=float) * scale)
    low = pd.Series(bars["low"].to_numpy(dtype=float) * scale)
    amount = pd.Series(bars["amount"].to_numpy(dtype=float))
    volume = pd.Series(bars["volume"].to_numpy(dtype=float))
    turn = pd.Series(bars["turnover_ratio"].to_numpy(dtype=float))
    previous = close.shift()
    returns = close / previous - 1

    result = {f"momentum_{n}d": (close / close.shift(n) - 1).to_numpy() for n in MOMENTUM_WINDOWS}
    result["momentum_252d_skip21d"] = (close.shift(21) / close.shift(252) - 1).to_numpy()
    result["reversal_1d"] = -returns.to_numpy()
    for n in (20, 60):
        result[f"volatility_{n}d"] = returns.rolling(n).std(ddof=1).to_numpy()
    result["downside_volatility_60d"] = np.sqrt(returns.clip(upper=0).pow(2).rolling(60).mean()).to_numpy()
    result["amplitude_20d"] = ((high - low) / previous).rolling(20).mean().to_numpy()
    result["parkinson_volatility_20d"] = np.sqrt(np.log(high / low).pow(2).rolling(20).mean() / (4 * np.log(2))).to_numpy()

    ma20 = close.rolling(20).mean()
    result["ma_gap_20d"] = (close / ma20 - 1).to_numpy()
    result["ma_gap_60d"] = (close / close.rolling(60).mean() - 1).to_numpy()
    moves = close.diff()
    gains = smooth_average(moves.clip(lower=0).to_numpy(), 14, 1 / 14)
    losses = smooth_average(-moves.clip(upper=0).to_numpy(), 14, 1 / 14)
    rsi = 100 * ratio(gains, gains + losses)
    rsi[(gains == 0) & (losses == 0)] = 50
    result["rsi_14d"] = rsi

    prices = close.to_numpy()
    macd = smooth_average(prices, 12, 2 / 13) - smooth_average(prices, 26, 2 / 27)
    signal = smooth_average(macd, 9, 2 / 10)
    result["macd_12_26_pct"] = macd / prices
    result["macd_signal_9_pct"] = signal / prices
    result["macd_hist_pct"] = (macd - signal) / prices
    band = 2 * close.rolling(20).std(ddof=0).to_numpy()
    result["bollinger_pct_b_20d"] = ratio(prices - ma20.to_numpy() + band, 2 * band)
    true_range = np.fmax(high - low, np.fmax((high - previous).abs(), (low - previous).abs()))
    result["atr_14d_pct"] = smooth_average(true_range.to_numpy(), 14, 1 / 14) / prices

    result["amount_mean_20d"] = amount.rolling(20).mean().to_numpy()
    result["turnover_mean_20d"] = turn.rolling(20).mean().to_numpy()
    result["amihud_20d"] = (1e8 * returns.abs() / amount).rolling(20).mean().to_numpy()
    result["volume_ratio_5_20d"] = (volume.rolling(5).mean() / volume.rolling(20).mean()).to_numpy()
    return result


def compute(bars: pd.DataFrame) -> dict[str, np.ndarray]:
    factors = point_factors(bars)
    ordered = bars.sort_values(["security_id", "session_id"])
    securities = ordered["security_id"].to_numpy()
    sessions = ordered["session_id"].to_numpy()
    segments = ordered["qfq_segment_start_session"].to_numpy()
    same_security = securities[1:] == securities[:-1]
    steps = np.diff(sessions)
    if np.any(same_security & (steps <= 0)):
        raise ValueError("Duplicate or unordered canonical security sessions")
    breaks = np.flatnonzero(~same_security | (steps != 1) | (segments[1:] != segments[:-1])) + 1
    order = ordered.index.to_numpy()
    window_names = [name for name in FACTORS if name not in factors]
    factors.update({name: np.full(len(bars), np.nan) for name in window_names})
    for start, end in zip(np.r_[0, breaks], np.r_[breaks, len(ordered)], strict=True):
        if end - start < 2:
            continue
        positions = order[start:end]
        for name, values in window_factors(ordered.iloc[start:end]).items():
            factors[name][positions] = values
    return factors


def validate_factors(factors: dict[str, np.ndarray]) -> None:
    nonnegative = (*FACTOR_GROUPS["volatility"], "atr_14d_pct", *FACTOR_GROUPS["liquidity"], "float_mcap_est")
    for name in FACTORS:
        values = factors[name]
        if np.isinf(values).any() or not np.isfinite(values).any():
            raise ValueError(f"Factor contains infinity or has no valid values: {name}")
        if name in nonnegative and np.nanmin(values) < 0:
            raise ValueError(f"Negative value for a nonnegative factor: {name}")
    rsi = factors["rsi_14d"]
    if np.nanmin(rsi) < 0 or np.nanmax(rsi) > 100:
        raise ValueError("RSI outside [0, 100]")


def build(source: Path, stage: Path) -> dict:
    manifest_path = source / "manifest.json"
    source_hash = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["version"] != QFQ_VERSION or not manifest["partitions"]:
        raise ValueError(f"Expected a nonempty {QFQ_VERSION} dataset: {source}")

    tables = {}
    for relative, entry in sorted(manifest["partitions"].items()):
        path = source / relative
        year = path.parent.name.removeprefix("year=")
        if relative != f"daily/year={year}/data.parquet" or len(year) != 4 or not year.isdecimal():
            raise ValueError(f"Invalid annual partition path: {relative}")
        checked_hash(path, entry["sha256"])
        table = pq.ParquetFile(path).read(columns=[*KEY_COLUMNS, *VALUE_INPUTS, *ROLLING_INPUTS])
        if len(table) != entry["rows"]:
            raise ValueError(f"Unexpected row count: {relative}")
        tables[relative] = table

    combined = pa.concat_tables(list(tables.values()))
    if len(combined) != manifest["rows"]:
        raise ValueError("Input row count differs from the manifest")
    eligible = pc.and_(combined["observed_trade"], combined["canonical_security_day"])
    selected = pc.indices_nonzero(eligible).to_numpy()
    bars = combined.select(["security_id", "session_id", "qfq_segment_start_session", *VALUE_INPUTS, *ROLLING_INPUTS])
    bars = bars.filter(eligible).to_pandas()
    del combined
    if not len(bars) or bars["qfq_segment_start_session"].isna().any():
        raise ValueError("Expected valid adjustment segments on observed canonical bars")
    print(f"Calculating {len(FACTORS)} factors on {len(bars):,} traded rows", flush=True)
    factors = compute(bars)
    validate_factors(factors)

    partitions = {}
    coverage: Counter = Counter()
    exchange_totals: Counter = Counter()
    exchange_coverage: dict[str, Counter] = {}
    start = 0
    for relative, table in tables.items():
        end = start + len(table)
        first, last = np.searchsorted(selected, [start, end])
        rows = selected[first:last] - start
        exchanges = pc.take(table["exchange"], pa.array(rows)).to_numpy(zero_copy_only=False)
        masks = {name: exchanges == name for name in np.unique(exchanges)}
        exchange_totals.update({name: int(mask.sum()) for name, mask in masks.items()})
        output = table.select(KEY_COLUMNS)
        by_factor = {}
        for name in FACTORS:
            computed = factors[name][first:last]
            present = np.isfinite(computed)
            by_factor[name] = int(present.sum())
            for exchange, mask in masks.items():
                exchange_coverage.setdefault(exchange, Counter())[name] += int((mask & present).sum())
            values = np.full(len(table), np.nan)
            values[rows] = computed
            output = output.append_column(name, pa.array(values, from_pandas=True))
        coverage.update(by_factor)
        path = stage / relative
        path.parent.mkdir(parents=True)
        pq.write_table(output, path, compression="zstd", row_group_size=65_536)
        partitions[relative] = {"rows": len(output), "observed_rows": int(last - first), "non_null": by_factor,
                                "sha256": sha256_file(path)}
        start = end
        print(f"{path.parent.name}  {len(output):,} rows", flush=True)

    if sha256_file(manifest_path) != source_hash:
        raise ValueError("Input manifest changed during factor construction")
    return {
        "version": VERSION,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "builder_sha256": sha256_file(Path(__file__)),
        "input_manifest_sha256": source_hash,
        "raw_manifest_sha256": manifest["raw_manifest_sha256"],
        "start_date": manifest["start_date"], "end_date": manifest["end_date"],
        "rows": start, "observed_rows": len(bars), "factor_groups": FACTOR_GROUPS,
        "settings": {
            "availability": "available_date <= decision_date",
            "windows": "complete consecutive open sessions with trades in the same adjustment segment",
            "prices": "rolling features use raw OHLC multiplied by exp(qfq_log_scale) within a segment",
            "volume_units": "raw shares, CNY amounts, turnover as fraction",
            "missing_values": "null for ineligible observations, incomplete windows or invalid inputs",
        },
        "non_null": coverage,
        "observed_rows_by_exchange": exchange_totals,
        "non_null_by_exchange": exchange_coverage,
        "ranges": {name: [float(np.nanmin(values)), float(np.nanmax(values))] for name, values in factors.items()},
        "partitions": partitions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=QFQ_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if source == output or source in output.parents or output in source.parents:
        parser.error("Source and output must be separate directories")
    with exclusive_lock(output.parent / f".{output.name}.lock"):
        if output.exists():
            parser.error(f"Output already exists: {output}. Choose a new output directory.")
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
            stage = Path(temporary)
            manifest = build(source, stage)
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            output.mkdir()
            try:
                for relative in manifest["partitions"]:
                    destination = output / relative
                    destination.parent.mkdir(parents=True)
                    (stage / relative).replace(destination)
                (stage / "manifest.json").replace(output / "manifest.json")
            except BaseException:
                rmtree(output)
                raise
    print(f"{manifest['rows']:,} rows saved to {output}")


if __name__ == "__main__":
    main()
