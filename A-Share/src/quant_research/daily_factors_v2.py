"""Extend the verified daily price/volume factors and exclude unverified financial inputs."""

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

from quant_research.daily_factors import DEFAULT_OUTPUT as V1_ROOT, FACTOR_GROUPS, KEY_COLUMNS, ratio
from quant_research.daily_pit import checked_hash
from quant_research.daily_qfq import DEFAULT_OUTPUT as QFQ_ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.financial_timing import next_open_after
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT


VERSION = "daily_factors_v2"
DEFAULT_OUTPUT = V1_ROOT.parent / VERSION
RAW_ROOT = ROOT / "data" / "a_share_full"
BENCHMARK = "sh.000300"
BLOCKED = (*FACTOR_GROUPS["value"], *FACTOR_GROUPS["quality"])
RECOMPUTED = (*FACTOR_GROUPS["size"], "turnover_mean_20d")
ADDED = {
    "size": ("float_mcap_change_20d",),
    "momentum": ("momentum_240d", "momentum_126d_skip21d", "momentum_accel_20_60d", "trend_slope_60d",
                 "trend_r2_60d", "up_day_ratio_60d", "market_relative_momentum_20d"),
    "reversal": ("reversal_5d", "reversal_10d", "reversal_20d", "reversal_overnight_1d", "reversal_intraday_1d"),
    "volatility": ("volatility_120d", "volatility_ratio_20_60d", "max_drawdown_60d",
                   "garman_klass_volatility_20d", "max_return_20d", "market_beta_60d", "market_residual_vol_60d"),
    "liquidity": ("amount_mean_60d", "turnover_std_20d", "turnover_surprise_20d", "volume_surprise_20d",
                  "zero_return_share_20d"),
    "sentiment": ("up_volume_share_20d",),
    "derived": ("momentum_quality_60d",),
}
GROUPS = {group: tuple(name for name in names if name not in BLOCKED and name != "reversal_1d")
          for group, names in FACTOR_GROUPS.items() if group not in {"value", "quality"}}
GROUPS["reversal"] = ("reversal_1d",)
for group, names in ADDED.items():
    GROUPS[group] = (*GROUPS.get(group, ()), *names)
FACTORS = tuple(name for group in GROUPS.values() for name in group)
NEW = (*RECOMPUTED, *(name for names in ADDED.values() for name in names))
RETAINED = tuple(name for name in FACTORS if name not in NEW)
RAW_FIELDS = ("open", "high", "low", "close", "qfq_log_scale", "volume", "amount", "turnover_ratio")


def drawdown(log_close: np.ndarray, offset: np.ndarray, window: int) -> np.ndarray:
    """Worst peak-to-later-trough loss over each complete window."""
    values = np.full(len(log_close), np.nan)
    if len(log_close) < window:
        return values
    slices = np.lib.stride_tricks.sliding_window_view(log_close, window)
    for start in range(0, len(slices), 16_384):
        part = slices[start:start + 16_384]
        indices = np.arange(start, start + len(part)) + window - 1
        valid = offset[indices] >= window - 1
        prices = part[valid]
        distance = np.max(np.maximum.accumulate(prices, axis=1) - prices, axis=1)
        values[indices[valid]] = -np.expm1(-distance)
    return values


def compute(bars: pd.DataFrame, benchmark_returns: np.ndarray) -> dict[str, np.ndarray]:
    """Calculate on sorted canonical trades and mask any cross-segment window."""
    ids, sessions, segments = (bars[key].to_numpy() for key in
                               ("security_id", "session_id", "qfq_segment_start_session"))
    same = ids[1:] == ids[:-1]
    step = np.diff(sessions)
    if np.any(same & (step <= 0)):
        raise ValueError("Duplicate or unordered canonical sessions")
    starts = np.r_[True, ~same | (step != 1) | (segments[1:] != segments[:-1])]
    index = np.arange(len(bars))
    offset = index - np.maximum.accumulate(np.where(starts, index, 0))
    opening, high, low, close, scale, volume, amount, turn = (bars[name].astype(float) for name in RAW_FIELDS)
    log_close = np.log(close) + scale

    def bars_window(values: pd.Series, n: int) -> np.ndarray:
        return values.where(offset >= n - 1).to_numpy()

    def mom(n: int, skip: int = 0) -> pd.Series:
        return np.expm1((log_close.shift(skip) - log_close.shift(n)).where(offset >= n))

    returns = mom(1)
    market = pd.Series(benchmark_returns[sessions], index=bars.index).where(offset > 0)
    market_log = np.log1p(market)
    variance = returns.rolling(60).var()
    market_variance = market.rolling(60).var()
    covariance = returns.rolling(60).cov(market)
    market_beta = ratio(covariance.to_numpy(), market_variance.where(market_variance > 0).to_numpy())
    residual_var = (variance - market_beta * covariance).clip(lower=0)
    market_20 = np.expm1(market_log.rolling(20).sum())

    y_mean = log_close.rolling(60).mean()
    x_variance = (60**2 - 1) / 12
    trend_cov = (log_close * offset).rolling(60).mean() - (offset - 29.5) * y_mean
    y_variance = log_close.rolling(60).var(ddof=0)
    trend_r2 = pd.Series(ratio(trend_cov.pow(2).to_numpy(),
                               (x_variance * y_variance.where(y_variance > 0)).to_numpy()), index=bars.index)
    trend_r2 = trend_r2.clip(0, 1).where(offset >= 59)

    turnover = turn.where(turn.between(0, 1))
    shares = volume / turnover.where(turnover > 0)
    cap = close * shares
    prev_turn = turnover.shift().rolling(20).mean()
    prev_volume = volume.shift().rolling(20).mean()
    vol20, vol60 = returns.rolling(20).std(), returns.rolling(60).std()
    gk = 0.5 * np.log(high / low).pow(2) - (2 * np.log(2) - 1) * np.log(close / opening).pow(2)
    up = returns.gt(0).astype(float).where(returns.notna())
    flat = returns.eq(0).astype(float).where(returns.notna())
    moment20, moment60 = mom(20), mom(60)
    return {
        "float_mcap_est": cap.to_numpy(), "log_float_mcap": np.log(cap).to_numpy(),
        "log_float_shares": np.log(shares).to_numpy(),
        "turnover_mean_20d": bars_window(turnover.rolling(20).mean(), 20),
        "float_mcap_change_20d": (cap / cap.shift(20) - 1).where(offset >= 20).to_numpy(),
        "momentum_240d": mom(240).to_numpy(), "momentum_126d_skip21d": mom(126, 21).to_numpy(),
        "momentum_accel_20_60d": (moment20 - moment60).to_numpy(),
        "trend_slope_60d": bars_window(trend_cov / x_variance, 60), "trend_r2_60d": trend_r2.to_numpy(),
        "up_day_ratio_60d": up.rolling(60).mean().to_numpy(),
        "market_relative_momentum_20d": (moment20 - market_20).to_numpy(),
        "reversal_5d": -mom(5).to_numpy(), "reversal_10d": -mom(10).to_numpy(),
        "reversal_20d": -moment20.to_numpy(),
        "reversal_overnight_1d": -np.expm1((np.log(opening) + scale - log_close.shift()).where(offset > 0)).to_numpy(),
        "reversal_intraday_1d": (1 - close / opening).to_numpy(),
        "volatility_120d": returns.rolling(120).std().to_numpy(),
        "volatility_ratio_20_60d": ratio(vol20.to_numpy(), vol60.where(vol60 > 0).to_numpy()),
        "max_drawdown_60d": drawdown(log_close.to_numpy(), offset, 60),
        "garman_klass_volatility_20d": bars_window(np.sqrt(gk.rolling(20).mean().clip(lower=0)), 20),
        "max_return_20d": returns.rolling(20).max().to_numpy(),
        "market_beta_60d": market_beta, "market_residual_vol_60d": np.sqrt(residual_var).to_numpy(),
        "amount_mean_60d": bars_window(amount.rolling(60).mean(), 60),
        "turnover_std_20d": bars_window(turnover.rolling(20).std(), 20),
        "turnover_surprise_20d": (turnover / prev_turn.where(prev_turn > 0) - 1).where(offset >= 20).to_numpy(),
        "volume_surprise_20d": (volume / prev_volume - 1).where(offset >= 20).to_numpy(),
        "zero_return_share_20d": flat.rolling(20).mean().to_numpy(),
        "up_volume_share_20d": ((volume * up).rolling(20).sum() / volume.rolling(20).sum()).to_numpy(),
        "momentum_quality_60d": (moment60 * trend_r2).to_numpy(),
    }


def load_market() -> tuple[pd.DatetimeIndex, np.ndarray, dict]:
    manifest = RAW_ROOT / "daily_manifest.json"
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    calendar_path = RAW_ROOT / "calendar.parquet"
    calendar = pd.read_parquet(calendar_path)
    sessions = pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar["is_open"].eq("1"), "cal_date"])).sort_values()
    index_path = RAW_ROOT / "benchmark_indices.parquet"
    digest = checked_hash(index_path, metadata["references"][index_path.name]["sha256"])
    index = pd.read_parquet(index_path, filters=[("instrument_id", "=", BENCHMARK)])
    reference = index["pre_close"].where(index["pre_close"].gt(0))
    changes = index["close"] / reference - 1
    valid = changes.gt(-1) & changes.sub(index["pct_chg"].div(100)).abs().le(0.0005)
    returns = pd.Series(changes.where(valid).to_numpy(), index=pd.to_datetime(index["trade_date"]))
    return sessions, returns.reindex(sessions).to_numpy(), {
        "raw_manifest_sha256": sha256_file(manifest), "calendar_sha256": sha256_file(calendar_path),
        "benchmark_sha256": digest, "benchmark_returns": int(valid.sum()),
    }


def build(stage: Path) -> dict:
    v1_manifest = V1_ROOT / "manifest.json"
    qfq_manifest = QFQ_ROOT / "manifest.json"
    upstream = {"v1": sha256_file(v1_manifest), "qfq": sha256_file(qfq_manifest)}
    v1, qfq = (json.loads(path.read_text(encoding="utf-8")) for path in (v1_manifest, qfq_manifest))
    sessions, benchmark, market = load_market()
    if v1["input_manifest_sha256"] != upstream["qfq"] or market["raw_manifest_sha256"] != qfq["raw_manifest_sha256"]:
        raise ValueError("Inconsistent raw, adjustment or base factor provenance")
    tables = {}
    for relative, entry in sorted(qfq["partitions"].items()):
        path = QFQ_ROOT / relative
        checked_hash(path, entry["sha256"])
        tables[relative] = pq.ParquetFile(path).read(columns=[*KEY_COLUMNS, *RAW_FIELDS])
        if len(tables[relative]) != entry["rows"]:
            raise ValueError(f"Incorrect source row count: {relative}")
    combined = pa.concat_tables(list(tables.values()))
    traded = pc.and_(combined["observed_trade"], combined["canonical_security_day"])
    selected = pc.indices_nonzero(traded).to_numpy()
    bars = combined.filter(traded).select(["security_id", "session_id", "qfq_segment_start_session", *RAW_FIELDS]).to_pandas()
    del combined
    bars = bars.sort_values(["security_id", "session_id"])
    order = bars.index.to_numpy()
    print(f"Computing {len(NEW)} updated columns for {len(bars):,} observed rows", flush=True)
    results = compute(bars, benchmark)
    if set(results) != set(NEW):
        raise ValueError("Generated columns differ from registered factors")
    restore = np.argsort(order)
    del bars, order

    totals: Counter = Counter()
    blocked: Counter = Counter()
    counts: Counter = Counter()
    partitions = {}
    start = 0
    for relative, table in tables.items():
        old = V1_ROOT / relative
        checked_hash(old, v1["partitions"][relative]["sha256"])
        old_table = pq.ParquetFile(old).read()
        keys = table.select(KEY_COLUMNS)
        if not keys.equals(old_table.select(KEY_COLUMNS)):
            raise ValueError(f"Base factor keys changed: {relative}")
        expected = next_open_after(pd.Series(table["trade_date"].to_pandas()), sessions)
        if not expected.eq(pd.to_datetime(table["available_date"].to_pandas())).all():
            raise ValueError(f"Noncanonical market availability: {relative}")
        for name in BLOCKED:
            blocked[name] += len(old_table) - old_table[name].null_count
        end = start + len(table)
        first, last = np.searchsorted(selected, [start, end])
        indices = selected[first:last] - start
        source_rows = restore[first:last]
        invalid_turn = pc.or_(pc.greater(table["turnover_ratio"], 1), pc.less(table["turnover_ratio"], 0))
        counts["out_of_range_turnover"] += int(pc.sum(pc.cast(invalid_turn, pa.int64())).as_py() or 0)
        output = keys
        coverage = {}
        for name in FACTORS:
            if name in results:
                values = np.full(len(table), np.nan)
                values[indices] = results[name][source_rows]
                column = pa.array(values, from_pandas=True)
            else:
                column = old_table[name]
            if pc.any(pc.invert(pc.is_finite(column))).as_py():
                raise ValueError(f"Non-finite {name}: {relative}")
            coverage[name] = len(output) - column.null_count
            output = output.append_column(name, column)
        totals.update(coverage)
        path = stage / relative
        path.parent.mkdir(parents=True)
        pq.write_table(output, path, compression="zstd", row_group_size=65_536)
        partitions[relative] = {"rows": len(output), "non_null": coverage, "sha256": sha256_file(path)}
        start = end
        print(f"{path.parent.name}  {len(output):,} rows", flush=True)

    if start != qfq["rows"] or any(totals[name] == 0 for name in FACTORS):
        raise ValueError("Incomplete factor panel")
    return {
        "version": VERSION, "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "builder_sha256": sha256_file(Path(__file__)), "upstream_manifest_sha256": upstream,
        **market, "start_date": qfq["start_date"], "end_date": qfq["end_date"],
        "rows": start, "observed_rows": len(selected), "factor_groups": GROUPS, "non_null": totals,
        "financial_timing_audit": {
            "verified_next_open_rows": start, "disclosure_lineage_present": False,
            "blocked_v1_non_null_counts": blocked,
        },
        "turnover_out_of_range_rows": counts["out_of_range_turnover"],
        "settings": {"as_of": "available_date <= decision date", "benchmark": BENCHMARK,
                     "windows": "consecutive observed sessions in the same QFQ segment",
                     "turnover": "values outside [0,1] excluded from turnover and float-size factors"},
        "partitions": partitions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    output = parser.parse_args().output.resolve()
    with exclusive_lock(output.parent / f".{output.name}.lock"):
        if output.exists():
            parser.error(f"Output already exists: {output}")
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
            stage = Path(temporary)
            manifest = build(stage)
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
    print(f"{manifest['rows']:,} rows saved to {output}")


if __name__ == "__main__":
    main()
