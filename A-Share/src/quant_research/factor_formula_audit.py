"""Independently reconstruct every active factor and compare every stored row."""

from __future__ import annotations

import argparse
import json
import re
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

from quant_research.daily_factors import KEY_COLUMNS
from quant_research.daily_factors_v2 import load_market
from quant_research.daily_factors_v3 import DEFAULT_OUTPUT as FACTOR_ROOT, GROUPS
from quant_research.daily_pit import checked_hash
from quant_research.daily_qfq import DEFAULT_OUTPUT as QFQ_ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock


FACTORS = tuple(name for group in GROUPS.values() for name in group)
RAW = ("open", "high", "low", "close", "pre_close", "qfq_log_scale", "turnover_ratio", "volume", "amount",
       "pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm")
ATOL = 1e-8
RTOL = 1e-6
CORRECTED = ("up_day_ratio_60d", "zero_return_share_20d", "up_volume_share_20d")
CORRECTED_VERSION = "daily_factors_v4"


def smoothed(values: pd.Series, starts: np.ndarray, warmup: int, skip: int, alpha: float) -> np.ndarray:
    out = np.full(len(values), np.nan)
    x = values.to_numpy()
    for start, end in zip(starts[:-1], starts[1:], strict=True):
        first = start + skip
        mature = first + warmup - 1
        if mature >= end:
            continue
        mean = np.mean(x[first:mature + 1])
        out[mature] = mean
        if mature + 1 < end:
            out[mature + 1:end], _ = lfilter([alpha], [1, -(1 - alpha)], x[mature + 1:end], zi=[mean * (1 - alpha)])
    return out


def trend_and_drawdown(z: np.ndarray, offset: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    window = 60
    slope, r2, drawdown = (np.full(len(z), np.nan) for _ in range(3))
    if len(z) < window:
        return slope, r2, drawdown
    centered_time = np.arange(window) - (window - 1) / 2
    time_energy = centered_time @ centered_time
    slices = np.lib.stride_tricks.sliding_window_view(z, window)
    for start in range(0, len(slices), 16_384):
        current = slices[start:start + 16_384]
        indices = np.arange(start, start + len(current)) + window - 1
        use = offset[indices] >= window - 1
        indices = indices[use]
        part = current[use]
        gap = part - part[:, :1]
        centered = gap - gap.mean(axis=1, keepdims=True)
        inner = np.einsum("ij,j->i", centered, centered_time)
        energy = np.einsum("ij,ij->i", centered, centered)
        slope[indices] = inner / time_energy
        r2[indices] = np.divide(inner**2, time_energy * energy, out=np.full(len(indices), np.nan), where=energy > 0)
        drawdown[indices] = -np.expm1(np.min(part - np.maximum.accumulate(part, axis=1), axis=1))
    return slope, r2, drawdown


def bollinger_percent_b(close: np.ndarray, offset: np.ndarray) -> np.ndarray:
    out = np.full(len(close), np.nan)
    window = 20
    if len(close) < window:
        return out
    windows = np.lib.stride_tricks.sliding_window_view(close, window)
    for start in range(0, len(windows), 32_768):
        chunk = windows[start:start + 32_768]
        indices = np.arange(start, start + len(chunk)) + window - 1
        use = offset[indices] >= window - 1
        shifted = chunk[use] - chunk[use, :1]
        width = 4 * shifted.std(axis=1)
        out[indices[use]] = np.divide(shifted[:, -1] - shifted.mean(axis=1), width,
                                     out=np.full(len(width), np.nan), where=width > 0) + .5
    return out


def reconstruct(bars: pd.DataFrame, market_returns: np.ndarray) -> dict[str, np.ndarray]:
    ids, sessions, segment = (bars[name].to_numpy() for name in
                              ("security_id", "session_id", "qfq_segment_start_session"))
    starts = np.flatnonzero(np.r_[True, (ids[1:] != ids[:-1]) | (np.diff(sessions) != 1) | (segment[1:] != segment[:-1]), True])
    offset = np.arange(len(bars)) - np.repeat(starts[:-1], np.diff(starts))
    op, hi, lo, cl, reference, log_scale, turn, vol, amount, pe, pb, ps, pcf = (bars[name] for name in RAW)
    scale = np.exp(log_scale)
    opening, high, low, close = op * scale, hi * scale, lo * scale, cl * scale
    previous = close.shift().where(offset > 0)
    # Same economic return, calculated from the published reference rather than from the price scale.
    returns = (cl / reference - 1).where(offset > 0)
    turn = turn.where(turn.between(0, 1))
    shares = vol / turn.where(turn > 0)
    cap = cl * shares
    market = pd.Series(market_returns[sessions], index=bars.index).where(returns.notna())
    pb, ps = pb.where(pb > 0), ps.where(ps > 0)
    pe, pcf = pe.where(pe != 0), pcf.where(pcf != 0)
    values = {
        "earnings_yield_ttm": 1 / pe, "book_to_price_mrq": 1 / pb, "sales_yield_ttm": 1 / ps,
        "net_cashflow_yield_ttm": 1 / pcf, "roe_proxy": pb / pe, "net_margin_proxy": ps / pe,
        "net_cashflow_margin_proxy": ps / pcf, "net_cashflow_to_earnings_proxy": pe.where(pe > 0) / pcf,
        "float_mcap_est": cap, "log_float_mcap": np.log(cap), "log_float_shares": np.log(shares),
        "float_mcap_change_20d": (cap / cap.shift(20) - 1).where(offset >= 20),
    }
    for n in (5, 20, 60, 120, 240):
        values[f"momentum_{n}d"] = (close / close.shift(n) - 1).where(offset >= n)
    for n in (126, 252):
        values[f"momentum_{n}d_skip21d"] = (close.shift(21) / close.shift(n) - 1).where(offset >= n)
    values["momentum_accel_20_60d"] = values["momentum_20d"] - values["momentum_60d"]
    values["market_relative_momentum_20d"] = values["momentum_20d"] - np.expm1(np.log1p(market).rolling(20).sum())
    values["reversal_1d"] = -returns
    for n in (5, 10, 20):
        values[f"reversal_{n}d"] = -(close / close.shift(n) - 1).where(offset >= n)
    values["reversal_overnight_1d"] = 1 - opening / previous
    values["reversal_intraday_1d"] = 1 - cl / op
    slope, r2, drawdown = trend_and_drawdown((np.log(cl) + log_scale).to_numpy(), offset)
    values.update(trend_slope_60d=slope, trend_r2_60d=r2, max_drawdown_60d=drawdown,
                  momentum_quality_60d=values["momentum_60d"].to_numpy() * r2)
    up = returns.gt(0).where(returns.notna()).astype(float)
    flat = returns.eq(0).where(returns.notna()).astype(float)
    values["up_day_ratio_60d"] = up.rolling(60).mean()
    for n in (20, 60, 120):
        values[f"volatility_{n}d"] = returns.rolling(n).std(ddof=1)
    values["volatility_ratio_20_60d"] = values["volatility_20d"] / values["volatility_60d"].where(values["volatility_60d"] > 0)
    values["downside_volatility_60d"] = np.sqrt(np.minimum(returns, 0).pow(2).rolling(60).mean())
    values["amplitude_20d"] = ((high - low) / previous).rolling(20).mean()
    hl2 = np.log(hi / lo).pow(2)
    values["parkinson_volatility_20d"] = np.sqrt(hl2.rolling(20).mean() / np.log(16)).where(offset >= 19)
    gk = 0.5 * hl2 - (np.log(4) - 1) * np.log(cl / op).pow(2)
    values["garman_klass_volatility_20d"] = np.sqrt(gk.rolling(20).mean().clip(lower=0)).where(offset >= 19)
    values["max_return_20d"] = returns.rolling(20).max()
    sr = returns.rolling(60)
    sm = market.rolling(60)
    corr = sr.corr(market)
    values["market_beta_60d"] = corr * sr.std() / sm.std().where(sm.std() > 0)
    values["market_residual_vol_60d"] = sr.std() * np.sqrt((1 - corr.pow(2)).clip(lower=0))

    for n in (20, 60):
        values[f"ma_gap_{n}d"] = (close / close.rolling(n).mean() - 1).where(offset >= n - 1)
    changes = close - previous
    gain = smoothed(changes.clip(lower=0), starts, 14, 1, 1 / 14)
    loss = smoothed((-changes).clip(lower=0), starts, 14, 1, 1 / 14)
    values["rsi_14d"] = np.divide(100 * gain, gain + loss, out=np.full(len(gain), 50.0), where=(gain + loss) != 0)
    dif = smoothed(close, starts, 12, 0, 2 / 13) - smoothed(close, starts, 26, 0, 2 / 27)
    signal = smoothed(pd.Series(dif), starts, 9, 25, 2 / 10)
    values.update(macd_12_26_pct=dif / close, macd_signal_9_pct=signal / close, macd_hist_pct=(dif - signal) / close)
    values["bollinger_pct_b_20d"] = bollinger_percent_b(close.to_numpy(), offset)
    tr = pd.concat([high - low, (high - previous).abs(), (low - previous).abs()], axis=1).max(axis=1)
    values["atr_14d_pct"] = smoothed(tr, starts, 14, 0, 1 / 14) / close

    for n in (20, 60):
        values[f"amount_mean_{n}d"] = amount.rolling(n).mean().where(offset >= n - 1)
    values["turnover_mean_20d"] = turn.rolling(20).mean().where(offset >= 19)
    values["turnover_std_20d"] = turn.rolling(20).std().where(offset >= 19)
    for name, series in (("turnover_surprise_20d", turn), ("volume_surprise_20d", vol)):
        baseline = series.rolling(20).mean().shift()
        values[name] = (series / baseline.where(baseline > 0) - 1).where(offset >= 20)
    values["amihud_20d"] = (returns.abs() / amount).rolling(20).mean() * 1e8
    values["volume_ratio_5_20d"] = (vol.rolling(5).sum() / vol.rolling(20).sum() * 4).where(offset >= 19)
    values["zero_return_share_20d"] = flat.rolling(20).mean()
    values["up_volume_share_20d"] = (vol * up).rolling(20).sum() / vol.rolling(20).sum()
    return {name: np.asarray(value) for name, value in values.items()}


def audit(factor_root: Path, output: Path, correction_stage: Path | None = None, *,
          qfq_root: Path = QFQ_ROOT, rebuild_all: bool = False) -> dict:
    report = (QFQ_ROOT.parents[2] / "PROJECT.md").read_text(encoding="utf-8")
    formula_text = report.split("### 已计算的 61 个因子", 1)[1].split("### 财报与股本因子设计", 1)[0]
    names = re.findall(r"^\| [^|]+ \| `([a-z0-9_]+)` \|", formula_text, re.M)
    if len(names) != len(FACTORS) or set(names) != set(FACTORS):
        raise ValueError("Report formula names and factor fields do not match")
    qfq_path, factor_path = qfq_root / "manifest.json", factor_root / "manifest.json"
    source, panel = (json.loads(p.read_text(encoding="utf-8")) for p in (qfq_path, factor_path))
    qfq_hash = sha256_file(qfq_path)
    refreshed_reference = rebuild_all and panel.get("qfq_manifest_sha256") != qfq_hash
    if source["partitions"].keys() != panel["partitions"].keys() or source["raw_manifest_sha256"] != panel["raw_manifest_sha256"]:
        raise ValueError("Mismatched factor and OHLC sources")
    sessions, market, dependencies = load_market()
    session_dates = sessions.to_numpy(dtype="datetime64[D]")
    parts = {}
    for relative, entry in sorted(source["partitions"].items()):
        file = qfq_root / relative
        checked_hash(file, entry["sha256"])
        parts[relative] = pq.ParquetFile(file).read(columns=[*KEY_COLUMNS, *RAW])
    combined = pa.concat_tables(list(parts.values()))
    traded = pc.and_(combined["observed_trade"], combined["canonical_security_day"])
    selected = pc.indices_nonzero(traded).to_numpy()
    keys = ["security_id", "session_id", "qfq_segment_start_session"]
    active = combined.select([*keys, *RAW]).filter(traded).to_pandas().sort_values(keys[:2])
    restore = np.argsort(active.index.to_numpy())
    print(f"Independently calculating {len(FACTORS)} factors", flush=True)
    expected = reconstruct(active, market)
    if expected.keys() != set(FACTORS):
        raise ValueError("Independent formula coverage is incomplete")
    del active, combined

    results = {name: {"compared_non_null": 0, "null_mismatch": 0, "value_mismatch": 0, "max_abs_error": 0., "examples": []}
               for name in FACTORS}
    fixed_parts = {}
    start = 0
    for relative, quotes in parts.items():
        file = factor_root / relative
        checked_hash(file, panel["partitions"][relative]["sha256"])
        actual = pq.ParquetFile(file).read()
        matched_keys = ("instrument_id", "trade_date") if refreshed_reference else KEY_COLUMNS
        if not actual.select(matched_keys).equals(quotes.select(matched_keys)) or set(actual.column_names) != {*KEY_COLUMNS, *FACTORS}:
            raise ValueError(f"Signal keys or schema differ: {relative}")
        index = actual["session_id"].to_numpy()
        if (not np.array_equal(actual["trade_date"].to_numpy(), session_dates[index])
                or not np.array_equal(actual["available_date"].to_numpy(), session_dates[index + 1])):
            raise ValueError(f"Signal date is not the next session: {relative}")
        end = start + len(actual)
        first, last = np.searchsorted(selected, [start, end])
        active_rows = selected[first:last] - start
        positions = restore[first:last]
        fixed = actual
        if refreshed_reference:
            for name in KEY_COLUMNS:
                fixed = fixed.set_column(fixed.schema.get_field_index(name), name, quotes[name])
        for name, stat in results.items():
            want = np.full(len(actual), np.nan)
            want[active_rows] = expected[name][positions]
            got = actual[name].to_numpy()
            if np.isinf(got).any() or np.isinf(want).any():
                raise ValueError(f"Infinite value {name} in {relative}")
            both = np.isfinite(got) & np.isfinite(want)
            null = np.isfinite(got) ^ np.isfinite(want)
            difference = both & ~np.isclose(got, want, atol=ATOL, rtol=RTOL, equal_nan=True)
            stat["compared_non_null"] += int(both.sum())
            stat["null_mismatch"] += int(null.sum())
            stat["value_mismatch"] += int(difference.sum())
            stat["max_abs_error"] = max(stat["max_abs_error"], float(np.max(np.abs(got[both] - want[both]), initial=0)))
            for row in np.flatnonzero(null | difference)[:max(0, 5 - len(stat["examples"]))]:
                stat["examples"].append({"code": actual["instrument_id"][int(row)].as_py(),
                                         "date": str(actual["trade_date"][int(row)].as_py()),
                                         "actual": float(got[row]) if np.isfinite(got[row]) else None,
                                         "expected": float(want[row]) if np.isfinite(want[row]) else None})
            if correction_stage is not None and (rebuild_all or name in CORRECTED):
                fixed = fixed.set_column(fixed.schema.get_field_index(name), name, pa.array(want, from_pandas=True))
        if correction_stage is not None:
            path = correction_stage / relative
            path.parent.mkdir(parents=True)
            pq.write_table(fixed, path, compression="zstd", row_group_size=65_536)
            fixed_parts[relative] = {"rows": len(fixed), "sha256": sha256_file(path),
                                     "non_null": {name: len(fixed) - fixed[name].null_count for name in FACTORS}}
        start = end
        print(f"Checked {relative}", flush=True)
    result = {"rows": start, "partitions": len(parts), "factor_count": len(results), "atol": ATOL, "rtol": RTOL,
              "input_manifest_sha256": {"factors": sha256_file(factor_path), "qfq": sha256_file(qfq_path), **dependencies},
              "factors": results}
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    if correction_stage is not None:
        overrides = () if rebuild_all else CORRECTED
        unexpected = [name for name, stat in results.items()
                      if name not in overrides and (stat["null_mismatch"] or stat["value_mismatch"])]
        if unexpected and not refreshed_reference:
            raise ValueError(f"Unexpected factor differences: {unexpected}")
        settings = {**panel["settings"], "direction_return": "raw close / same-session pre_close - 1"}
        manifest = {**panel, "version": "daily_factors_v5" if rebuild_all else CORRECTED_VERSION,
                    "built_at_utc": datetime.now(timezone.utc).isoformat(),
                    "builder_sha256": sha256_file(Path(__file__)), "settings": settings,
                    "source_factor_manifest_sha256": sha256_file(factor_path),
                    "qfq_manifest_sha256": qfq_hash, "observed_rows": len(selected), "corrected_factors": list(overrides),
                    "recomputed_factors": list(FACTORS) if rebuild_all else list(CORRECTED),
                    "non_null": {name: sum(item["non_null"][name] for item in fixed_parts.values()) for name in FACTORS},
                    "partitions": fixed_parts}
        (correction_stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=FACTOR_ROOT)
    parser.add_argument("--qfq-source", type=Path, default=QFQ_ROOT)
    parser.add_argument("--output", type=Path, default=FACTOR_ROOT.parent / "factor_formula_audit_v3.json")
    parser.add_argument("--corrected-output", type=Path)
    parser.add_argument("--rebuild-all", action="store_true")
    args = parser.parse_args()
    if args.rebuild_all and args.corrected_output is None:
        parser.error("--rebuild-all requires --corrected-output")
    if args.corrected_output is None:
        result = audit(args.source, args.output, qfq_root=args.qfq_source)
    else:
        output = args.corrected_output.resolve()
        with exclusive_lock(output.parent / f".{output.name}.lock"):
            if output.exists():
                parser.error(f"Output already exists: {output}")
            with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
                stage = Path(temporary)
                result = audit(args.source, args.output, stage, qfq_root=args.qfq_source, rebuild_all=args.rebuild_all)
                output.mkdir()
                try:
                    for path in stage.glob("daily/year=*/data.parquet"):
                        destination = output / path.relative_to(stage)
                        destination.parent.mkdir(parents=True)
                        path.replace(destination)
                    (stage / "manifest.json").replace(output / "manifest.json")
                except BaseException:
                    rmtree(output)
                    raise
    for name, row in result["factors"].items():
        if row["null_mismatch"] or row["value_mismatch"]:
            print(name, row["null_mismatch"], row["value_mismatch"], row["examples"][:2])


if __name__ == "__main__":
    main()
