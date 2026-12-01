"""Build scheduled A-share return labels for review from daily OHLC."""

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

from quant_research.daily_factors_v3 import DEFAULT_OUTPUT as FACTOR_ROOT
from quant_research.daily_pit import checked_hash
from quant_research.daily_qfq import DEFAULT_OUTPUT as QFQ_ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT


VERSION = "daily_label_candidates_v1"
DEFAULT_OUTPUT = QFQ_ROOT.parent / VERSION
KEYS = ("instrument_id", "security_id", "trade_date", "available_date", "session_id",
        "canonical_security_day", "observed_trade")
PRICES = ("open", "close", "qfq_log_scale", "qfq_segment_start_session", "trade_status")
LABELS = {
    "close1d": ("close", 0, "close", 1),
    "open1d": ("open", 1, "open", 2),
    "close1d_lag1": ("close", 1, "close", 2),
    "intraday_t1": ("open", 1, "close", 1),
    "overnight_to_entry": ("close", 0, "open", 1),
}


def scheduled_labels(data: pa.Table, open_dates: np.ndarray) -> pa.Table:
    """Match exact sessions by security identity, including across code changes."""
    if not len(data):
        raise ValueError("Expected daily observations")
    trade_dates = data["trade_date"].to_numpy()
    sessions = data["session_id"].to_numpy().astype(np.int64)
    available = data["available_date"].to_numpy()
    if (np.any(sessions < 0) or np.any(sessions + 1 >= len(open_dates))
            or not np.array_equal(trade_dates, open_dates[sessions])
            or not np.array_equal(available, open_dates[sessions + 1])):
        raise ValueError("Input sessions or availability differ from the market calendar")

    ids = pd.factorize(data["security_id"].to_pandas(), sort=False)[0]
    if np.any(ids < 0):
        raise ValueError("Missing security identity")
    canonical = data["canonical_security_day"].to_numpy()
    observed = data["observed_trade"].to_numpy()
    traded = data["trade_status"].to_numpy()
    stride = len(open_dates) + 3
    encoded = ids * stride + sessions
    candidates = np.flatnonzero(canonical)
    order = candidates[np.argsort(encoded[candidates])]
    ordered_keys = encoded[order]
    if np.any(np.diff(ordered_keys) <= 0):
        raise ValueError("Duplicate canonical security-session")

    indices, statuses = {0: np.arange(len(data))}, {}
    for lag in (1, 2):
        requested = encoded + lag
        position = np.searchsorted(ordered_keys, requested)
        clipped = np.minimum(position, len(order) - 1)
        found = (position < len(order)) & (ordered_keys[clipped] == requested)
        matched = order[clipped]
        status = np.full(len(data), "missing_bar", dtype="U14")
        status[sessions + lag > sessions.max()] = "beyond_sample"
        status[found & (traded[matched] == 0)] = "no_trade"
        status[found & (traded[matched] != 0) & ~observed[matched]] = "invalid_trade"
        status[found & observed[matched]] = "observed"
        statuses[lag] = status
        indices[lag] = matched

    def date_after(lag: int) -> pa.Array:
        positions = sessions + lag
        dates = np.full(len(sessions), np.datetime64("NaT", "D"), dtype="datetime64[D]")
        valid = positions < len(open_dates)
        dates[valid] = open_dates[positions[valid]]
        return pa.array(dates, type=pa.date32())

    output = data.select(KEYS)
    for name, lag in (("entry_date", 1), ("exit_date", 2), ("diagnostic_known_date", 2), ("holding_label_known_date", 3)):
        output = output.append_column(name, date_after(lag))
    for name, lag in (("entry_status", 1), ("exit_status", 2)):
        output = output.append_column(name, pa.array(statuses[lag]))
    actual = {key: data[key].to_numpy() for key in ("open", "close")}
    scale = data["qfq_log_scale"].to_numpy()
    segment = data["qfq_segment_start_session"].to_numpy()
    for name, (buy, start, sell, end) in LABELS.items():
        a, b = indices[start], indices[end]
        valid = canonical & observed & (segment[a] == segment[b]) & np.isfinite(scale[a]) & np.isfinite(scale[b])
        for lag in {start, end} - {0}:
            valid &= statuses[lag] == "observed"
        values = np.full(len(data), np.nan)
        values[valid] = (actual[sell][b[valid]] / actual[buy][a[valid]]
                         * np.exp(scale[b[valid]] - scale[a[valid]]) - 1)
        if np.isinf(values).any():
            raise ValueError(f"Non-finite label: {name}")
        output = output.append_column(name, pa.array(values, from_pandas=True))
    return output


def build(stage: Path) -> dict:
    qfq_path, factor_path = QFQ_ROOT / "manifest.json", FACTOR_ROOT / "manifest.json"
    source, factors = (json.loads(p.read_text(encoding="utf-8")) for p in (qfq_path, factor_path))
    if (source["raw_manifest_sha256"] != factors["raw_manifest_sha256"]
            or source["partitions"].keys() != factors["partitions"].keys()):
        raise ValueError("Quote and factor inputs do not share the same dataset")
    calendar_path = ROOT / "data/a_share_full/calendar.parquet"
    calendar = pq.read_table(calendar_path, filters=[("is_open", "=", "1")])
    dates = np.sort(np.asarray(calendar["cal_date"].to_pylist(), dtype="datetime64[D]"))
    if len(np.unique(dates)) != len(dates):
        raise ValueError("Duplicate sessions in calendar")
    parts = {}
    for relative, entry in sorted(source["partitions"].items()):
        path = QFQ_ROOT / relative
        checked_hash(path, entry["sha256"])
        parts[relative] = pq.ParquetFile(path).read(columns=[*KEYS, *PRICES])
    result = scheduled_labels(pa.concat_tables(list(parts.values())), dates)
    counts: Counter = Counter()
    statuses: dict[str, Counter] = {"entry_status": Counter(), "exit_status": Counter()}
    partitions = {}
    offset = 0
    for relative, source_part in parts.items():
        table = result.slice(offset, len(source_part))
        offset += len(table)
        factor_file = FACTOR_ROOT / relative
        checked_hash(factor_file, factors["partitions"][relative]["sha256"])
        factor_keys = pq.ParquetFile(factor_file).read(columns=list(KEYS))
        if not table.select(KEYS).equals(factor_keys):
            raise ValueError(f"Factor and label signal keys differ: {relative}")
        non_null = {name: len(table) - table[name].null_count for name in LABELS}
        counts.update(non_null)
        signals = table.filter(pc.and_(table["canonical_security_day"], table["observed_trade"]))
        for name in statuses:
            statuses[name].update({row["values"]: row["counts"] for row in pc.value_counts(signals[name]).to_pylist()})
        output = stage / relative
        output.parent.mkdir(parents=True)
        pq.write_table(table, output, compression="zstd", row_group_size=65_536)
        partitions[relative] = {"rows": len(table), "non_null": non_null, "sha256": sha256_file(output)}
        print(f"{output.parent.name}  {len(table):,} rows", flush=True)

    opening, immediate, closing = (result[name].to_numpy() for name in ("open1d", "close1d", "close1d_lag1"))
    pairs = {}
    for name, other in (("close1d", immediate), ("close1d_lag1", closing)):
        common = np.isfinite(opening) & np.isfinite(other)
        pairs[name] = {"rows": int(common.sum()), "pearson": float(np.corrcoef(opening[common], other[common])[0, 1]),
                       "mean_absolute_difference": float(np.abs(opening[common] - other[common]).mean())}
    return {
        "version": VERSION, "rows": len(result), "traded_signal_rows": sum(statuses["entry_status"].values()),
        "input_manifest_sha256": {"qfq": sha256_file(qfq_path), "factors": sha256_file(factor_path),
                                  "calendar": sha256_file(calendar_path)},
        "builder_sha256": sha256_file(Path(__file__)), "labels": LABELS, "non_null": counts,
        "endpoint_status_on_traded_signals": statuses, "paired_comparison_with_open1d": pairs,
        "settings": {"entry": "first market session after signal", "exit": "second market session after signal",
                     "price_basis": "adjusted ratio within the same segment", "execution": "scheduled quote proxy",
                     "label_known_dates": "first market session after the last required bar, using daily batch timing"},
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


if __name__ == "__main__":
    main()
