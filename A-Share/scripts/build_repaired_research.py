"""Integrate the corroborated 000018 repair through every research-data dependency.

No 2025/2026 outcome is loaded. Immutable parents remain available as controls.
The minute archive uses an explicit base + replacement-security overlay.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import os
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.close1d_preprocessing import build as prepare
from quant_research.daily_execution_labels import scheduled
from quant_research.factor_formula_audit import reconstruct, FACTORS
from verify_daily_price_repair_impact import corrected_pair
from audit_research_data import calendar, relative, MINUTES, RAW, OUTPUT as AUDIT
from audit_research_factors import benchmark, reconstruct_chain
from build_daily_research_panel import TARGETS
from build_execution_window_labels import execution_fields

DEST = ROOT / "data/processed/a_share_repaired_research_v24"
LABELS = ROOT / "data/processed/a_share_execution_window_labels_repaired_v24"
INPUTS = ROOT / "data/processed/a_share_seasoned_inputs_repaired_v24"
CONFIG = ROOT / "config/close1d_repaired_v24.yaml"
SID = "sz.000018"
END = pd.Timestamp("2025-01-01")
OLD_LABELS = ROOT / "data/processed/a_share_execution_window_labels_v8"


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


def write(path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(table, pd.DataFrame):
        table = pa.Table.from_pandas(table, preserve_index=False)
    pq.write_table(table, path, compression="zstd", row_group_size=65536)
    return dict(rows=len(table), sha256=sha256_file(path))


def patch(table, replacement, columns):
    """Replace only exact stable-security/date keys, preserving source row order/types."""
    frame = table.select(["security_id", "trade_date"]).to_pandas(date_as_object=False)
    idx = pd.MultiIndex.from_frame(frame)
    repl = replacement.copy()
    repl.trade_date = pd.to_datetime(repl.trade_date)
    repl = repl.set_index(["security_id", "trade_date"], verify_integrity=True)
    position = repl.index.get_indexer(idx)
    use = position >= 0
    assert (frame.loc[use, "security_id"] == SID).all()
    for name in columns:
        original = table[name].to_numpy(zero_copy_only=False).copy()
        original[use] = repl[name].to_numpy()[position[use]]
        field = table.schema.field(name)
        table = table.set_column(
            table.schema.get_field_index(name),
            field,
            pa.array(original, type=field.type, from_pandas=True),
        )
    return table


def safe_daily(path, target_columns):
    """Keep all 2024 features but never load returns whose maturity crosses the seal."""
    schema = pq.read_schema(path)
    base = pq.ParquetFile(path).read(
        columns=[n for n in schema.names if n not in target_columns]
    )
    keys = base.select(["security_id", "trade_date"]).to_pandas(date_as_object=False)
    index = pd.MultiIndex.from_frame(keys)
    for name in target_columns:
        known = (
            "diagnostic_known_date"
            if name in {"signal_close1d", "overnight_to_entry", "intraday_t1"}
            else ("label5d_known_date" if name.endswith("5d") else "label1d_known_date")
        )
        eligible = pq.read_table(
            path,
            columns=["security_id", "trade_date", name],
            filters=[(known, "<", END)],
        ).to_pandas(date_as_object=False)
        values = (
            eligible.set_index(["security_id", "trade_date"])[name]
            .reindex(index)
            .to_numpy()
        )
        base = base.append_column(
            schema.field(name),
            pa.array(values, type=schema.field(name).type, from_pandas=True),
        )
    return base.select(schema.names)


def rebuild_minutes(before, after):
    manifest = load(MINUTES / "manifest.json")
    index = pd.read_parquet(
        MINUTES / manifest["security_days"],
        filters=[("instrument_id", "=", SID), ("trade_date", "<", END)],
    )
    index.trade_date = pd.to_datetime(index.trade_date)
    delta = pd.Series(
        after["qfq_log_scale"].to_numpy() - before["qfq_log_scale"].to_numpy(),
        index=pd.to_datetime(after["trade_date"].to_numpy()),
    )
    assert delta.index.is_unique
    jobs = [
        (int(part), group) for part, group in index.groupby("bar_partition", sort=False)
    ]

    def read(job):
        part, chosen = job
        meta = manifest["bar_partitions"][str(part)]
        path = MINUTES / meta["path"]
        assert sha256_file(path) == meta["sha256"]
        bars = pd.read_parquet(
            path, filters=[("instrument_id", "=", SID), ("trade_date", "<", END)]
        )
        bars.trade_date = pd.to_datetime(bars.trade_date)
        bars = bars.merge(
            chosen[["instrument_id", "trade_date"]],
            on=["instrument_id", "trade_date"],
            validate="many_to_one",
        )
        bars.anchor_date = pd.to_datetime(bars.anchor_date)
        day, anchor = (
            delta.reindex(bars.trade_date).to_numpy(),
            delta.reindex(bars.anchor_date).to_numpy(),
        )
        assert np.isfinite(day).all() and np.isfinite(anchor).all()
        bars["repair_scale_ratio"] = np.exp(day - anchor)
        old = bars.qfq_multiplier.to_numpy().copy()
        bars.qfq_multiplier *= bars.repair_scale_ratio
        for col in ["open", "high", "low", "close"]:
            bars["qfq_" + col] = bars[col] * bars.qfq_multiplier
        np.testing.assert_allclose(
            bars.qfq_multiplier / old, bars.repair_scale_ratio, rtol=0, atol=5e-15
        )
        return bars

    with ThreadPoolExecutor(max_workers=12) as pool:
        frames = list(pool.map(read, jobs))
    bars = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["trade_date", "timestamp"])
        .reset_index(drop=True)
    )
    assert not bars.duplicated(["instrument_id", "timestamp"]).any()
    group = bars.groupby(["instrument_id", "trade_date"], sort=False)
    valid = (
        group.timestamp.diff().eq(pd.Timedelta(minutes=5))
        & bars.quote_valid
        & group.quote_valid.shift().eq(True)
    )
    prior = group.qfq_close.shift()
    previous_returns = bars.return_5m.copy()
    bars.return_5m = (bars.qfq_close / prior - 1).where(valid)
    np.testing.assert_allclose(
        bars.return_5m, previous_returns, rtol=0, atol=2e-14, equal_nan=True
    )
    ratio = bars.groupby("trade_date").repair_scale_ratio.first()
    index["repair_scale_ratio"] = index.trade_date.map(ratio)
    for field in ["preclose1455", "tail_vwap"]:
        index[field] *= index.repair_scale_ratio
    assert index.repair_scale_ratio.notna().all()
    meta = write(DEST / "five_minute/replacements.parquet", bars)
    idx = write(DEST / "five_minute/security_days_replacement.parquet", index)
    save(
        DEST / "five_minute/manifest.json",
        {
            "layout": "immutable_parent_with_whole_security_replacement",
            "base": str(MINUTES.relative_to(ROOT)),
            "base_manifest_sha256": sha256_file(MINUTES / "manifest.json"),
            "security_id": SID,
            "research_end_exclusive": "2025-01-01",
            "holdout_accessed": False,
            "replacement_bars": {"path": "replacements.parquet", **meta},
            "replacement_security_days": {
                "path": "security_days_replacement.parquet",
                **idx,
            },
            "resolution": "For this security before cutoff use only replacements; for all other keys use the immutable parent, with the same strict date predicate.",
            "price_rule": "new_multiplier=old_multiplier*exp(delta_log_scale_day-delta_log_scale_anchor); amount/shares/raw OHLC unchanged",
        },
    )
    print(
        "Rebuilt all minute OHLC for security",
        len(bars),
        "bars;",
        len(index),
        "days",
        flush=True,
    )
    return bars, index


def sid_labels(after, index, days):
    quotes = {"auction": None}
    for field in ["preclose1455", "tail_vwap"]:
        quotes[field] = index[["instrument_id", "trade_date", field]].dropna().copy()
    return (
        scheduled(after, days, quotes, daily_fallbacks=True, adjusted_minute=True)
        .to_pandas(date_as_object=False)
        .rename(columns=TARGETS)
    )


def build_data():
    if (DEST / "manifest.json").exists():
        return
    DEST.mkdir(parents=True, exist_ok=True)
    before, after = corrected_pair(
        load(AUDIT / "daily_source_quality.json")["verified_price_repair"]
    )
    assert pd.to_datetime(after["trade_date"].to_numpy()).max() < END
    active = (
        after["observed_trade"].to_numpy() & after["canonical_security_day"].to_numpy()
    )
    before_active = before.filter(pa.array(active)).to_pandas()
    after_active = after.filter(pa.array(active)).to_pandas()
    chain, chain_audit = reconstruct_chain(after.to_pandas())
    days = calendar()
    left, right = (
        reconstruct(x, benchmark(days)) for x in [before_active, after_active]
    )
    assert set(right) == set(FACTORS) and len(right) == 61
    factor = after.select(["security_id", "trade_date"]).to_pandas(date_as_object=False)
    for field in FACTORS:
        values = np.full(len(after), np.nan)
        values[active] = right[field]
        factor[field] = values
    factor_delta = sum(
        int(
            (~np.isclose(left[f], right[f], atol=1e-8, rtol=1e-6, equal_nan=True)).sum()
        )
        for f in FACTORS
    )
    write(DEST / "provenance/security_before_qfq.parquet", before)
    write(DEST / "provenance/security_after_qfq.parquet", after)
    write(DEST / "provenance/security_factors.parquet", factor)
    bars, index = rebuild_minutes(before, after)
    labels = sid_labels(after, index, days)
    write(DEST / "provenance/security_labels.parquet", labels)
    tail = bars.loc[bars.timestamp.dt.strftime("%H:%M").eq("14:55")].copy()
    points = execution_fields(tail).set_index(["security_id", "trade_date"])
    target = after.select(["security_id", "trade_date", "available_date"]).to_pandas(
        date_as_object=False
    )
    cal = pd.DatetimeIndex(days)
    sessions = pd.Index(days).get_indexer(
        target.trade_date.to_numpy(dtype="datetime64[D]")
    )
    entry = np.full(len(target), np.datetime64("NaT"), dtype="datetime64[ns]")
    exit_ = entry.copy()
    known = entry.copy()
    for out, lag in [(entry, 1), (exit_, 6), (known, 7)]:
        good = sessions + lag < len(cal)
        out[good] = cal.to_numpy()[sessions[good] + lag]
    target["entry_date"], target["exit5d_date"], target["label5d_known_date"] = (
        entry,
        exit_,
        known,
    )
    a = points.reindex(
        pd.MultiIndex.from_arrays(
            [target.security_id, target.entry_date], names=points.index.names
        )
    )
    b = points.reindex(
        pd.MultiIndex.from_arrays(
            [target.security_id, target.exit5d_date], names=points.index.names
        )
    )
    av, bv = a.execution_qfq_vwap.to_numpy(), b.execution_qfq_vwap.to_numpy()
    good = (
        (
            a.qfq_segment_start_session.to_numpy()
            == b.qfq_segment_start_session.to_numpy()
        )
        & np.isfinite(av)
        & np.isfinite(bv)
        & (av > 0)
        & (bv > 0)
    )
    target["vwap5d"] = np.divide(bv, av, out=np.full(len(av), np.nan), where=good) - 1
    write(DEST / "provenance/security_execution_labels.parquet", target)
    source = load(RAW / "manifest.json")
    old_labels = load(OLD_LABELS / "manifest.json")
    revised = after.to_pandas(date_as_object=False)
    # Verify the independent pre-repair formulas against frozen values before replacing them.
    reference = []
    for year in range(2010, 2025):
        reference.append(
            pq.read_table(
                RAW / relative(year),
                columns=["security_id", "trade_date", *FACTORS],
                filters=[("security_id", "=", SID)],
            ).to_pandas(date_as_object=False)
        )
    reference = pd.concat(reference, ignore_index=True).set_index(
        ["security_id", "trade_date"]
    )
    old_factor = before.select(["security_id", "trade_date"]).to_pandas(
        date_as_object=False
    )
    for field in FACTORS:
        v = np.full(len(before), np.nan)
        v[active] = left[field]
        old_factor[field] = v
    old_factor = old_factor.set_index(["security_id", "trade_date"]).reindex(
        reference.index
    )
    np.testing.assert_allclose(
        reference[list(FACTORS)],
        old_factor[list(FACTORS)],
        atol=1e-8,
        rtol=1e-6,
        equal_nan=True,
    )
    before_keys = before.select(["security_id", "trade_date"]).to_pandas(
        date_as_object=False
    )
    after_keys = after.select(["security_id", "trade_date"]).to_pandas(
        date_as_object=False
    )
    assert before_keys.equals(after_keys)
    changed_base = []
    for field in after.column_names:
        if not before[field].equals(after[field]):
            changed_base.append(field)

    def year_job(year):
        rel = relative(year)
        path = RAW / rel
        assert sha256_file(path) == source["partitions"][rel]["sha256"]
        frame = (
            safe_daily(path, source["target_columns"])
            if year == 2024
            else pq.ParquetFile(path).read()
        )
        frame = patch(frame, revised, changed_base)
        frame = patch(frame, factor, list(FACTORS))
        frame = patch(frame, labels, source["target_columns"])
        # Full-key tables allow an exact annual join without filtering on future outcomes.
        old = OLD_LABELS / old_labels["partitions"][str(year)]["path"]
        assert sha256_file(old) == old_labels["partitions"][str(year)]["sha256"]
        meta = pq.ParquetFile(old).read(
            columns=[
                "security_id",
                "trade_date",
                "entry_date",
                "exit5d_date",
                "label5d_known_date",
            ]
        )
        elig = pq.read_table(
            old,
            columns=["security_id", "trade_date", "vwap5d"],
            filters=[("label5d_known_date", "<", END)],
        ).to_pandas(date_as_object=False)
        key = meta.select(["security_id", "trade_date"]).to_pandas(date_as_object=False)
        y = (
            elig.set_index(["security_id", "trade_date"])
            .vwap5d.reindex(pd.MultiIndex.from_frame(key))
            .to_numpy()
        )
        label = meta.append_column("vwap5d", pa.array(y, from_pandas=True))
        label = patch(label, target, ["vwap5d"])
        record = write(LABELS / f"labels/year={year}/data.parquet", label)
        np.testing.assert_array_equal(
            frame["security_id"].to_numpy(), label["security_id"].to_numpy()
        )
        np.testing.assert_array_equal(
            frame["trade_date"].to_numpy().astype("datetime64[D]"),
            label["trade_date"].to_numpy().astype("datetime64[D]"),
        )
        frame = frame.append_column("execution_vwap5d", label["vwap5d"])
        rec = write(DEST / rel, frame)
        other = frame["security_id"].to_numpy() != SID
        parent = pq.ParquetFile(path).read(columns=[*changed_base, *FACTORS])
        # Other stocks' raw features never change; their transformed ranks may change later.
        for f in [*changed_base, *FACTORS]:
            assert (
                frame[f]
                .filter(pa.array(other))
                .equals(parent[f].filter(pa.array(other)))
            ), (year, f)
        print("Rebuilt research partition", year, flush=True)
        return (
            rel,
            rec,
            str(year),
            dict(path=f"labels/year={year}/data.parquet", **record),
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(year_job, range(2010, 2025)))
    parts = {a: b for a, b, _, _ in results}
    lp = {c: d for _, _, c, d in results}
    save(
        LABELS / "manifest.json",
        dict(
            protocol="execution_window_vwap5d_repaired_v24",
            holdout_accessed=False,
            research_end_exclusive="2025-01-01",
            window=["14:50", "14:55"],
            partitions=lp,
            definition="adjusted price at t+6 divided by t+1 minus one",
            daily_manifest_path=str(DEST.relative_to(ROOT)),
            minute_manifest_sha256=sha256_file(DEST / "five_minute/manifest.json"),
            parent_label_manifest_sha256=sha256_file(OLD_LABELS / "manifest.json"),
        ),
    )
    report = {
        **source,
        "state": "frozen_repaired_research_only",
        "start_date": "2010-01-04",
        "end_date": "2024-12-31",
        "rows": sum(x["rows"] for x in parts.values()),
        "partitions": parts,
        "target_columns": [*source["target_columns"], "execution_vwap5d"],
        "parent_manifest_sha256": sha256_file(RAW / "manifest.json"),
        "holdout_accessed": False,
        "research_end_exclusive": "2025-01-01",
        "repair": {
            "security_id": SID,
            "trade_date": "2013-06-21",
            "before_close": 9.92,
            "after_close": 10.03,
            "material_factor_cells": factor_delta,
            "minute_bars": len(bars),
            "changed_base_fields": changed_base,
            "daily_chain_audit": chain_audit,
            "impact_manifest_sha256": sha256_file(
                ROOT
                / "data/processed/a_share_verified_daily_repair_impact_v1/manifest.json"
            ),
        },
        "derived_lineage": {
            "labels": str(LABELS.relative_to(ROOT)),
            "labels_manifest_sha256": sha256_file(LABELS / "manifest.json"),
            "minutes_manifest_sha256": sha256_file(DEST / "five_minute/manifest.json"),
        },
        "legacy_full_period_counts": "Original parent totals are not carried forward as repaired research-only totals.",
    }
    for key in ["observed_trades", "non_null", "frozen_at_utc", "upstream"]:
        report.pop(key, None)
    report["settings"]["signal_date_window"] = {
        "start": "2010-01-04",
        "end": "2024-12-31",
    }
    save(DEST / "manifest.json", report)
    print(
        "Published repaired daily, labels and minute overlay",
        report["repair"],
        flush=True,
    )


def main():
    build_data()
    if not (INPUTS / "manifest.json").exists():
        INPUTS.mkdir(parents=True, exist_ok=True)
        manifest = prepare(INPUTS, CONFIG, workers=4)
        save(INPUTS / "manifest.json", manifest)
        print("Published prepared inputs", manifest["rows"], flush=True)


if __name__ == "__main__":
    main()
