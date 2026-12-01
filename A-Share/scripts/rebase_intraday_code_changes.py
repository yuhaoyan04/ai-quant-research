"""Rebuild the five-minute shards affected by confirmed historical stock code changes."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from shutil import copy2

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from build_intraday_5m_qfq import DAY_KEYS, META, SPARSE_SOURCES, quote_endpoints, standard_types
from build_minute_qfq import PRICE, save_json, save_parquet
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock


def affected_paths(key: Path, codes: list[str], endpoints: Path) -> bool:
    if key.parts[0] == "source=archive_1m":
        return f"{key.parts[-2].lower()}.{key.name}" in codes
    for part in key.parts[1:]:
        if re.fullmatch(r"(?:sh|sz|bj)\.?\d{6}", part):
            return part[:2] + "." + part[-6:] in codes
    return len(pq.read_table(endpoints, columns=["instrument_id"], filters=[("instrument_id", "in", codes)])) > 0


def rebase(bars: pd.DataFrame, endpoints: pd.DataFrame, quotes: pd.DataFrame, codes: list[str],
           sparse: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    affected = bars["instrument_id"].isin(codes)
    aligned = bars.loc[affected].drop(columns=META).merge(quotes, on=DAY_KEYS, how="inner", validate="many_to_one")
    for price in PRICE:
        aligned[f"qfq_{price}"] = aligned[price] * aligned["qfq_multiplier"]
    aligned = standard_types(aligned[bars.columns])
    combined = pd.concat([bars.loc[~affected], aligned], ignore_index=True)
    combined = combined.sort_values([*DAY_KEYS, "timestamp"], ignore_index=True)
    return combined, quote_endpoints(combined, endpoints, sparse)


def stage_file(source: Path, output: Path, *, pin: bool = False) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(output.suffix + ".linking")
    temp.unlink(missing_ok=True)
    if pin:
        copy2(source, temp)
    else:
        temp.symlink_to(os.path.relpath(source, output.parent))
    temp.replace(output)


def build(source: Path, output: Path, daily: Path, code_changes: Path, *, candidates: list[str] | None = None) -> dict:
    changes = pd.read_csv(code_changes)
    codes = sorted(set(changes["prior_instrument_id"]) | set(changes["new_instrument_id"]))
    daily_hash = json.loads((daily / "daily_manifest.json").read_text())["upstream_manifest_sha256"]
    correction = {"daily_qfq_manifest_sha256": daily_hash, "code_changes_sha256": sha256_file(code_changes),
                  "working_directory": str(source)}
    settings = output / "rebase_settings.json"
    if settings.exists() and json.loads(settings.read_text()) != correction:
        raise ValueError("Output belongs to a different daily code correction")
    save_json(settings, correction)
    quotes = pd.concat([pq.read_table(part, columns=[*DAY_KEYS, *META], filters=[("instrument_id", "in", codes)])
                        .to_pandas(date_as_object=False)
                        for part in sorted(daily.glob("daily/year=*/data.parquet"))], ignore_index=True)
    if not set(quotes["instrument_id"]).issubset(codes) or quotes.duplicated(DAY_KEYS).any():
        raise ValueError("Invalid corrected daily keys")
    if candidates:
        paths = sorted({path for name in candidates
                        for path in (source / "candidates" / name).glob("audit/source=*/**/manifest.json")})
    else:
        paths = [*sorted(source.glob("audit/source=*/**/manifest.json")),
                 *sorted(source.glob("candidates/*/audit/source=*/**/manifest.json"))]
    counts = {"scanned": len(paths), "reused": 0, "rebased": 0, "removed": 0, "already_current": 0}
    for receipt in paths:
        relative = receipt.relative_to(source)
        destination = output / relative
        root = Path(*relative.parts[:2]) if relative.parts[0] == "candidates" else Path()
        key = relative.parent.relative_to(root / "audit")
        bars = root / "bars" / key / "data.parquet"
        endpoints = relative.parent / "endpoints.parquet"
        checked = root / "acceptance/shards" / key
        digest = sha256_file(receipt)
        omitted = destination.with_name("outside_effective_codes.json")
        if omitted.is_file() and json.loads(omitted.read_text())["prior_receipt_sha256"] == digest:
            counts["already_current"] += 1
            continue
        if destination.is_file():
            existing = json.loads(destination.read_text())
            if (existing.get("prior_receipt_sha256") or sha256_file(destination)) == digest:
                counts["already_current"] += 1
                continue
        info = json.loads(receipt.read_text())
        if not affected_paths(key, codes, source / endpoints):
            stage_file(source / bars, output / bars)
            stage_file(source / endpoints, output / endpoints)
            for name in ("stock_days.parquet", "checked.json"):
                cache = checked / name
                if (source / cache).exists():
                    stage_file(source / cache, output / cache)
            stage_file(receipt, destination, pin=True)
            counts["reused"] += 1
        else:
            raw_bars = pd.read_parquet(source / bars)
            raw_endpoints = pd.read_parquet(source / endpoints)
            fixed, fixed_endpoints = rebase(raw_bars, raw_endpoints, quotes, codes,
                                           key.parts[0].removeprefix("source=") in SPARSE_SOURCES)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if fixed.empty:
                save_json(omitted, {"prior_receipt_sha256": digest, "stock_days": len(raw_endpoints)})
                destination.unlink(missing_ok=True)
                counts["removed"] += 1
                continue
            if not np.array_equal(fixed_endpoints["bars_present"].to_numpy(),
                                  fixed.groupby(DAY_KEYS, sort=False).size().to_numpy()):
                raise ValueError(f"Corrected endpoint counts differ from the bars: {relative}")
            save_parquet(output / bars, fixed)
            save_parquet(output / endpoints, fixed_endpoints)
            info.update(rows=len(fixed), stock_days=len(fixed_endpoints), prior_receipt_sha256=digest,
                        bars_sha256=sha256_file(output / bars), endpoints_sha256=sha256_file(output / endpoints),
                        preclose1455=int(fixed_endpoints["preclose1455"].notna().sum()),
                        tail_vwap=int(fixed_endpoints["tail_vwap"].notna().sum()))
            save_json(destination, info)
            counts["rebased"] += 1
        omitted.unlink(missing_ok=True)
    if not candidates:
        save_json(output / "rebase_progress.json", {**correction, **counts})
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--daily", type=Path, required=True)
    parser.add_argument("--code-changes", type=Path, required=True)
    parser.add_argument("--candidate", action="append", help="rebase only this named candidate directory")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if source == output or source in output.parents or output in source.parents:
        parser.error("The source and corrected output must be separate directories")
    if args.candidate and any(not re.fullmatch(r"[a-zA-Z0-9_-]+", name) for name in args.candidate):
        parser.error("Expected candidate directory names")
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output / ".acceptance.lock"):
        print(build(source, output, args.daily, args.code_changes, candidates=args.candidate), flush=True)


if __name__ == "__main__":
    main()
