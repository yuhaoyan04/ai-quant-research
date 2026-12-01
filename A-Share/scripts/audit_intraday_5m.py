"""Reconcile committed five-minute bars against the pinned daily snapshot."""

from __future__ import annotations

import argparse
import errno
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from build_intraday_5m_qfq import (
    BASE, DAY_KEYS, DEFAULT, FALLBACK_PARTITIONS, MINUTE_ROOT, PRICE, SPARSE_SOURCES,
    coverage_by_year, publish_endpoints, quote_endpoints, save_json, save_parquet,
)
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock


TOLERANCE = 0.005
BAR_FIELDS = [*DAY_KEYS, "timestamp", *PRICE, *(f"qfq_{price}" for price in PRICE),
              "qfq_multiplier", "shares", "amount", "quote_valid", "trades_valid"]
ACCEPTANCE_VERSION = 3
TOTAL_DIFFERENCE = "daily_total_mismatch"
BEIJING_BLOCKS = BASE / "bse_session_reference_v1/block_trades/beijing_block_trades.parquet"
SHARD_CHECK_VERSION = 1
PRICE_RANGE_MARGIN = 0.20


def alternative_source(relative: Path) -> str | None:
    directory, source = relative.parts[:2]
    return f"{directory}/{source}" if directory == "candidates" or source in FALLBACK_PARTITIONS else None


def digest_reference(root: Path, daily_parts: list[Path], inputs) -> str:
    manifest_sha = sha256_file(root / "daily_manifest.json")
    inputs.update(f"acceptance-version={ACCEPTANCE_VERSION}\n".encode())
    inputs.update(manifest_sha.encode())
    for part in daily_parts:
        inputs.update(f"{part.relative_to(root)}={sha256_file(part)}\n".encode())
    return manifest_sha


def key_codes(table: pd.DataFrame) -> np.ndarray:
    codes = table["instrument_id"]
    exchange = codes.str[:2].map({"sh": 0, "sz": 1, "bj": 2}).to_numpy(dtype=np.int64)
    ticker = codes.str[3:].to_numpy(dtype=np.int64)
    date = table["trade_date"].to_numpy(dtype="datetime64[D]").astype(np.int64)
    return ((exchange * 1_000_000 + ticker) << 32) | date


def aggregate_bars(path: Path) -> pd.DataFrame:
    bars = pq.ParquetFile(path).read(columns=BAR_FIELDS).to_pandas()
    clock = bars["timestamp"].dt.hour * 60 + bars["timestamp"].dt.minute
    prices = bars[PRICE].to_numpy(dtype=float)
    adjusted = bars[[f"qfq_{price}" for price in PRICE]].to_numpy(dtype=float)
    multiplier = bars["qfq_multiplier"].to_numpy(dtype=float)
    shares = bars["shares"].to_numpy(dtype=float, na_value=np.nan)
    amount = bars["amount"].to_numpy(dtype=float)
    valid_session = ((clock.between(575, 690) | clock.between(785, 900)) & clock.mod(5).eq(0)
                     & bars["timestamp"].eq(bars["timestamp"].dt.floor("min"))
                     & bars["timestamp"].dt.normalize().eq(bars["trade_date"]))
    valid_prices = (np.isfinite(prices).all(axis=1) & (prices > 0).all(axis=1)
                    & (prices[:, 1] >= prices.max(axis=1)) & (prices[:, 2] <= prices.min(axis=1)))
    valid_adjustment = (np.isfinite(multiplier) & (multiplier > 0)
                        & np.isfinite(adjusted).all(axis=1) & (adjusted > 0).all(axis=1)
                        & np.isclose(adjusted, prices * multiplier[:, None], rtol=1e-12, atol=0).all(axis=1))
    valid_trades = (np.isfinite(shares) & np.isfinite(amount) & (shares >= 0) & (amount >= 0)
                    & (shares == np.rint(shares)) & ((shares == 0) == (amount == 0)))
    valid = (valid_session & valid_prices & valid_adjustment & valid_trades
             & bars["quote_valid"].eq(True).fillna(False) & bars["trades_valid"].eq(True).fillna(False)
             & ~bars.duplicated([*DAY_KEYS, "timestamp"], keep=False))
    return bars.assign(valid=valid).groupby(DAY_KEYS, sort=False).agg(
        bars=("timestamp", "size"), valid=("valid", "all"), shares=("shares", "sum"), amount=("amount", "sum"),
        min_multiplier=("qfq_multiplier", "min"), max_multiplier=("qfq_multiplier", "max")).reset_index()


def check_shard(output: Path, receipt: Path, fingerprint: str) -> tuple[pd.DataFrame, str | None]:
    key = receipt.parent.relative_to(output / "audit")
    path = output / "bars" / key / "data.parquet"
    endpoints = receipt.parent / "endpoints.parquet"
    cache = output / "acceptance/shards" / key
    metadata = cache / "checked.json"
    report = cache / "stock_days.parquet"
    try:
        info = json.loads(receipt.read_text())
        stats = [[item.stat().st_size, item.stat().st_mtime_ns] for item in (path, endpoints)]
        signature = {"version": SHARD_CHECK_VERSION, "manifest_sha256": fingerprint, "files": stats}
        if metadata.exists() and report.exists() and json.loads(metadata.read_text()) == signature:
            return pd.read_parquet(report), None
        if sha256_file(path) != info["bars_sha256"]:
            raise ValueError("bar checksum differs from the source receipt")
        if "endpoints_sha256" in info and sha256_file(endpoints) != info["endpoints_sha256"]:
            raise ValueError("endpoint checksum differs from the source receipt")
        days = aggregate_bars(path)
        registered = pd.read_parquet(endpoints, columns=[*DAY_KEYS, "bars_present"])
        if (len(days) != info["stock_days"] or days["bars"].sum() != info["rows"]
                or len(registered) != len(days)):
            raise ValueError("bar or stock-day count differs from the source receipt")
        registered["trade_date"] = registered["trade_date"].astype(days["trade_date"].dtype)
        days = days.merge(registered, on=DAY_KEYS, how="outer", validate="one_to_one")
        key_codes(days)
        days["valid"] = days["valid"].fillna(False) & days["bars"].eq(days.pop("bars_present")) & days["bars"].between(1, 48)
        if signature["files"] != [[item.stat().st_size, item.stat().st_mtime_ns] for item in (path, endpoints)]:
            raise ValueError("bar or endpoint shard changed during its audit")
        save_parquet(report, days)
        save_json(metadata, signature)
        return days, None
    except (OSError, ValueError, TypeError, KeyError) as error:
        return pd.DataFrame(), f"{key}: {error}"


def compare_daily(daily: pd.DataFrame, actual: pd.DataFrame) -> pd.DataFrame:
    expected = key_codes(daily)
    if len(np.unique(expected)) != len(expected):
        raise ValueError("Daily reference contains duplicate security-days")
    matches = actual.reindex(expected)
    missing = matches["bars"].isna().to_numpy()
    duplicates = matches["duplicate"].eq(True).to_numpy()
    structural = (matches["valid"].eq(True) & matches["shares"].gt(0) & matches["amount"].gt(0)).fillna(False).to_numpy(dtype=bool)
    multiplier = daily["qfq_multiplier"].to_numpy()
    adjusted = (np.isclose(matches["min_multiplier"], multiplier, rtol=1e-12, atol=0)
                & np.isclose(matches["max_multiplier"], multiplier, rtol=1e-12, atol=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        share_error = matches["shares"].to_numpy(dtype=float) / daily["volume"].to_numpy() - 1
        amount_error = matches["amount"].to_numpy(dtype=float) / daily["amount"].to_numpy() - 1
    totals = (np.abs(share_error) <= TOLERANCE) & (np.abs(amount_error) <= TOLERANCE)
    reason = np.select([missing, duplicates, ~structural, ~adjusted, ~totals],
                       ["missing_bars", "duplicate_day", "invalid_bar", "adjustment_mismatch", "daily_total_mismatch"],
                       default="accepted")
    return daily[DAY_KEYS].assign(reason=reason, share_relative_error=share_error, amount_relative_error=amount_error)


def audit(output: Path, daily_root: Path, workers: int = 8) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output / ".acceptance.lock"):
        receipts = sorted(output.glob("audit/source=*/**/manifest.json"))
        candidates = sorted(output.glob("candidates/*/audit/source=*/**/manifest.json"))
        daily_parts = sorted(daily_root.glob("daily/year=*/data.parquet"))
        if not daily_parts:
            raise ValueError("Daily reference partitions are missing")
        inputs = hashlib.sha256()
        daily_sha = digest_reference(daily_root, daily_parts, inputs)
        errors = []
        pieces = []
        candidate_days: dict[str, list[pd.DataFrame]] = {}
        row_count = 0
        progress = output / "acceptance_progress.json"

        def inspect(receipt: Path) -> tuple[str, pd.DataFrame, str | None]:
            relative = receipt.relative_to(output)
            root = output.joinpath(*relative.parts[:2]) if relative.parts[0] == "candidates" else output
            digest = sha256_file(receipt)
            return digest, *check_shard(root, receipt, digest)

        paths = [*candidates, *receipts]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(paths), 100):
                batch = paths[start:start + 100]
                for receipt, (digest, days, error) in zip(batch, pool.map(inspect, batch), strict=True):
                    relative = receipt.relative_to(output)
                    inputs.update(f"{relative}={digest}\n".encode())
                    if error is not None:
                        errors.append(error)
                    elif not days.empty:
                        row_count += int(days["bars"].sum())
                        days.index = key_codes(days)
                        fallback = alternative_source(relative)
                        if fallback is not None:
                            candidate_days.setdefault(fallback, []).append(
                                days.drop(columns=DAY_KEYS).assign(receipt=str(relative)))
                        else:
                            pieces.append(days.drop(columns=DAY_KEYS))
                save_json(progress, {"state": "auditing", "shards_checked": start + len(batch), "shards": len(paths),
                                     "bars_checked": row_count, "shard_errors": len(errors)})
        actual = pd.concat(pieces) if pieces else pd.DataFrame(
            columns=["bars", "valid", "shares", "amount", "min_multiplier", "max_multiplier"])
        actual["duplicate"] = actual.index.duplicated(keep=False)
        actual = actual.loc[~actual.index.duplicated()]
        alternatives = []
        for group in candidate_days.values():
            alternative = pd.concat(group)
            alternative["duplicate"] = alternative.index.duplicated(keep=False)
            alternatives.append(alternative.loc[~alternative.index.duplicated()])
        expected_days = 0
        by_year_exchange = []
        backlog = []
        replacements = []
        warnings = []
        unexpected = 0
        within_reference_years = 0
        session_offsets = actual.index.to_numpy(dtype=np.int64) & 0xffffffff
        for path in daily_parts:
            daily = pd.read_parquet(path, columns=[*DAY_KEYS, "volume", "amount", "qfq_multiplier"])
            year = int(path.parent.name.removeprefix("year="))
            start = np.datetime64(f"{year}-01-01", "D").astype(np.int64)
            end = np.datetime64(f"{year + 1}-01-01", "D").astype(np.int64)
            annual = actual.loc[(session_offsets >= start) & (session_offsets < end)]
            expected_days += len(daily)
            within_reference_years += len(annual)
            unexpected += int((~annual.index.isin(key_codes(daily))).sum())
            compared = compare_daily(daily, annual)
            discrepancies = compared.loc[compared["reason"].eq(TOTAL_DIFFERENCE)].assign(receipt=None)
            for alternative in alternatives:
                failed = compared["reason"].ne("accepted")
                if not failed.any():
                    break
                trial = compare_daily(daily.loc[failed], alternative)
                differing = trial.loc[trial["reason"].eq(TOTAL_DIFFERENCE) & ~trial.index.isin(discrepancies.index)].copy()
                if not differing.empty:
                    differing["receipt"] = alternative.loc[key_codes(differing), "receipt"].to_numpy()
                    discrepancies = pd.concat([discrepancies, differing])
                available = trial["reason"].ne("missing_bars") & compared.loc[trial.index, "reason"].eq("missing_bars")
                available_rows = trial.index[available]
                compared.loc[available_rows, ["reason", "share_relative_error", "amount_relative_error"]] = trial.loc[
                    available_rows, ["reason", "share_relative_error", "amount_relative_error"]]
                repaired = trial.loc[trial["reason"].eq("accepted"), DAY_KEYS].copy()
                if not repaired.empty:
                    repaired["receipt"] = alternative.loc[key_codes(repaired), "receipt"].to_numpy()
                    replacements.append(repaired)
                    compared.loc[repaired.index, "reason"] = "accepted"
            discrepancies = discrepancies.loc[compared.loc[discrepancies.index, "reason"].ne("accepted")]
            if not discrepancies.empty:
                warnings.append(discrepancies.drop(columns="reason"))
                alternative_discrepancies = discrepancies.loc[discrepancies["receipt"].notna(), [*DAY_KEYS, "receipt"]]
                replacements.append(alternative_discrepancies)
                compared.loc[discrepancies.index, "reason"] = "accepted"
            backlog.append(compared.loc[compared["reason"].ne("accepted")])
            totals = compared.groupby([compared["instrument_id"].str[:2].rename("exchange"), "reason"]).size()
            by_year_exchange.extend(totals.rename("stock_days").reset_index().assign(year=year).to_dict("records"))
        backlog_frame = pd.concat(backlog, ignore_index=True)
        counts = backlog_frame["reason"].value_counts().to_dict()
        backlog_path = output / "acceptance_backlog.parquet"
        replacements_path = output / "accepted_replacements.parquet"
        warnings_path = output / "accepted_daily_total_differences.parquet"
        accepted_replacements = pd.concat(replacements, ignore_index=True) if replacements else (
            backlog_frame[DAY_KEYS].iloc[:0].assign(receipt=pd.Series(dtype="str")))
        save_parquet(replacements_path, accepted_replacements)
        save_parquet(backlog_path, backlog_frame)
        differences = pd.concat(warnings, ignore_index=True) if warnings else (
            backlog_frame.drop(columns="reason").iloc[:0].assign(receipt=pd.Series(dtype="str")))
        save_parquet(warnings_path, differences)
        unexpected += len(actual) - within_reference_years
        declared = json.loads((daily_root / "daily_manifest.json").read_text())["observed_daily_rows"]
        if expected_days != declared:
            raise ValueError("Daily reference count differs from its pinned manifest")
        result = {"state": "passed" if not counts and not errors and not unexpected else "open",
                  "as_of_utc": datetime.now(timezone.utc).isoformat(), "audit_version": ACCEPTANCE_VERSION,
                  "shards_checked": len(paths), "bars_checked": row_count,
                  "expected_stock_days": expected_days, "accepted_stock_days": expected_days - len(backlog_frame),
                  "accepted_replacements": len(accepted_replacements),
                  "accepted_daily_total_differences": len(differences),
                  "accepted_daily_total_differences_sha256": sha256_file(warnings_path),
                  "missing_stock_days": counts.get("missing_bars", 0),
                  "invalid_stock_days": len(backlog_frame) - counts.get("missing_bars", 0),
                  "unexpected_stock_days": unexpected, "backlog_counts": counts, "shard_errors": errors,
                  "daily_manifest_sha256": daily_sha, "snapshot_sha256": inputs.hexdigest(),
                  "backlog_sha256": sha256_file(backlog_path),
                  "accepted_replacements_sha256": sha256_file(replacements_path), "by_year_exchange": by_year_exchange}
        save_json(output / "acceptance.json", result)
        save_json(progress, {"state": "scan_complete", "shards_checked": len(paths), "shards": len(paths),
                             "bars_checked": row_count, "shard_errors": len(errors)})
        return result


def pin_sealed_file(source: Path, destination: Path, digest: str | None) -> None:
    try:
        os.link(source.resolve(strict=True), destination)
    except OSError as error:
        if error.errno not in (errno.EPERM, errno.EACCES, errno.EXDEV, errno.EOPNOTSUPP, errno.EMLINK, errno.ENOSYS):
            raise
        copy2(source, destination)
    if digest is not None and sha256_file(destination) != digest:
        raise ValueError(f"Source file changed during sealing: {source}")


def repair_endpoints(bars: pd.DataFrame, endpoints: pd.DataFrame, reference: pd.DataFrame, *, sparse: bool,
                     allow_daily_difference: bool = False
                     ) -> pd.DataFrame:
    reference = reference.copy()
    reference["trade_date"] = pd.to_datetime(reference["trade_date"]).astype(bars["trade_date"].dtype)
    totals = bars.groupby(DAY_KEYS).agg(minute_volume=("shares", "sum"), minute_amount=("amount", "sum")).reset_index()
    daily = totals.merge(reference, on=DAY_KEYS, validate="one_to_one")
    daily["share_relative_error"] = daily["minute_volume"] / daily["volume"] - 1
    daily["amount_relative_error"] = daily["minute_amount"] / daily["corrected_amount"] - 1
    changed = quote_endpoints(bars, daily, sparse, allow_daily_difference=allow_daily_difference)
    unchanged = ~pd.Index(key_codes(endpoints)).isin(key_codes(changed))
    return pd.concat([endpoints.loc[unchanged], changed], ignore_index=True).sort_values(DAY_KEYS, ignore_index=True)


def read_audit_table(output: Path, accepted: dict, name: str) -> pd.DataFrame:
    source = output / f"{name}.parquet"
    fingerprint = "backlog_sha256" if name == "acceptance_backlog" else f"{name}_sha256"
    if sha256_file(source) != accepted[fingerprint]:
        raise ValueError(f"Changed acceptance table: {name}")
    return pd.read_parquet(source)


def verified_totals(daily_root: Path, daily_manifest: dict) -> pd.DataFrame:
    verified = []
    for name, volume_field in (("verified_amount_repairs", "volume"),
                               ("verified_regular_sessions", "corrected_volume")):
        if name not in daily_manifest:
            continue
        witness = daily_root / f"{name}.parquet"
        if sha256_file(witness) != daily_manifest[name]["sha256"]:
            raise ValueError(f"Verified daily reference witness changed: {name}")
        rows = pd.read_parquet(witness, columns=[*DAY_KEYS, volume_field, "corrected_amount"])
        verified.append(rows.rename(columns={volume_field: "volume"}))
    repaired = pd.concat(verified, ignore_index=True) if verified else pd.DataFrame(columns=DAY_KEYS)
    repaired.index = key_codes(repaired)
    if repaired.index.has_duplicates:
        raise ValueError("Verified daily reference witnesses overlap")
    return repaired


def refresh_endpoints(endpoints: pd.DataFrame, source: Path, repaired: pd.DataFrame,
                      differences: pd.DataFrame, *, sparse: bool) -> pd.DataFrame:
    keys = pd.Index(key_codes(endpoints))
    warnings = differences.loc[differences.index.intersection(keys)]
    changed = repaired.loc[repaired.index.intersection(keys).difference(warnings.index)]
    if changed.empty and warnings.empty:
        return endpoints
    dates = pd.to_datetime(pd.concat([changed["trade_date"], warnings["trade_date"]])).unique().tolist()
    keep = changed.index.union(warnings.index)
    fields = [*DAY_KEYS, "timestamp", "qfq_multiplier", "qfq_close", "shares", "amount",
              "quote_valid", "trades_valid", "complete_grid"]
    bars = pd.read_parquet(source, columns=fields, filters=[("trade_date", "in", dates)])
    bar_keys = pd.Index(key_codes(bars))
    result = [endpoints.loc[~keys.isin(keep)]]
    if not changed.empty:
        result.append(repair_endpoints(bars.loc[bar_keys.isin(changed.index)], endpoints.loc[keys.isin(changed.index)],
                                       changed, sparse=sparse, allow_daily_difference=True))
    if not warnings.empty:
        result.append(quote_endpoints(bars.loc[bar_keys.isin(warnings.index)], warnings, sparse,
                                      allow_daily_difference=True))
    refreshed = pd.concat(result, ignore_index=True)
    if len(refreshed) != len(endpoints) or not pd.Index(key_codes(refreshed)).sort_values().equals(keys.sort_values()):
        raise ValueError(f"Endpoint refresh changed the accepted security-day set: {source}")
    return refreshed


def published_blocks(path: Path | None) -> tuple[pd.DataFrame, str | None]:
    if path is None:
        return pd.DataFrame(columns=DAY_KEYS), None
    manifest = json.loads((path.parent / "progress.json").read_text())
    digest = sha256_file(path)
    if manifest["state"] != "complete" or manifest["beijing_sha256"] != digest:
        raise ValueError("Beijing block trade archive failed verification")
    blocks = pd.read_parquet(path, columns=[*DAY_KEYS, "block_shares", "block_amount"])
    blocks.index = key_codes(blocks)
    if blocks.index.has_duplicates:
        raise ValueError("Duplicate Beijing block trade dates")
    return blocks, digest


def exclude_block_vwap(endpoints: pd.DataFrame, source: Path, blocks: pd.DataFrame) -> pd.DataFrame:
    keys = pd.Index(key_codes(endpoints))
    applicable = blocks.loc[blocks.index.intersection(keys)]
    affected = pd.Index([], dtype=np.int64)
    if not applicable.empty:
        dates = pd.to_datetime(applicable["trade_date"]).unique().tolist()
        columns = [*DAY_KEYS, "timestamp", "low", "high", "shares", "amount"]
        bars = pd.read_parquet(source, columns=columns, filters=[("trade_date", "in", dates)])
        closing = bars.loc[bars["timestamp"].dt.hour.eq(15) & bars["timestamp"].dt.minute.eq(0)].copy()
        closing.index = key_codes(closing)
        joined = closing.join(applicable[["block_shares", "block_amount"]], how="inner", validate="one_to_one")
        # Permit the source's nearest-lot rounding when testing whether the published trade explains the bar.
        def within_band(shares: pd.Series, amount: pd.Series) -> pd.Series:
            return (shares.ge(-100) & amount.ge(-0.01)
                    & amount.ge((shares - 100).clip(lower=0) * joined["low"] - 1)
                    & amount.le((shares + 100) * joined["high"] + 1))

        contains_block = (~within_band(joined["shares"], joined["amount"])
                          & within_band(joined["shares"] - joined["block_shares"], joined["amount"] - joined["block_amount"]))
        affected = joined.index[contains_block]
    flagged = keys.isin(affected)
    return endpoints.assign(block_trade_in_tail=flagged, tail_vwap=endpoints["tail_vwap"].where(~flagged))


def read_committed_endpoints(receipt: Path, root: Path, key: Path, digest: str, metadata: dict) -> pd.DataFrame:
    path = receipt.parent / "endpoints.parquet"
    expected = metadata.get("endpoints_sha256")
    if expected is not None:
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Endpoint checksum changed after acceptance: {receipt}")
        return pd.read_parquet(io.BytesIO(payload))

    # Older receipts pin only the bars. Use the file signature checked by the full audit.
    source = root / "bars" / key / "data.parquet"
    checked = json.loads((root / "acceptance/shards" / key / "checked.json").read_text())

    def file_signature() -> list[list[int]]:
        return [[stat.st_size, stat.st_mtime_ns] for stat in (source.stat(), path.stat())]

    if checked != {"version": SHARD_CHECK_VERSION, "manifest_sha256": digest, "files": file_signature()}:
        raise ValueError(f"Legacy endpoints differ from the audited files: {receipt}")
    endpoints = pd.read_parquet(path)
    if checked["files"] != file_signature():
        raise ValueError(f"Legacy endpoints changed while reading: {receipt}")
    return endpoints


def exclude_inconsistent_prices(quotes: pd.DataFrame, daily_root: Path, daily_prices: Path,
                                partitions: dict) -> dict[str, int]:
    fields = ("preclose1455", "tail_vwap")
    counts = {name: 0 for name in fields}
    for year, year_rows in quotes.groupby(quotes["trade_date"].dt.year).groups.items():
        relative = f"daily/year={year}/data.parquet"
        price_path = daily_prices / relative
        if sha256_file(price_path) != partitions[relative]["sha256"]:
            raise ValueError(f"Daily price bounds changed: {price_path}")
        prices = pd.read_parquet(price_path, columns=[*DAY_KEYS, "low", "high", "canonical_security_day"])
        prices = prices.loc[prices["canonical_security_day"]]
        prices.index = key_codes(prices)
        scale = pd.read_parquet(daily_root / relative, columns=[*DAY_KEYS, "qfq_multiplier"])
        scale.index = key_codes(scale)
        keys = key_codes(quotes.loc[year_rows, DAY_KEYS])
        scale = scale["qfq_multiplier"].reindex(keys).to_numpy()
        bounds = prices[["low", "high"]].reindex(keys).to_numpy(dtype=float)
        if not (np.isfinite(scale) & (scale > 0) & np.isfinite(bounds).all(axis=1)).all():
            raise ValueError(f"Missing daily price bounds for accepted minutes in {year}")
        for name in fields:
            raw = quotes.loc[year_rows, name].to_numpy(dtype=float) / scale
            conflict = ((raw < (1 - PRICE_RANGE_MARGIN) * bounds[:, 0])
                        | (raw > (1 + PRICE_RANGE_MARGIN) * bounds[:, 1]))
            quotes.loc[year_rows[conflict], name] = np.nan
            quotes.loc[year_rows[conflict], f"{name}_price_conflict"] = True
            counts[name] += int(conflict.sum())
    return counts


def publish_accepted_endpoints(output: Path, daily_root: Path, accepted: dict, workers: int,
                               beijing_blocks: Path | None = None, *, daily_prices: Path | None = None) -> None:
    """Publish the selected security-days and quotes while the coverage gaps remain open."""
    if accepted["audit_version"] != ACCEPTANCE_VERSION or accepted["shard_errors"] or accepted["unexpected_stock_days"]:
        raise ValueError("Compile accepted endpoints from a clean current audit")
    previous = output / "accepted_endpoints.json"
    target = previous.with_suffix(".parquet")
    blocks, block_digest = published_blocks(beijing_blocks)
    daily_manifest = json.loads((daily_root / "daily_manifest.json").read_text())
    price_reference = None
    if daily_prices is not None:
        price_manifest = daily_prices / "manifest.json"
        digest = sha256_file(price_manifest)
        if digest != daily_manifest["upstream_manifest_sha256"]:
            raise ValueError("Endpoint price bounds use a different daily adjustment snapshot")
        price_reference = {"sha256": digest, "margin": PRICE_RANGE_MARGIN}
    if previous.is_file():
        record = json.loads(previous.read_text())
        if (record["acceptance_snapshot_sha256"] == accepted["snapshot_sha256"]
                and record.get("beijing_block_sha256") == block_digest and record.get("price_reference") == price_reference
                and sha256_file(target) == record["sha256"]):
            return
    replacements = read_audit_table(output, accepted, "accepted_replacements")
    backlog = read_audit_table(output, accepted, "acceptance_backlog")
    differences = read_audit_table(output, accepted, "accepted_daily_total_differences")
    differences.index = key_codes(differences)
    omitted = pd.Index(key_codes(backlog)).union(pd.Index(key_codes(replacements)))
    chosen = {str(name): pd.Index(key_codes(group)) for name, group in replacements.groupby("receipt", sort=False)}
    receipts = [*sorted(output.glob("candidates/*/audit/source=*/**/manifest.json")),
                *sorted(output.glob("audit/source=*/**/manifest.json"))]
    inputs = hashlib.sha256()
    digest_reference(daily_root, sorted(daily_root.glob("daily/year=*/data.parquet")), inputs)
    repaired = verified_totals(daily_root, daily_manifest)
    columns = [*DAY_KEYS, "bars_present", "preclose1455", "tail_vwap", "daily_volume_compatible", "share_relative_error",
               "amount_relative_error", "block_trade_in_tail"]

    def select(receipt: Path) -> tuple[str, str, pd.DataFrame | None, dict | None]:
        relative = receipt.relative_to(output)
        name = str(relative)
        raw = receipt.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        candidate = alternative_source(relative) is not None
        if candidate and name not in chosen:
            return name, digest, None, None
        metadata = json.loads(raw)
        root = output.joinpath(*relative.parts[:2]) if relative.parts[0] == "candidates" else output
        key = receipt.parent.relative_to(root / "audit")
        endpoints = read_committed_endpoints(receipt, root, key, digest, metadata)
        keys = pd.Index(key_codes(endpoints))
        endpoints = endpoints.loc[keys.isin(chosen[name]) if candidate else omitted.get_indexer(keys) < 0]
        source = root / "bars" / key / "data.parquet"
        selected = refresh_endpoints(endpoints, source, repaired, differences,
                                     sparse=key.parts[0].removeprefix("source=") in SPARSE_SOURCES)
        selected = exclude_block_vwap(selected, source, blocks)
        return name, digest, selected[columns], {"path": str(source.relative_to(output)), "sha256": metadata["bars_sha256"]}

    pieces = []
    bar_partitions = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for start in range(0, len(receipts), 100):
            batch = executor.map(select, receipts[start:start + 100])
            for number, (name, digest, selected, source) in enumerate(batch, start=start):
                inputs.update(f"{name}={digest}\n".encode())
                if selected is not None and not selected.empty:
                    pieces.append(selected.assign(bar_partition=np.int32(number)))
                    bar_partitions[str(number)] = source
            if start % 2000 == 0:
                print(f"Accepted endpoint receipts checked: {start}/{len(receipts)}", flush=True)
    if inputs.hexdigest() != accepted["snapshot_sha256"]:
        raise ValueError("Source receipts changed after acceptance")
    quotes = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=columns)
    if len(quotes) != accepted["accepted_stock_days"] or quotes.duplicated(DAY_KEYS).any():
        raise ValueError("Selected endpoints do not match accepted security-days")
    price_conflicts = {}
    if daily_prices is not None:
        quotes = quotes.assign(preclose1455_price_conflict=False, tail_vwap_price_conflict=False)
        price_parts = json.loads(price_manifest.read_text())["partitions"]
        price_conflicts = exclude_inconsistent_prices(quotes, daily_root, daily_prices, price_parts)
    scope = coverage_by_year(daily_root, quotes)
    save_parquet(target, quotes)
    price_fields = ["preclose1455", "tail_vwap"]
    save_json(previous, {"sha256": sha256_file(target), "frequency_minutes": 5,
                        "qfq_manifest_sha256": daily_manifest["upstream_manifest_sha256"],
                        "acceptance_snapshot_sha256": accepted["snapshot_sha256"], "accepted_stock_days": len(quotes),
                        "bar_partitions": bar_partitions,
                        "full_grid_stock_days": int(quotes["bars_present"].eq(48).sum()),
                        "beijing_block_sha256": block_digest, "block_trade_in_tail": int(quotes["block_trade_in_tail"].sum()),
                        "price_reference": price_reference, "price_conflicts": price_conflicts,
                        "covered_stock_days": int(quotes[price_fields].notna().any(axis=1).sum()),
                        "non_null": quotes[price_fields].count().to_dict(), "coverage_by_year_exchange": scope})


def seal_bars(output: Path, daily_root: Path, accepted: dict, beijing_blocks: Path | None = None) -> Path:
    if accepted["state"] != "passed":
        raise ValueError("Every expected security-day must pass acceptance before sealing")
    final = output / "sealed"
    if final.exists():
        receipt = json.loads((final / "bars_manifest.json").read_text())
        if receipt["snapshot_sha256"] != accepted["snapshot_sha256"]:
            raise ValueError("Sealed bars already exist for a different snapshot")
        return final
    replacement_file = output / "accepted_replacements.parquet"
    if sha256_file(replacement_file) != accepted["accepted_replacements_sha256"]:
        raise ValueError("Accepted replacement checksum mismatch")
    replacements = pd.read_parquet(replacement_file)
    replaced_keys = pd.Index(key_codes(replacements))
    chosen = {str(name): key_codes(group) for name, group in replacements.groupby("receipt", sort=False)}
    receipts = [*sorted(output.glob("candidates/*/audit/source=*/**/manifest.json")),
                *sorted(output.glob("audit/source=*/**/manifest.json"))]
    provenance = {}
    counts = {}
    inputs = hashlib.sha256()
    digest_reference(daily_root, sorted(daily_root.glob("daily/year=*/data.parquet")), inputs)
    daily_manifest = json.loads((daily_root / "daily_manifest.json").read_text())
    repaired = verified_totals(daily_root, daily_manifest)
    blocks, block_digest = published_blocks(beijing_blocks)
    differences = read_audit_table(output, accepted, "accepted_daily_total_differences")
    differences.index = key_codes(differences)
    with TemporaryDirectory(prefix=".seal-", dir=output) as temp:
        stage = Path(temp) / "sealed"
        for receipt in receipts:
            relative = receipt.relative_to(output)
            name = str(relative)
            digest = sha256_file(receipt)
            inputs.update(f"{name}={digest}\n".encode())
            candidate = alternative_source(relative) is not None
            if candidate and name not in chosen:
                continue
            original = json.loads(receipt.read_text())
            if relative.parts[0] == "candidates":
                source_root = output.joinpath(*relative.parts[:2])
                key = receipt.parent.relative_to(source_root / "audit")
                destination = Path(f"source=replacement_{source_root.name}") / key
            else:
                source_root = output
                key = receipt.parent.relative_to(output / "audit")
                destination = key
            _, error = check_shard(source_root, receipt, digest)
            if error is not None:
                raise ValueError(f"Shard changed after acceptance: {error}")
            source = source_root / "bars" / key / "data.parquet"
            bars_path = stage / "bars" / destination / "data.parquet"
            endpoints_path = stage / "audit" / destination / "endpoints.parquet"
            endpoints = pd.read_parquet(receipt.parent / "endpoints.parquet")
            endpoint_keys = key_codes(endpoints)
            keep = np.isin(endpoint_keys, chosen[name]) if candidate else ~pd.Index(endpoint_keys).isin(replaced_keys)
            if not keep.any():
                continue
            repair = pd.Index(endpoint_keys[keep]).intersection(repaired.index.union(differences.index))
            bars_path.parent.mkdir(parents=True, exist_ok=True)
            endpoints_path.parent.mkdir(parents=True, exist_ok=True)
            if keep.all():
                pin_sealed_file(source, bars_path, original["bars_sha256"])
                bar_rows = original["rows"]
                bar_sha = original["bars_sha256"]
            else:
                bars = pd.read_parquet(source)
                bar_keys = key_codes(bars)
                bars = bars.loc[np.isin(bar_keys, endpoint_keys[keep])]
                save_parquet(bars_path, bars)
                endpoints = endpoints.loc[keep]
                bar_rows = len(bars)
                bar_sha = sha256_file(bars_path)
            if len(repair):
                source_type = key.parts[0].removeprefix("source=")
                endpoints = refresh_endpoints(endpoints, bars_path, repaired, differences,
                                              sparse=source_type in SPARSE_SOURCES)
            if np.isin(endpoint_keys[keep], blocks.index).any():
                endpoints = exclude_block_vwap(endpoints, bars_path, blocks)
            block_adjusted = "block_trade_in_tail" in endpoints and endpoints["block_trade_in_tail"].any()
            if keep.all() and not len(repair) and not block_adjusted:
                pin_sealed_file(receipt.parent / "endpoints.parquet", endpoints_path, original.get("endpoints_sha256"))
            else:
                save_parquet(endpoints_path, endpoints)
            shard_counts = {"rows": bar_rows, "stock_days": len(endpoints),
                            "preclose1455": int(endpoints["preclose1455"].notna().sum()),
                            "tail_vwap": int(endpoints["tail_vwap"].notna().sum())}
            source_counts = counts.setdefault(destination.parts[0], {key: 0 for key in (*shard_counts, "partitions")})
            for field, count in shard_counts.items():
                source_counts[field] += count
            source_counts["partitions"] += 1
            record = {**shard_counts, "source_receipt": name, "source_digest": original["source_digest"],
                      "bars_sha256": bar_sha, "endpoints_sha256": sha256_file(endpoints_path)}
            save_json(endpoints_path.parent / "manifest.json", record)
            provenance[str(destination)] = record
        if inputs.hexdigest() != accepted["snapshot_sha256"]:
            raise ValueError("Source receipts changed after acceptance")
        if sum(part["stock_days"] for part in counts.values()) != accepted["expected_stock_days"]:
            raise ValueError("Sealed coverage differs from accepted coverage")
        daily_qfq = daily_manifest["upstream_manifest_sha256"]
        publish_endpoints(stage, daily_root, daily_qfq, "endpoints.parquet", counts)
        endpoints = json.loads((stage / "endpoints.json").read_text())
        if any(row["missing_stock_days"] for row in endpoints["coverage_by_year_exchange"]):
            raise ValueError("Sealed endpoints do not cover the accepted security-days")
        save_json(stage / "bars_manifest.json", {"snapshot_sha256": accepted["snapshot_sha256"],
                  "daily_manifest_sha256": accepted["daily_manifest_sha256"], "beijing_block_sha256": block_digest,
                  "partitions": provenance})
        stage.rename(final)
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--daily", type=Path, default=MINUTE_ROOT)
    parser.add_argument("--daily-prices", type=Path, help="disclose and omit severe endpoint price conflicts")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--accepted-endpoints", action="store_true", help="publish quotes for the accepted historical coverage")
    args = parser.parse_args()
    if args.accepted_endpoints:
        with exclusive_lock(args.output / ".acceptance.lock"):
            result = json.loads((args.output / "acceptance.json").read_text())
            block_trades = BEIJING_BLOCKS if args.daily.name == "minute_qfq_session_disclosed_v1" else None
            publish_accepted_endpoints(args.output, args.daily, result, args.workers,
                                       beijing_blocks=block_trades, daily_prices=args.daily_prices)
    else:
        result = audit(args.output, args.daily, args.workers)
    print({key: result[key] for key in ("state", "bars_checked", "expected_stock_days", "accepted_stock_days",
                                       "missing_stock_days", "invalid_stock_days", "backlog_counts")}, flush=True)
