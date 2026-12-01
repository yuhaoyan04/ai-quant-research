"""Build the research-ready daily observation panel from the frozen A-share export."""

from __future__ import annotations

import argparse
import csv
import json
from bisect import bisect_right
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT
from quant_research.risk_exposure import normalize_csrc_industry


VERSION = "daily_pit_v1"
RETURN_TOLERANCE_PP = 0.05
DATE_FIELDS = {"trade_date", "available_date"}
DERIVED_FIELDS = [
    ("exchange", pa.string()),
    ("session_id", pa.int32()),
    ("valid_ohlc", pa.bool_()),
    ("observed_trade", pa.bool_()),
    ("canonical_security_day", pa.bool_()),
    ("missing_sessions_since_prev_observation", pa.int32()),
    ("turnover_ratio", pa.float64()),
    ("return_reference_consistent", pa.bool_()),
    ("return_1d", pa.float64()),
    ("universe_snapshot_date", pa.date32()),
    ("in_security_snapshot", pa.bool_()),
    ("industry_snapshot_date", pa.date32()),
    ("industry_update_date", pa.date32()),
    ("industry_raw", pa.string()),
    ("industry_broad_code", pa.string()),
]


def checked_hash(path: Path, expected: str | None) -> str:
    digest = sha256_file(path)
    if expected is not None and digest != expected:
        raise ValueError(f"Source hash differs from its manifest: {path}")
    return digest


def read_reference(root: Path, name: str, columns: list[str]) -> pd.DataFrame:
    frame = pd.read_parquet(root / name, columns=columns, dtype_backend="pyarrow")
    key = columns[:2]
    if frame[key].isna().any().any() or frame.duplicated(key).any():
        raise ValueError(f"Missing or duplicate reference keys: {name}")
    return frame


def reference_dates(reference: pd.DataFrame, sessions: list[str]) -> dict[str, str]:
    dates = sorted(reference["asof_date"].unique())
    latest = {session: bisect_right(dates, session) - 1 for session in sessions}
    return {session: dates[index] for session, index in latest.items() if index >= 0}


def reference_exchanges(reference: pd.DataFrame) -> set[tuple[str, str]]:
    keys = pd.DataFrame({"date": reference["asof_date"], "exchange": reference["instrument_id"].str[:2]})
    return set(keys.drop_duplicates().itertuples(index=False, name=None))


def match_reference(
    frame: pd.DataFrame, reference: pd.DataFrame, dates: dict[str, str],
    exchanges: set[tuple[str, str]], date_column: str,
) -> pd.DataFrame:
    observed_dates = frame["trade_date"].map(dates)
    row_keys = pd.MultiIndex.from_arrays([observed_dates, frame["exchange"]])
    frame[date_column] = observed_dates.where(row_keys.isin(exchanges))
    selected = reference.loc[reference["asof_date"].isin(frame[date_column].dropna().unique())]
    return frame.merge(
        selected.rename(columns={"asof_date": date_column}), on=[date_column, "instrument_id"],
        how="left", sort=False, validate="many_to_one",
    )


def finite(series: pd.Series) -> pd.Series:
    return pd.Series(np.isfinite(series.to_numpy(dtype="float64", na_value=np.nan)), index=series.index)


def read_code_changes(path: Path, session_ids: dict[str, int]) -> tuple[tuple[str, str, str], ...]:
    with path.open(encoding="utf-8", newline="") as file:
        changes = tuple((row["prior_instrument_id"], row["new_instrument_id"], row["effective_date"])
                        for row in csv.DictReader(file))
    codes = [code for old, new, _ in changes for code in (old, new)]
    if (len(set(codes)) != len(codes)
            or any(date.fromisoformat(effective).isoformat() != effective or effective not in session_ids
                   for _, _, effective in changes)):
        raise ValueError("Code changes must have distinct codes and an effective trading session")
    return changes


def prepare_bars(
    frame: pd.DataFrame, year: str, session_ids: dict[str, int], next_open: dict[str, str],
    last_seen: dict[str, int], *, code_changes: tuple[tuple[str, str, str], ...] = (),
) -> pd.DataFrame:
    key = ["instrument_id", "trade_date"]
    if frame[[*key, "security_id", "available_date"]].isna().any().any() or frame.duplicated(key).any():
        raise ValueError(f"Missing or duplicate daily keys: {year}")
    frame["session_id"] = frame["trade_date"].map(session_ids).astype("Int32")
    expected_open = frame["trade_date"].map(next_open)
    if (not frame["trade_date"].str.startswith(year + "-").all() or expected_open.isna().any()
            or not frame["available_date"].eq(expected_open).all()):
        raise ValueError(f"Daily dates do not match the annual partition or next open: {year}")
    if not frame["adjustflag"].eq("3").fillna(False).all():
        raise ValueError(f"Daily input contains prices outside the raw price convention: {year}")

    frame["exchange"] = frame["instrument_id"].str[:2]
    prices = ["open", "high", "low", "close"]
    numeric_prices = frame[prices].to_numpy(dtype="float64", na_value=np.nan)
    frame["valid_ohlc"] = (
        (np.isfinite(numeric_prices) & (numeric_prices > 0)).all(axis=1)
        & frame["low"].le(frame["open"]) & frame["low"].le(frame["close"])
        & frame["high"].ge(frame["open"]) & frame["high"].ge(frame["close"])
    ).fillna(False)
    frame["observed_trade"] = (
        frame["trade_status"].eq(1) & frame["valid_ohlc"] & frame["volume"].gt(0)
        & finite(frame["amount"]) & frame["amount"].gt(0)
    ).fillna(False)
    frame["turnover_ratio"] = frame["turn"].div(100).where(
        frame["observed_trade"] & finite(frame["turn"]) & frame["turn"].ge(0)
    )

    reference_available = (frame["observed_trade"] & finite(frame["pre_close"])
                           & frame["pre_close"].gt(0) & finite(frame["pct_chg"])).fillna(False)
    implied_pct = frame["close"].div(frame["pre_close"].where(reference_available)).sub(1).mul(100)
    frame["return_reference_consistent"] = implied_pct.sub(frame["pct_chg"]).abs().le(
        RETURN_TOLERANCE_PP
    ).astype("boolean").where(reference_available)
    frame["return_1d"] = frame["pct_chg"].div(100).where(frame["return_reference_consistent"])

    frame = frame.sort_values(["trade_date", "instrument_id"], ignore_index=True)
    eligible = pd.Series(True, index=frame.index)
    for old, new, effective in code_changes:
        old_code = frame["instrument_id"].eq(old)
        new_code = frame["instrument_id"].eq(new)
        after_change = frame["trade_date"].ge(effective)
        frame.loc[old_code | new_code, "security_id"] = old
        eligible &= ~((old_code & after_change) | (new_code & ~after_change))

    security_key = ["security_id", "trade_date"]
    eligible_rows = frame.loc[eligible, [*security_key, "observed_trade"]]
    duplicate = eligible_rows.duplicated(security_key, keep=False)
    collisions = eligible_rows.loc[duplicate]
    if not collisions.groupby(security_key)["observed_trade"].sum().eq(1).all():
        raise ValueError(f"Ambiguous security-day records: {year}")
    frame["canonical_security_day"] = eligible & (~duplicate.reindex(frame.index, fill_value=False) | frame["observed_trade"])
    timeline = frame.loc[frame["canonical_security_day"], ["security_id", "session_id"]]
    previous = timeline.groupby("security_id", sort=False)["session_id"].shift()
    previous = previous.fillna(timeline["security_id"].map(last_seen))
    frame["missing_sessions_since_prev_observation"] = timeline["session_id"].sub(previous).sub(1)
    last_seen.update(timeline.groupby("security_id", sort=False)["session_id"].last().to_dict())
    return frame


def audit(frame: pd.DataFrame) -> dict[str, int]:
    active = frame["observed_trade"]
    return {
        "rows": len(frame),
        "valid_ohlc": int(frame["valid_ohlc"].sum()),
        "raw_trade_status_zero": int(frame["trade_status"].eq(0).sum()),
        "source_quality_fail": int(frame["quality_status"].eq("fail").sum()),
        "observed_trades": int(active.sum()),
        "noncanonical_rows": int((~frame["canonical_security_day"]).sum()),
        "noncanonical_observed_trades": int((active & ~frame["canonical_security_day"]).sum()),
        "active_missing_turnover": int((active & frame["turnover_ratio"].isna()).sum()),
        "active_missing_return_reference": int((active & frame["return_reference_consistent"].isna()).sum()),
        "active_inconsistent_return_reference": int(frame["return_reference_consistent"].eq(False).sum()),
        "return_available": int(frame["return_1d"].notna().sum()),
        "st_unknown": int(frame["is_st"].isna().sum()),
        "universe_snapshot_unknown": int(frame["in_security_snapshot"].isna().sum()),
        "absent_from_security_snapshot": int(frame["in_security_snapshot"].eq(False).sum()),
        "industry_broad_code_available": int(frame["industry_broad_code"].notna().sum()),
        "rows_after_one_or_more_missing_sessions": int(frame["missing_sessions_since_prev_observation"].gt(0).sum()),
    }


def build(source: Path, stage: Path, code_changes_path: Path | None = None) -> dict:
    raw_manifest_path = source / "daily_manifest.json"
    raw_manifest_hash = sha256_file(raw_manifest_path)
    raw = json.loads(raw_manifest_path.read_text(encoding="utf-8"))
    if not raw["daily_partitions"]:
        raise ValueError("The source manifest has no daily partitions")

    security_name = "security_snapshot.parquet"
    industry_name = "industry_snapshot_baostock.parquet"
    reference_hashes = {"calendar.parquet": sha256_file(source / "calendar.parquet")}
    for name in (security_name, industry_name):
        reference_hashes[name] = checked_hash(source / name, raw["references"][name]["sha256"])

    calendar = pd.read_parquet(source / "calendar.parquet", dtype_backend="pyarrow")
    if calendar["cal_date"].isna().any() or calendar["cal_date"].duplicated().any():
        raise ValueError("Missing or duplicate date in the source calendar")
    sessions = sorted(calendar.loc[calendar["is_open"].eq("1"), "cal_date"])
    session_ids = dict(zip(sessions, range(len(sessions)), strict=True))
    next_open = dict(zip(sessions[:-1], sessions[1:], strict=True))
    code_changes = ()
    if code_changes_path is not None:
        reference_hashes["historical_stock_code_changes.csv"] = sha256_file(code_changes_path)
        code_changes = read_code_changes(code_changes_path, session_ids)
    security = read_reference(source, security_name, ["asof_date", "instrument_id"])
    security["in_security_snapshot"] = True
    industry = read_reference(source, industry_name, ["asof_date", "instrument_id", "update_date", "industry_raw"])
    industry_exchanges = reference_exchanges(industry)
    dated = industry["update_date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").fillna(False)
    usable_industry = dated & industry["update_date"].le(industry["asof_date"])
    industry_dates = reference_dates(industry, sessions)
    rejected_industry_rows = int((~usable_industry).sum())
    industry = industry.loc[usable_industry].rename(columns={"update_date": "industry_update_date"})
    industry_labels = {label: normalize_csrc_industry(label)[2] for label in industry["industry_raw"].dropna().unique()}
    industry["industry_broad_code"] = industry["industry_raw"].map(industry_labels)
    security_dates = reference_dates(security, sessions)
    security_exchanges = reference_exchanges(security)

    totals: Counter = Counter()
    by_source: dict[str, Counter] = {}
    by_exchange: dict[str, Counter] = {}
    partitions = {}
    last_seen: dict[str, int] = {}
    trading_dates: set[str] = set()
    instruments: set[str] = set()
    output_schema = None
    for relative, entry in sorted(raw["daily_partitions"].items()):
        path = source / relative
        year = path.parent.name.removeprefix("year=")
        if relative != f"daily/year={year}/data.parquet" or len(year) != 4 or not year.isdecimal():
            raise ValueError(f"Unexpected annual partition path: {relative}")
        checked_hash(path, entry["sha256"])
        table = pq.ParquetFile(path).read()
        schema = pa.schema([
            (field.name, pa.date32() if field.name in DATE_FIELDS else field.type) for field in table.schema
        ] + DERIVED_FIELDS)
        if output_schema is not None and schema != output_schema:
            raise ValueError(f"Source schema changed between partitions: {relative}")
        output_schema = schema
        if len(table) != entry["rows"]:
            raise ValueError(f"Unexpected raw row count: {relative}")
        frame = prepare_bars(table.to_pandas(types_mapper=pd.ArrowDtype), year, session_ids, next_open, last_seen,
                             code_changes=code_changes)
        frame = match_reference(frame, security, security_dates, security_exchanges, "universe_snapshot_date")
        frame["in_security_snapshot"] = frame["in_security_snapshot"].astype("boolean").fillna(False).where(
            frame["universe_snapshot_date"].notna()
        )
        frame = match_reference(frame, industry, industry_dates, industry_exchanges, "industry_snapshot_date")
        if len(frame) != len(table):
            raise ValueError(f"Reference matching changed the daily row count: {relative}")
        trading_dates.update(frame["trade_date"].unique())
        instruments.update(frame["instrument_id"].unique())
        for column, groups in (("source", by_source), ("exchange", by_exchange)):
            for value, group in frame.groupby(column, sort=False):
                groups.setdefault(value, Counter()).update(audit(group))
        stats = audit(frame)
        totals.update(stats)
        output = stage / relative
        output.parent.mkdir(parents=True)
        result = pa.Table.from_pandas(frame[schema.names], preserve_index=False).cast(schema)
        pq.write_table(result, output, compression="zstd", row_group_size=65_536)
        partitions[relative] = {**stats, "sha256": sha256_file(output), "bytes": output.stat().st_size}
        print(f"{year}  {len(frame):,} rows", flush=True)

    if (totals["rows"], len(trading_dates), len(instruments), min(trading_dates), max(trading_dates)) != (
        raw["rows"], raw["sessions"], raw["instruments"], raw["start_date"], raw["end_date"],
    ):
        raise ValueError("Daily coverage does not agree with the source manifest")
    if sha256_file(raw_manifest_path) != raw_manifest_hash:
        raise ValueError("The source manifest changed during the build")
    if code_changes_path is not None:
        checked_hash(code_changes_path, reference_hashes["historical_stock_code_changes.csv"])
    return {
        "version": VERSION,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_manifest_sha256": raw_manifest_hash,
        "input_reference_sha256": reference_hashes,
        "builder_sha256": sha256_file(Path(__file__)),
        "start_date": min(trading_dates),
        "end_date": max(trading_dates),
        "sessions": len(trading_dates),
        "instrument_codes": len(instruments),
        "security_ids": len(last_seen),
        "settings": {
            "availability": "next open, using inclusive available_date comparison",
            "snapshot_alignment": "latest global snapshot on or before trade_date, with same-code match",
            "return_tolerance_percentage_points": RETURN_TOLERANCE_PP,
            "return_basis": "source pct_chg checked against same-row pre_close",
            "canonical_collision_rule": "require exactly one observed trade within a duplicate security-day",
            "official_code_changes": len(code_changes),
            "missing_observations": "preserve source rows without synthesizing absent sessions",
            "order": ["trade_date", "instrument_id"],
        },
        "industry_reference_rows_rejected": rejected_industry_rows,
        "schema": {field.name: str(field.type) for field in output_schema},
        "counts": totals,
        "by_source": by_source,
        "by_exchange": by_exchange,
        "partitions": partitions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data" / "a_share_full")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "processed" / VERSION)
    parser.add_argument("--code-changes", type=Path, help="apply effective dates from documented exchange code changes")
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if source == output or source in output.parents or output in source.parents:
        parser.error("Source and output must be separate directories")
    with exclusive_lock(output.parent / f".{output.name}.lock"):
        if output.exists():
            parser.error(f"Output already exists: {output}. Choose a new output directory.")
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
            stage = Path(temporary)
            manifest = build(source, stage, args.code_changes)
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
    print(f"{manifest['counts']['rows']:,} rows saved to {output}")


if __name__ == "__main__":
    main()
