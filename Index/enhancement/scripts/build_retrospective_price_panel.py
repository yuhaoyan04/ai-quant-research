"""Build a quote-only retrospective panel from frozen local market snapshots."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parents[1] / "data"
DEFAULT_OUTPUT = DATA / "retrospective-price-panel-20261209-v1"
HISTORY = "full-history-candidate-20261209-v21"
RESERVED = "isolated-reserved-market-candidate-20261208-v4"
OFFICIAL = "pre2025-szse-archive-reference-certificates-20261209-v3/original"
HISTORY_FILE = f"{HISTORY}/history.parquet"
CONFLICT = "pre2025-szse-000616-public-conflict-receipt-20261209-v1.json"
PINS = {
    HISTORY_FILE: "97fea7654ddbfb06825238436374d2293ad3fa22a5ba53efda184ae1a3d27cc0",
    f"{HISTORY}/raw_manifest.json": "285bc76b85b8a2070cbcc0952673c55422f160c78af8bb02f4b694911b931638",
    f"{RESERVED}/manifest.json": "29d4a405b169121dd988f7fcc7f63fb27b1bf3e1b95c7f3dcf70e01f64eaa60a",
    f"{RESERVED}/year=2025/data.parquet": "e77de1f30e5a62f20a8cbd0c81fc27ab816efdbc1a3ca688f7f87d19749d5ce0",
    f"{RESERVED}/year=2026/data.parquet": "8ff97f5c8a042c789b2857c24733f8e510cff2cc8f70646f44feb06a709b1e5d",
    CONFLICT: "38121e734e98721e03876d040ca4e805c05ad931f3d82133a2a66f27adfdf414",
    f"{OFFICIAL}/sz.000616_2007-11-09.json": "df701e556a7aa563b11a11a5a0000c793cac9694633c08d8ae9578d23bbb6829",
    f"{OFFICIAL}/sz.000616_2007-11-14.json": "51256d8885f32cd0caa50524c84bff78bf94e5cbc7a324e76ed11dba12e0985d",
}
OHLC = ["open", "high", "low", "close"]
FIELDS = ["security_id", "instrument_id", "trade_date", "available_date", "observed_trade",
          "trade_status", "is_st", *OHLC, "pre_close", "volume", "amount"]


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def split_history(scratch):
    writers = {}
    source = pq.ParquetFile(DATA / HISTORY_FILE)
    with ExitStack() as stack:
        for batch in source.iter_batches(columns=FIELDS):
            dates = batch.column("trade_date").to_pandas().dt.year
            for year in dates.unique():
                part = pa.Table.from_batches([batch.filter(pa.array(dates == year))])
                if year not in writers:
                    writers[year] = stack.enter_context(
                        pq.ParquetWriter(scratch / f"{year}.parquet", part.schema))
                writers[year].write_table(part)
    if set(writers) != set(range(2006, 2025)):
        raise ValueError("Unexpected history years")


def prepare(frame, year, carry, seen, official_mark, restart_reference):
    frame = frame.sort_values(["instrument_id", "trade_date"], ignore_index=True)
    for identity in ["security_id", "instrument_id"]:
        if frame[[identity, "trade_date"]].isna().any().any() or frame.duplicated([identity, "trade_date"]).any():
            raise ValueError(f"Invalid {identity}/date keys in {year}")
    if not frame.trade_date.dt.year.eq(year).all():
        raise ValueError(f"Wrong partition dates in {year}")
    instrument = frame.instrument_id
    first = ~instrument.duplicated() & ~instrument.isin(seen)
    seen.update(instrument.unique())
    conflict_id = instrument.eq("sz.000616")
    conflict = conflict_id & frame.trade_date.eq("2007-11-09")
    stale_halt = conflict_id & frame.trade_date.isin(pd.to_datetime(["2007-11-12", "2007-11-13"]))
    restart = conflict_id & frame.trade_date.eq("2007-11-14")
    if year == 2007 and (conflict.sum(), stale_halt.sum(), restart.sum()) != (1, 2, 1):
        raise ValueError("Incomplete conflict window")
    frame["trade_status"] = frame.trade_status.astype("Int8")
    frame.loc[conflict, "trade_status"] = pd.NA
    frame.loc[conflict, "observed_trade"] = False
    frame.loc[conflict | stale_halt, OHLC] = np.nan
    frame.loc[conflict, ["volume", "amount"]] = np.nan
    frame.loc[conflict | stale_halt, "pre_close"] = official_mark
    frame.loc[restart, "pre_close"] = restart_reference

    trade = frame.observed_trade
    valid_price = (np.isfinite(frame[OHLC]) & frame[OHLC].gt(0)).all(axis=1)
    valid_price &= (frame.high >= frame[["open", "close", "low"]].max(axis=1))
    valid_price &= (frame.low <= frame[["open", "close", "high"]].min(axis=1))
    valid_size = (np.isfinite(frame[["volume", "amount"]]) & frame[["volume", "amount"]].gt(0)).all(axis=1)
    reference = np.isfinite(frame.pre_close) & frame.pre_close.gt(0)
    eligible = trade & frame.trade_status.eq(1).fillna(False).astype(bool) & valid_price & valid_size
    frame["execution_eligible"] = eligible.astype(bool)
    frame["modeled_volume_capacity"] = frame.volume.where(eligible, 0.0)
    # Existing non-trade closing marks may be official ex-date references.
    marks = frame.close.where(np.isfinite(frame.close) & frame.close.gt(0))
    marks.loc[conflict | stale_halt] = official_mark
    marks = marks.groupby(instrument, sort=False).ffill().fillna(instrument.map(carry))
    frame["mark_close"] = marks.astype(float)
    carry.update(marks.groupby(instrument, sort=False).last().dropna().to_dict())
    frame["price_treatment"] = np.select(
        [conflict, stale_halt, restart, trade & ~eligible, trade & ~reference, trade,
         frame.trade_status.eq(1).fillna(False).to_numpy(dtype=bool)],
        ["disputed_no_fill", "disputed_mark_carry", "official_resumption_reference",
         "invalid_trade_inputs", "trade_without_reference", "observed", "active_without_observed_trade"],
        default="nontrading")
    stats = dict(rows=len(frame), observed_trade_rows=int(trade.sum()), eligible_rows=int(eligible.sum()),
                 disputed_rows=int(conflict.sum()), disputed_carry_rows=int(stale_halt.sum()),
                 invalid_trade_ohlc=int((trade & ~valid_price).sum()),
                 invalid_trade_size=int((trade & ~valid_size).sum()),
                 invalid_trade_reference=int((trade & ~reference).sum()),
                 first_row_invalid_trade_reference=int((trade & ~reference & first).sum()),
                 active_without_observed_trade=int((~trade & frame.trade_status.eq(1)).sum()),
                 missing_mark_rows=int(marks.isna().sum()), missing_st_rows=int(frame.is_st.isna().sum()))
    return frame, stats


def build(output):
    if output.exists():
        raise FileExistsError(f"Use a fresh destination: {output}")
    for name, expected in PINS.items():
        if digest(DATA / name) != expected:
            raise ValueError(f"Source pin mismatch: {name}")
    def official(day, field):
        rows = json.loads((DATA / OFFICIAL / f"sz.000616_2007-11-{day}.json").read_text())[0]["data"]
        return float(rows[0][field])
    mark, reference = official("09", "ss"), official("14", "qss")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        scratch = Path(tmp)
        stage = scratch / "release"
        split_history(scratch)
        years, carry, seen = [], {}, set()
        for year in range(2006, 2027):
            path = scratch / f"{year}.parquet" if year < 2025 else DATA / RESERVED / f"year={year}/data.parquet"
            source = pq.ParquetFile(path)
            frame = source.read(columns=FIELDS).to_pandas()
            source_rows = source.metadata.num_rows
            source.close()
            frame, counts = prepare(frame, year, carry, seen, mark, reference)
            target = stage / f"year={year}/data.parquet"
            target.parent.mkdir(parents=True)
            frame.to_parquet(target, engine="pyarrow", compression="zstd", index=False)
            if pq.ParquetFile(target).metadata.num_rows != source_rows:
                raise ValueError(f"Input/output row mismatch in {year}")
            years.append(dict(year=year, **counts, sessions=frame.trade_date.nunique(),
                              first_date=str(frame.trade_date.min().date()), last_date=str(frame.trade_date.max().date()),
                              sha256=digest(target)))
            print(year, counts, flush=True)
        totals = {key: sum(y[key] for y in years) for key in counts}
        expected = json.loads((DATA / HISTORY / "raw_manifest.json").read_text())["rows"]
        expected += sum(row["rows"] for row in json.loads((DATA / RESERVED / "manifest.json").read_text())["years"])
        if totals["rows"] != expected:
            raise ValueError("Release row reconciliation failed")
        pd.DataFrame(years).to_csv(stage / "yearly.csv", index=False)
        manifest = dict(protocol="retrospective_quote_panel_v1", sources=PINS, years=years, totals=totals,
                        yearly_sha256=digest(stage / "yearly.csv"), builder_sha256=digest(Path(__file__)),
                        input_columns=FIELDS, output_columns=list(frame), computed_returns=False,
                        reserved_strategy_test_open=False)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        # The archive filesystem supports file renames but forbids directory renames.
        # An exclusive directory reserves the release name; the manifest is published last.
        output.mkdir()
        try:
            for source_path in sorted(stage.glob("year=*/data.parquet")):
                destination = output / source_path.relative_to(stage)
                destination.parent.mkdir()
                shutil.copyfile(source_path, destination)
                year = int(destination.parent.name.split("=")[1])
                if digest(destination) != years[year - 2006]["sha256"]:
                    raise IOError(f"Published copy mismatch in {year}")
            shutil.copyfile(stage / "yearly.csv", output / "yearly.csv")
            shutil.copyfile(stage / "manifest.json", output / ".manifest.tmp")
            (output / ".manifest.tmp").rename(output / "manifest.json")
        except Exception:
            shutil.rmtree(output)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    build(parser.parse_args().output)
