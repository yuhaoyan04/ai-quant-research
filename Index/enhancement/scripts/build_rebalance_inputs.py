"""Align published month-end index weights with the signal and execution sessions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xlrd

from bootstrap_data import SECURITY_FIELDS, security_rows

from index_paths import ENHANCEMENT as PROJECT, WORKSPACE
MARKET = WORKSPACE / "A-Share" / "data" / "a_share_full"
SNAPSHOT = PROJECT / "data" / "snapshots" / "20261126T041806765481Z"
BENCHMARK = PROJECT / "data" / "final" / "20261125" / "index_daily.csv"
ARCHIVE = PROJECT / "data" / "rebalance" / "20261125" / "public_archive"
TUSHARE = ARCHIVE.parent / "tushare"
INDICES = {"000852": ("中证1000", 1000), "000300": ("沪深300", 300), "000688": ("科创50", 50)}
PRICE_FIELDS = [
    "trade_date", "instrument_id", "security_id", "source", "available_date",
    "open", "close", "volume", "trade_status", "adjustflag",
]


def make_schedule(start: str, end: str) -> pd.DataFrame:
    calendar = pd.read_parquet(MARKET / "calendar.parquet")
    days = calendar.loc[calendar["is_open"].eq("1"), "cal_date"].sort_values(ignore_index=True)
    if not days.is_unique or not days.gt(end).any():
        raise ValueError("The trading calendar must extend beyond the benchmark end date")
    schedule = pd.DataFrame({"signal_date": days, "execution_date": days.shift(-1)})
    schedule = schedule.groupby(days.str[:7], sort=False).tail(1)
    return schedule.loc[schedule["signal_date"].ge(start) & schedule["execution_date"].le(end)]


def archive_weights(entries: list[dict]) -> pd.DataFrame:
    columns = [*SECURITY_FIELDS, "weight_pct"]
    parts = []
    for entry in entries:
        path = ARCHIVE / entry["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Archived weight checksum changed: {path}")
        book = xlrd.open_workbook(path)
        sheet = book.sheet_by_index(0)
        code = entry["index_code"]
        if sheet.ncols == 9:
            if sheet.row_values(0)[:3] != ["日期Date", "指数代码Index Code", "指数名称Index Name"]:
                raise ValueError(f"Unexpected legacy workbook: {path}")
            exchanges = {"SHH": "XSHG", "SHZ": "XSHE"}
            rows = []
            for i in range(1, sheet.nrows):
                day, idx, name, english, security, sec_name, sec_english, venue, weight = sheet.row_values(i)
                exchange = exchanges[venue]
                rows.append([xlrd.xldate_as_datetime(day, book.datemode).date().isoformat(),
                             idx, name, english, security, sec_name, sec_english, exchange,
                             {"XSHG": "上海证券交易所", "XSHE": "深圳证券交易所"}[exchange],
                             {"XSHG": "Shanghai Stock Exchange", "XSHE": "Shenzhen Stock Exchange"}[exchange],
                             weight])
            precision = 2
        else:
            rows = security_rows(path, code, INDICES[code][1], "weights")
            precision = 3
        frame = pd.DataFrame(rows, columns=columns)
        if (not frame["index_code"].eq(code).all()
                or not frame["as_of"].eq(entry["weight_as_of"]).all()
                or not frame["security_code"].str.fullmatch(r"[0-9]{6}").all()):
            raise ValueError(f"Unexpected index, date, or member codes: {path}")
        frame["retrieved_at_utc"] = entry["retrieved_at_utc"]
        frame["first_observed_at_utc"] = entry["archive_capture_at_utc"]
        frame["weight_source"] = entry["archive_url"]
        frame["weight_decimal_places"] = precision
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def read_tushare_weights() -> pd.DataFrame:
    parts = []
    for path in sorted(TUSHARE.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        code, day = data["index_code"], data["weight_as_of"]
        frame = pd.DataFrame(data["items"], columns=data["fields"])
        if (path.stem != f"{code}-{day}" or code not in INDICES
                or not frame["index_code"].eq(data["provider_symbol"]).all()
                or not frame["trade_date"].eq(day.replace("-", "")).all()):
            raise ValueError(f"Unexpected Tushare index or date: {path}")
        parts.append(pd.DataFrame({
            "as_of": day, "index_code": code, "index_name_zh": INDICES[code][0],
            "security_code": frame["con_code"].str.extract(r"^(\d{6})\.(SH|SZ)$")[0],
            "exchange": frame["con_code"].str[-2:].map({"SH": "XSHG", "SZ": "XSHE"}),
            "weight_pct": pd.to_numeric(frame["weight"]),
            "retrieved_at_utc": data["retrieved_at_utc"],
            "first_observed_at_utc": data["retrieved_at_utc"],
            "weight_source": "https://api.tushare.pro",
            "weight_decimal_places": 4,
        }))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def read_weights(archive: dict) -> pd.DataFrame:
    manifest = json.loads((SNAPSHOT / "manifest.json").read_bytes())
    path = SNAPSHOT / "weights.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["files"]["weights.csv"]["sha256"]:
        raise ValueError("Normalized weights differ from the archived snapshot")
    weights = pd.read_csv(path, dtype={"index_code": str, "security_code": str})
    for column, field in (("retrieved_at_utc", "retrieved_at_utc"), ("weight_source", "url")):
        weights[column] = weights["index_code"].map({
            code: manifest["files"][f"raw/{code}/weights.xls"][field] for code in INDICES
        })
    weights["first_observed_at_utc"] = weights["retrieved_at_utc"]
    weights["weight_decimal_places"] = 3
    if archive.get("weight_workbooks"):
        weights = pd.concat([weights, archive_weights(archive["weight_workbooks"])], ignore_index=True)
    tushare = read_tushare_weights()
    if not tushare.empty:
        weights = pd.concat([weights, tushare], ignore_index=True)
    weights = weights.rename(columns={"as_of": "weight_as_of"})
    weights["instrument_id"] = weights["exchange"].map({"XSHG": "sh.", "XSHE": "sz."}) + weights["security_code"]
    if weights["instrument_id"].isna().any():
        raise ValueError("Invalid constituent identities")
    deduplicated = []
    for (code, day), group in weights.groupby(["index_code", "weight_as_of"]):
        sources = [source.sort_values("instrument_id") for _, source in
                   group.groupby(["weight_source", "first_observed_at_utc"], sort=False)]
        comparison_columns = ["instrument_id", "weight_pct"]
        first = sources[0][comparison_columns].reset_index(drop=True)
        if any(not first.equals(source[comparison_columns].reset_index(drop=True)) for source in sources[1:]):
            raise ValueError(f"Archived sources disagree for {code} {day}")
        deduplicated.append(min(sources, key=lambda source: source["first_observed_at_utc"].iloc[0]))
    return pd.concat(deduplicated, ignore_index=True)


def match_published_membership(ledger: pd.DataFrame, archive: dict) -> pd.DataFrame:
    path = ARCHIVE / "star50-rebalance-membership.csv"
    if not archive.get("star50_replay"):
        return ledger
    receipt = archive["star50_file_receipts"][path.name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["sha256"]:
        raise ValueError("Archived STAR 50 membership checksum changed")
    rows = pd.read_csv(path, dtype={"index_code": str, "security_code": str})
    keys = ["index_code", "signal_date", "execution_date"]
    sizes = rows.groupby([*keys, "session_role"])["security_code"].nunique().unstack()
    if (rows.duplicated([*keys, "session_role", "security_code"]).any()
            or list(sizes.columns) != ["execution", "signal"] or not sizes.eq(50).all().all()):
        raise ValueError("Reconstructed STAR 50 membership is incomplete")
    verified = sizes.reset_index()[keys].assign(execution_membership_verified=True)
    return ledger.drop(columns="execution_membership_verified").merge(
        verified, on=keys, how="left", validate="one_to_one"
    ).assign(execution_membership_verified=lambda frame: frame["execution_membership_verified"].eq(True))


def read_prices(dates: list[str], instruments: list[str]) -> pd.DataFrame:
    parts = []
    for year in sorted({day[:4] for day in dates}):
        path = MARKET / "daily" / f"year={year}" / "data.parquet"
        parts.append(pd.read_parquet(path, columns=PRICE_FIELDS, filters=[
            ("trade_date", "in", [day for day in dates if day.startswith(year)]),
            ("instrument_id", "in", instruments),
        ]))
    prices = pd.concat(parts, ignore_index=True)
    if not prices["adjustflag"].eq("3").all() or prices.duplicated(["trade_date", "instrument_id"]).any():
        raise ValueError("Expected unique raw security-day prices")
    return prices


def session_prices(prices: pd.DataFrame, tag: str) -> pd.DataFrame:
    fields = prices.drop(columns="adjustflag").rename(columns={
        "trade_date": f"{tag}_date",
        **{col: f"{tag}_{col}" for col in ("security_id", "source", "available_date", "open",
                                          "close", "volume", "trade_status")},
    })
    positive_open = np.isfinite(fields[f"{tag}_open"]) & fields[f"{tag}_open"].gt(0)
    fields[f"{tag}_observed_trade"] = (fields[f"{tag}_trade_status"].eq(1)
                                       & fields[f"{tag}_volume"].gt(0) & positive_open)
    return fields


def build(destination: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    benchmark = pd.read_csv(BENCHMARK, dtype={"index_code": str})
    schedule = make_schedule(benchmark["trade_date"].min(), benchmark["trade_date"].max())
    ledger = schedule.merge(pd.DataFrame({"index_code": list(INDICES)}), how="cross")
    archive_path = ARCHIVE / "manifest.json"
    archive = json.loads(archive_path.read_text(encoding="utf-8")) if archive_path.exists() else {}
    weights = read_weights(archive)
    matches = ledger.merge(weights, left_on=["index_code", "signal_date"],
                           right_on=["index_code", "weight_as_of"], how="inner", validate="one_to_many")
    if matches.empty:
        raise ValueError("The archived official weights do not match a scheduled signal date")
    grouped = matches.groupby(["index_code", "signal_date"], sort=False)["weight_pct"]
    for (code, day), series in grouped:
        expected = INDICES[code][1]
        decimals = matches.loc[series.index, "weight_decimal_places"].iloc[0]
        rounding = 0.1 if decimals == 4 else expected * 0.5 * 10.0 ** -decimals + 0.005
        if (len(series) != expected or not np.isfinite(series).all() or not series.gt(0).all()
                or abs(series.sum() - 100) > rounding
                or matches.loc[series.index, "instrument_id"].nunique() != expected):
            raise ValueError(f"Invalid sample count or weight sum for {code} {day}")
    matches["normalized_benchmark_weight"] = matches["weight_pct"] / grouped.transform("sum")
    dates = sorted(set(matches["signal_date"]) | set(matches["execution_date"]))
    prices = read_prices(dates, sorted(matches["instrument_id"].unique()))
    for tag in ("signal", "execution"):
        matches = matches.merge(session_prices(prices, tag), on=[f"{tag}_date", "instrument_id"],
                                how="left", validate="many_to_one")
        matches[f"{tag}_observed_trade"] = matches[f"{tag}_observed_trade"].eq(True)
    if not matches.loc[matches["execution_observed_trade"], "execution_open"].gt(0).all():
        raise ValueError("An observed execution-day trade does not have a valid opening print")

    coverage = matches.groupby(["index_code", "signal_date"], as_index=False).agg(
        exact_weight_rows=("weight_pct", "size"), source_weight_sum_pct=("weight_pct", "sum"),
        signal_price_rows=("signal_source", "count"), execution_price_rows=("execution_source", "count"),
        execution_observed_open_rows=("execution_observed_trade", "sum"),
        snapshot_retrieved_at_utc=("retrieved_at_utc", "first"),
        snapshot_first_observed_at_utc=("first_observed_at_utc", "first"),
    )
    ledger = ledger.merge(coverage, on=["index_code", "signal_date"], how="left", validate="one_to_one")
    counts = ["exact_weight_rows", "signal_price_rows", "execution_price_rows", "execution_observed_open_rows"]
    ledger[counts] = ledger[counts].fillna(0).astype("int64")
    ledger["expected_constituents"] = ledger["index_code"].map({code: i[1] for code, i in INDICES.items()})
    ledger["weight_publication_before_execution_verified"] = False
    ledger["execution_membership_verified"] = False
    ledger = match_published_membership(ledger, archive)
    ledger["status"] = np.where(ledger["exact_weight_rows"].gt(0), "weights_aligned_publication_unverified",
                                "missing_exact_weights")
    ledger["strategy_backtest_ready"] = False

    destination.mkdir(parents=True, exist_ok=True)
    ledger.sort_values(["index_code", "signal_date"]).to_csv(destination / "rebalance_calendar.csv", index=False)
    matches.sort_values(["index_code", "signal_date", "weight_pct"], ascending=[True, True, False]).to_csv(
        destination / "rebalance_inputs_observed.csv", index=False
    )
    return ledger, matches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "data" / "rebalance" / "20261125")
    schedule, inputs = build(parser.parse_args().output)
    print(schedule.groupby(["index_code", "status"]).size().to_string())
    print(f"Archived full weight observations aligned with raw prices: {len(inputs):,} security rows")
