"""Materialize proportional prices for observed weight snapshots and audit research readiness."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from build_adjusted_data import DAILY_SOURCE, PRICES, PROJECT, file_hash

INCEPTION = PROJECT / "data" / "inception" / "20261125"
SAMPLE_COUNTS = {"000300": 300, "000852": 1000}
PRICE_FIELDS = [
    "trade_date", "instrument_id", "security_id", "source", "adjustflag",
    "observed_trade", "trade_status", "pre_close", "volume", *PRICES, "session_id",
    "qfq_status", "qfq_segment_start_session", "qfq_log_scale", "qfq_return_1d",
]
CHAIN = ["security_id", "qfq_segment_start_session"]
TICKER_CHANGES = (
    ("sz.000022", "sz.001872", "2018-12-26", "https://static.cninfo.com.cn/finalpage/2018-12-26/1205690369.PDF"),
    ("sz.000043", "sz.001914", "2019-12-16", "https://www.szse.cn/disclosure/notice/general/t20191211_572534.html"),
)
DELISTINGS = (
    ("sz.000763", "2006-01-04", "https://www.hkexnews.hk/listedco/listconews/sehk/2006/0412/0857/cwp118.pdf"),
    ("sz.000817", "2006-01-04", "https://www.hkexnews.hk/listedco/listconews/sehk/2006/0412/0857/cwp118.pdf"),
    ("sz.000406", "2006-04-21", "https://static.cninfo.com.cn/finalpage/2006-04-27/17070159.PDF"),
    ("sz.000866", "2006-04-21", "https://static.cninfo.com.cn/finalpage/2006-04-27/17070159.PDF"),
    ("sz.000956", "2006-04-21", "https://static.cninfo.com.cn/finalpage/2006-04-27/17070159.PDF"),
    ("sh.600002", "2006-04-24", "https://static.cninfo.com.cn/finalpage/2006-04-27/17070159.PDF"),
    ("sh.T00018", "2006-10-20", "https://finance.sina.cn/sa/2006-10-19/detail-ikknscsi3838647.d.html"),
    ("sh.600205", "2007-04-30", "https://www.sse.com.cn/market/sseindex/diclosure/c/c_20150911_3984931.shtml"),
    ("sh.600296", "2007-04-30", "https://www.sse.com.cn/market/sseindex/diclosure/c/c_20150911_3984931.shtml"),
    ("sh.600472", "2007-12-26", "https://data.eastmoney.com/notices/detail/600472/AN201202270004062118.html"),
    ("sh.600001", "2009-12-29", "https://static.cninfo.com.cn/finalpage/2009-12-26/57440115.PDF"),
    ("sh.600357", "2009-12-29", "https://www.sse.com.cn/disclosure/bond/announcement/corporate/c/2020-09-03/3965455735197536111971600.pdf"),
    ("sh.600631", "2011-08-23", "https://www.sse.com.cn/aboutus/publication/factbook/documents/c/10170570/files/9a7b8e0d00e84d358d02fbba056f7bda.pdf"),
    ("sz.000527", "2013-09-18", "https://static.cninfo.com.cn/finalpage/2013-09-12/63073800.PDF"),
    ("sz.000562", "2015-01-26", "https://static.cninfo.com.cn/finalpage/2015-01-22/1200566719.PDF"),
    ("sh.600832", "2015-05-20", "https://money.finance.sina.com.cn/corp/view/vCB_AllBulletinDetail.php?id=1791695&stockid=600832"),
    ("sh.601299", "2015-05-20", "https://www.sse.com.cn/disclosure/announcement/general/c/c_20150910_3979290.shtml"),
    ("sz.000024", "2015-12-30", "https://disc.static.szse.cn/disc/disk03/finalpage/2024-03-18/9112e050-7c41-4e7c-945b-90066d81d63e.PDF"),
    ("sh.600005", "2017-02-14", "https://www.sse.com.cn/disclosure/announcement/listing/c/c_20170208_4235564.shtml"),
    ("sh.601258", "2023-06-30", "https://static.cninfo.com.cn/finalpage/2023-06-22/1217116389.PDF"),
    ("sz.000982", "2024-08-12", "https://disc.static.szse.cn/download/disc/disk03/finalpage/2024-08-12/c552bbd6-8940-49ef-bbd0-c2c83a3ece6d.PDF"),
    ("sh.600297", "2024-08-28", "https://static.sse.com.cn/disclosure/bond/announcement/company/c/new/2024-08-27/185166_20240827_7DJ3.pdf"),
    ("sh.600837", "2025-03-04", "https://www.sse.com.cn/disclosure/announcement/listing/stock/c/c_20250226_10773005.shtml"),
    ("sh.601989", "2025-09-05", "https://www.sse.com.cn/disclosure/announcement/listing/stock/c/c_20250829_10790128.shtml"),
    ("sh.601059", "2026-10-19", "https://www.sse.com.cn/disclosure/announcement/listing/stock/c/c_20261012_10834561.shtml"),
)
LEGACY_RETURN_TOLERANCE = 0.0001
PRICE_TEXT_COLUMNS = [
    "index_code", "weight_as_of", "trade_date", "instrument_id", "quote_instrument_id",
    "provider_instrument_id", "security_id", "source", "qfq_status", "qfq_anchor_date",
    "price_audit_status", "market_status_evidence",
]
PRICE_NUMERIC_COLUMNS = [
    *PRICES, *(f"qfq_{field}" for field in PRICES), "pre_close", "volume",
    "qfq_return_1d", "vendor_adjusted_close", "early_crosschecked_return",
]
PRICE_INTEGER_COLUMNS = ["trade_status", "session_id", "qfq_segment_start_session"]


def input_data(directory: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    manifest = json.loads((directory / "manifest.json").read_bytes())
    for name in (
        "index_daily.csv", "calendar.csv", "rebalance_calendar.csv",
        "complete_weight_snapshots.parquet", "csi300_2005_stock_prices.parquet",
    ):
        if file_hash(directory / name) != manifest["outputs"][name]["sha256"]:
            raise ValueError(f"Integrity check failed for {name}")
    index = pd.read_csv(directory / "index_daily.csv", dtype={"index_code": str})
    schedule = pd.read_csv(directory / "rebalance_calendar.csv", dtype={"index_code": str})
    weights = pd.read_parquet(directory / "complete_weight_snapshots.parquet")
    sessions = pd.read_csv(directory / "calendar.csv", dtype=str)["trade_date"]
    if not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("The reference calendar must contain increasing unique trading dates")
    if (not index["price_close"].gt(0).all() or not index["total_return_close"].gt(0).all()
            or index.duplicated(["index_code", "trade_date"]).any()):
        raise ValueError("The benchmark has duplicate dates or an invalid closing price")
    for code, block in index.groupby("index_code"):
        launch = manifest["index_daily"][code]["publication_date"]
        expected = sessions[sessions.between(launch, index["trade_date"].max())]
        if block["trade_date"].tolist() != expected.tolist():
            raise ValueError(f"The benchmark trading calendar is incomplete for {code}")
    if weights.duplicated(["index_code", "weight_as_of", "instrument_id"]).any():
        raise ValueError("The weights contain duplicate constituent keys")
    selected = schedule.loc[schedule["complete_weight_snapshot"], ["index_code", "signal_date"]]
    actual = selected.merge(
        weights, left_on=["index_code", "signal_date"], right_on=["index_code", "weight_as_of"]
    )
    checks = actual.groupby(["index_code", "signal_date"]).agg(
        rows=("instrument_id", "size"), total=("weight_pct", "sum"),
    )
    expected = pd.Series(checks.index.get_level_values("index_code").map(SAMPLE_COUNTS), index=checks.index)
    for record in manifest.get("documented_member_counts", []):
        for receipt in record["evidence"]:
            if file_hash(directory / receipt["path"]) != receipt["sha256"]:
                raise ValueError(f"Membership evidence changed: {receipt['path']}")
        verified_dates = set(record["weight_dates"])
        affected = (checks.index.get_level_values("index_code") == record["index_code"]) & (
            checks.index.get_level_values("signal_date").isin(verified_dates)
        )
        expected.loc[affected] = record["expected_constituents"]
    if (len(checks) != len(selected) or not checks["rows"].eq(expected).all()
            or not checks["total"].sub(100).abs().le(0.50).all()
            or not actual["weight_pct"].gt(0).all()):
        raise ValueError("A selected month-end snapshot fails the constituent or weights checks")
    return index, schedule, weights, sessions


def maintenance_scope(index: pd.DataFrame, schedule: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    settings = json.loads((PROJECT / "config" / "research-v1.json").read_bytes())
    starts = settings["benchmark_maintenance_start"]
    index_dates = index["index_code"].map(starts)
    if index_dates.isna().any():
        raise ValueError("Every maintained benchmark needs a starting session")
    index = index.loc[index["trade_date"].ge(index_dates)].copy()
    actual_starts = index.groupby("index_code")["trade_date"].first()
    if not actual_starts.eq(actual_starts.index.map(starts)).all() or set(actual_starts.index) != set(starts):
        raise ValueError("A configured benchmark starting date is outside the market calendar")
    first = index["trade_date"].eq(index["index_code"].map(starts))
    index.loc[first, ["price_daily_return", "total_return_daily_return"]] = np.nan
    for level, rebased in [("price_close", "price_rebased_100"), ("total_return_close", "total_return_rebased_100")]:
        index[rebased] = 100 * index[level] / index.groupby("index_code")[level].transform("first")
    schedule = schedule.loc[schedule["signal_date"].ge(schedule["index_code"].map(starts))].copy()
    return index, schedule


def required_prices(
    index: pd.DataFrame, schedule: pd.DataFrame, weights: pd.DataFrame, sessions: pd.Series,
) -> pd.DataFrame:
    by_snapshot = weights.groupby(["index_code", "weight_as_of"])["instrument_id"]
    parts = []
    for code, months in schedule.groupby("index_code"):
        months = months.sort_values("signal_date")
        last_day = index.loc[index["index_code"].eq(code), "trade_date"].max()
        launch = index.loc[index["index_code"].eq(code), "trade_date"].min()
        windows = months.assign(window_end=months["execution_date"].shift(-1, fill_value=last_day))
        first = windows.iloc[0]
        if first.signal_date != launch:
            windows = pd.concat([pd.DataFrame([{
                "signal_date": launch, "execution_date": launch, "window_end": first.execution_date,
                "complete_weight_snapshot": (code, launch) in by_snapshot.groups,
            }]), windows], ignore_index=True)
        for month in windows.itertuples(index=False):
            if not month.complete_weight_snapshot:
                continue
            instruments = by_snapshot.get_group((code, month.signal_date)).to_numpy()
            days = sessions[sessions.between(month.signal_date, month.window_end)].to_numpy()
            parts.append(pd.DataFrame({
                "index_code": code, "weight_as_of": month.signal_date,
                "trade_date": np.repeat(days, len(instruments)),
                "instrument_id": np.tile(instruments, len(days)),
            }))
    return pd.concat(parts, ignore_index=True)


def adjustment_anchors(source: Path, years: list[str], instruments: list[str], cutoff: str) -> pd.DataFrame:
    anchors = []
    for year in years:
        bars = pd.read_parquet(source / "daily" / f"year={year}" / "data.parquet",
                               columns=[*CHAIN, "trade_date", "qfq_log_scale"], filters=[
                                   ("instrument_id", "in", instruments),
                                   ("canonical_security_day", "==", True),
                                   ("observed_trade", "==", True),
                               ])
        eligible = bars.loc[pd.to_datetime(bars["trade_date"]).le(pd.Timestamp(cutoff))]
        eligible = eligible.dropna(subset=[*CHAIN, "qfq_log_scale"])
        anchors.append(eligible.sort_values("trade_date").drop_duplicates(CHAIN, keep="last"))
    return pd.concat(anchors).sort_values("trade_date").drop_duplicates(CHAIN, keep="last").rename(
        columns={"trade_date": "qfq_anchor_date", "qfq_log_scale": "qfq_anchor_log_scale"}
    )


def prices_for_year(source: Path, year: str, instruments: list[str], anchors: pd.DataFrame) -> pd.DataFrame:
    prices = pd.read_parquet(source / "daily" / f"year={year}" / "data.parquet",
                             columns=PRICE_FIELDS, filters=[
                                 ("instrument_id", "in", instruments),
                                 ("canonical_security_day", "==", True),
                             ])
    prices = prices.merge(anchors, on=CHAIN, how="left", validate="many_to_one")
    if not prices["adjustflag"].eq("3").all():
        raise ValueError(f"Non-raw prices in the local quote panel for {year}")
    priced = prices["observed_trade"] & prices["qfq_anchor_log_scale"].notna()
    scale = np.exp(prices["qfq_log_scale"] - prices["qfq_anchor_log_scale"]).where(priced)
    for field in PRICES:
        prices[f"qfq_{field}"] = prices[field] * scale
    linked = prices["qfq_status"].eq("linked")
    if not np.allclose(
        prices.loc[linked, "qfq_return_1d"],
        prices.loc[linked, "close"] / prices.loc[linked, "pre_close"] - 1,
        rtol=0, atol=1e-12,
    ):
        raise ValueError(f"The proportional returns differ from the ex-right references in {year}")
    adjusted_ohlc = prices.loc[priced, [f"qfq_{field}" for field in PRICES]]
    if not (np.isfinite(adjusted_ohlc) & adjusted_ohlc.gt(0)).all().all():
        raise ValueError(f"Invalid adjusted OHLC in {year}")
    chain = prices.loc[priced].sort_values(["security_id", "session_id"]).groupby(CHAIN, sort=False)
    adjacent = prices.loc[priced, "session_id"].sub(chain["session_id"].shift()).eq(1) & linked
    differences = prices.loc[priced, "qfq_close"].div(chain["qfq_close"].shift()).sub(1)
    if not np.allclose(differences.loc[adjacent[adjacent].index],
                       prices.loc[adjacent[adjacent].index, "qfq_return_1d"], atol=1e-12, rtol=0):
        raise ValueError(f"Rebased prices break a verified daily return link in {year}")
    prices["trade_date"] = pd.to_datetime(prices["trade_date"]).dt.strftime("%Y-%m-%d")
    prices["qfq_anchor_date"] = pd.to_datetime(prices["qfq_anchor_date"]).dt.strftime("%Y-%m-%d")
    prices["provider_instrument_id"] = prices["instrument_id"]
    old_code = prices["instrument_id"].eq("sh.601360") & prices["trade_date"].lt("2018-02-28")
    prices.loc[old_code, "instrument_id"] = "sh.601313"
    return prices.drop(columns=["adjustflag", "qfq_anchor_log_scale", "qfq_log_scale"])


def legacy_quotes(evidence: Path) -> pd.DataFrame:
    manifest_file = evidence / "legacy_quotes_manifest.json"
    if not manifest_file.is_file():
        return pd.DataFrame()
    manifest = json.loads(manifest_file.read_bytes())
    path = evidence / "legacy_quotes.parquet"
    if file_hash(path) != manifest["quotes_sha256"]:
        raise ValueError("The archived legacy OHLC does not match its receipt")
    prices = pd.read_parquet(path)
    return prices.assign(
        provider_instrument_id=prices["instrument_id"], source="Sina historical raw OHLC",
        qfq_status="legacy_raw_only", qfq_close=np.nan,
    )


def check_early_prices(
    early: pd.DataFrame, next_year: pd.DataFrame, evidence: Path, sessions: pd.Series,
    suspensions: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    path = evidence / "factor_manifest.json"
    if not path.is_file():
        return early, {}
    receipts = json.loads(path.read_bytes())
    first_quotes = next_year.loc[next_year["qfq_close"].notna()].sort_values("trade_date")
    first_quotes = first_quotes.drop_duplicates("instrument_id").set_index("instrument_id")
    trading_day = pd.Series(sessions.index, index=sessions)
    suspended_sessions = {
        instrument: set(rows["trade_date"].map(trading_day).dropna().astype(int))
        for instrument, rows in suspensions.groupby("instrument_id")
    }
    price_checks = {}
    for instrument, history in early.groupby("instrument_id"):
        receipt = receipts.get(instrument)
        if receipt is None or instrument not in first_quotes.index or len(history) < 2:
            continue
        raw = evidence / receipt["path"]
        if file_hash(raw) != receipt["sha256"]:
            raise ValueError(f"The historical proportional factors changed for {instrument}")
        factor_payload = json.JSONDecoder().raw_decode(raw.read_text().split("=", 1)[1].lstrip())[0]
        factors = pd.DataFrame(factor_payload["data"]).sort_values("d")
        factors["f"] = pd.to_numeric(factors["f"])
        if not factors["d"].is_unique or not np.isfinite(factors["f"]).all() or not factors["f"].gt(0).all():
            raise ValueError(f"Invalid historical proportional factors for {instrument}")
        history = history.sort_values("trade_date")
        first = first_quotes.loc[instrument]
        dates = pd.Index(history["trade_date"])
        factor_indices = pd.Index(factors["d"]).searchsorted(
            [*dates, first["trade_date"]], side="right"
        ) - 1
        if (factor_indices < 0).any():
            continue
        audit_factors = factors["f"].to_numpy()[factor_indices]
        proportional = history["close"].div(audit_factors[:-1])
        candidate_returns = proportional.pct_change(fill_method=None)
        vendor_returns = history["vendor_adjusted_close"].pct_change(fill_method=None)
        daily_error = (candidate_returns - vendor_returns).abs()
        observed_sessions = history["trade_date"].map(trading_day)
        consecutive = observed_sessions.diff().eq(1)
        documented = suspended_sessions.get(instrument, set())
        if documented:
            for row in observed_sessions.diff().gt(1).loc[lambda gaps: gaps].index:
                current = int(observed_sessions.loc[row])
                previous = int(observed_sessions.shift().loc[row])
                consecutive.loc[row] = all(day in documented for day in range(previous + 1, current))
        both_sources = candidate_returns.where(consecutive & daily_error.le(LEGACY_RETURN_TOLERANCE))
        early.loc[history.index, "early_crosschecked_return"] = both_sources
        error = daily_error.max()
        connected_return = (first["close"] / audit_factors[-1]) / proportional.iloc[-1] - 1
        official_reference = first["pre_close"]
        if not pd.notna(official_reference) or official_reference <= 0:
            continue
        boundary_error = abs(connected_return - (first["close"] / official_reference - 1))
        passed = bool(error <= LEGACY_RETURN_TOLERANCE and boundary_error <= LEGACY_RETURN_TOLERANCE)
        price_checks[instrument] = {"max_return_error": float(error), "boundary_return_error": float(boundary_error),
                                    "continuous_proportional_price_passed": passed,
                                    "daily_crosschecked_returns": int(both_sources.count())}
        if not passed:
            continue
        scale = first["qfq_close"] / (first["close"] / audit_factors[-1]) / audit_factors[:-1]
        for field in PRICES:
            early.loc[history.index, f"qfq_{field}"] = history[field].to_numpy() * scale
        early.loc[history.index, "qfq_anchor_date"] = first["qfq_anchor_date"]
        early.loc[history.index, "qfq_return_1d"] = candidate_returns.where(consecutive)
        early.loc[history.index, "qfq_status"] = "legacy_proportional_link_verified"
    return early, price_checks


def check_reference_returns(prices: pd.DataFrame, evidence: Path, sessions: pd.Series) -> tuple[pd.DataFrame, int]:
    receipt_path = evidence / "juyuan_early_close_reference.json"
    if prices.empty or not receipt_path.is_file():
        return prices, 0
    receipt = json.loads(receipt_path.read_bytes())
    archive = evidence / receipt["reference_path"]
    if file_hash(archive) != receipt["reference_sha256"]:
        raise ValueError("The archived closing price references do not match their receipt")
    reference = pd.read_parquet(archive, columns=["instrument_id", "trade_date", "ClosePrice", "PrevClosePrice"])
    matches = prices.merge(reference, on=["instrument_id", "trade_date"], how="left", validate="one_to_one")
    matches = matches.sort_values(["instrument_id", "trade_date"])
    session_number = pd.Series(sessions.index, index=sessions)
    matches["reference_session"] = matches["trade_date"].map(session_number)
    history = matches.groupby("instrument_id", sort=False)
    prior_close = history["close"].shift()
    consecutive = matches["reference_session"].sub(history["reference_session"].shift()).eq(1)
    same_close = matches["close"].gt(0) & matches["close"].sub(matches["ClosePrice"]).abs().le(0.0001)
    unchanged_reference = prior_close.gt(0) & prior_close.sub(matches["PrevClosePrice"]).abs().le(0.0001)
    reference_return = matches["close"].div(matches["PrevClosePrice"].where(matches["PrevClosePrice"].gt(0))).sub(1)
    agreement = unchanged_reference
    if "vendor_adjusted_close" in matches.columns:
        vendor = matches["vendor_adjusted_close"].div(history["vendor_adjusted_close"].shift()).sub(1)
        agreement = agreement | reference_return.sub(vendor).abs().le(LEGACY_RETURN_TOLERANCE)
    added = consecutive & same_close & agreement & matches["early_crosschecked_return"].isna()
    matches.loc[added, "early_crosschecked_return"] = reference_return[added]
    return matches[prices.columns], int(added.sum())


def suspension_dates(directory: Path) -> pd.DataFrame:
    keys = ["trade_date", "instrument_id"]
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        return pd.DataFrame(columns=[*keys, "suspension_evidence"])
    manifest = json.loads(manifest_path.read_bytes())
    path = directory / "documented_suspensions.csv"
    if file_hash(path) != manifest["outputs"][path.name]:
        raise ValueError(f"Integrity check failed for {path}")
    dates = pd.read_csv(path, dtype=str)
    if (dates.duplicated(keys).any()
            or not dates["trade_date"].between(dates["full_day_begin"], dates["full_day_end"]).all()):
        raise ValueError("Invalid full-day suspension evidence")
    receipts = {
        entry["path"]: entry["sha256"]
        for source in ("eastmoney_sources", "supplemental_notice_sources", "sohu_sources")
        for entry in manifest.get(source, [])
    }
    evidence_paths = set(dates["evidence_path"])
    if "corroborating_evidence_path" in dates:
        evidence_paths.update(dates["corroborating_evidence_path"].dropna())
    for evidence_path in evidence_paths:
        evidence = directory / evidence_path
        if not evidence.is_file() or file_hash(evidence) != receipts.get(evidence_path):
            raise ValueError(f"Integrity check failed for suspension evidence: {evidence_path}")
    return dates[[*keys, "evidence_path"]].rename(columns={"evidence_path": "suspension_evidence"})


def audit_prices(inception: Path, source: Path, destination: Path, required: pd.DataFrame,
                 sessions: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    required["year"] = required["trade_date"].str[:4]
    required["quote_instrument_id"] = required["instrument_id"]
    for previous, current, effective_date, _ in TICKER_CHANGES:
        after = required["instrument_id"].eq(previous) & required["trade_date"].ge(effective_date)
        required.loc[after, "quote_instrument_id"] = current
    instruments = sorted(set(required["quote_instrument_id"]) | {"sh.601360"})
    years = sorted(set(required["year"]) - {"2005"})
    price_manifest = json.loads((source / "manifest.json").read_bytes())
    if price_manifest["version"] != "daily_qfq_v1":
        raise ValueError("Expected the verified local proportional price source")
    for year in years:
        relative = f"daily/year={year}/data.parquet"
        if file_hash(source / relative) != price_manifest["partitions"][relative]["sha256"]:
            raise ValueError(f"Integrity check failed for {relative}")
    anchors = adjustment_anchors(source, years, instruments, required["trade_date"].max())
    next_year = prices_for_year(source, "2006", instruments, anchors) if "2005" in set(required["year"]) else None
    early = pd.read_parquet(inception / "csi300_2005_stock_prices.parquet")
    early["instrument_id"] = early["stock_code"].str[-2:].str.lower() + "." + early["stock_code"].str[:6]
    early["provider_instrument_id"] = early["instrument_id"]
    early["source"] = "DoltHub ts_a_stock_eod_price"
    early["volume"] = early["volume_lots"] * 100
    early["trade_status"] = pd.Series(pd.NA, index=early.index, dtype="Int8")
    early["qfq_status"] = "vendor_adjusted_close_unverified"
    early["qfq_close"] = np.nan
    early = early.drop(columns=["stock_code", "volume_lots", "vendor_amount"])
    evidence = inception / "early_price_evidence"
    alternate_quotes = legacy_quotes(evidence)
    suspensions = suspension_dates(inception / "market_status_evidence")
    early_checks = {}
    if next_year is not None:
        early, early_checks = check_early_prices(early, next_year, evidence, sessions, suspensions)
    early["early_crosschecked_return"] = early.get("early_crosschecked_return", np.nan)
    alternate_quotes["early_crosschecked_return"] = np.nan
    sina_dolt_crosschecks = int(early["early_crosschecked_return"].count())
    early, new_reference_checks = check_reference_returns(early, evidence, sessions)
    alternate_quotes, legacy_reference_checks = check_reference_returns(alternate_quotes, evidence, sessions)
    detail = []
    missing = []
    missing_keys = ["index_code", "instrument_id", "trade_date"]
    destination.mkdir(parents=True, exist_ok=True)
    for year, expected in required.groupby("year", sort=True):
        if year == "2005":
            prices = early
        else:
            prices = next_year.copy() if year == "2006" and next_year is not None else prices_for_year(
                source, year, instruments, anchors
            )
            prices["vendor_adjusted_close"] = np.nan
        if not alternate_quotes.empty:
            extra = alternate_quotes.loc[alternate_quotes["trade_date"].str.startswith(year)]
            prices = pd.concat([prices, extra], ignore_index=True)
        joined = expected.drop(columns="year").merge(
            prices.rename(columns={"instrument_id": "quote_instrument_id"}),
            on=["trade_date", "quote_instrument_id"], how="left", validate="many_to_one",
        ).merge(
            suspensions, on=["trade_date", "instrument_id"], how="left", validate="many_to_one",
        )
        status = joined["qfq_status"].fillna("price_missing")
        joined["price_audit_status"] = status
        joined.loc[status.eq("no_trade") & joined["trade_status"].eq(0), "price_audit_status"] = "reported_no_trade"
        verified = status.isin(["initial", "linked"]) & joined["qfq_close"].notna()
        joined.loc[verified, "price_audit_status"] = "verified_proportional_price"
        suspended = status.eq("price_missing") & joined["suspension_evidence"].notna()
        joined["market_status_evidence"] = joined["suspension_evidence"].where(suspended)
        joined.loc[suspended, "price_audit_status"] = "documented_suspension"
        for symbol, effective_date, notice in DELISTINGS:
            affected = (joined["price_audit_status"].eq("price_missing")
                        & joined["instrument_id"].eq(symbol) & joined["trade_date"].ge(effective_date))
            joined.loc[affected, "price_audit_status"] = "delisted_action_pending"
            joined.loc[affected, "market_status_evidence"] = notice
        counts = joined.groupby(["index_code", "weight_as_of", "price_audit_status"]).size().rename("rows")
        detail.append(counts.reset_index())
        gaps = joined.loc[joined["price_audit_status"].eq("price_missing"), missing_keys]
        missing.append(gaps.groupby(missing_keys).size().rename("rebalance_windows").reset_index())
        schema = {
            **dict.fromkeys(PRICE_TEXT_COLUMNS, "string"),
            **dict.fromkeys(PRICE_NUMERIC_COLUMNS, "float64"),
            **dict.fromkeys(PRICE_INTEGER_COLUMNS, "Int32"),
            "observed_trade": "boolean",
        }
        export = joined.reindex(columns=list(schema)).astype(schema)
        export.to_parquet(destination / f"prices_{year}.parquet", index=False, compression="zstd")
    counts = pd.concat(detail).groupby(["index_code", "weight_as_of", "price_audit_status"],
                                      as_index=False)["rows"].sum()
    gaps = pd.concat(missing).sort_values(["index_code", "trade_date", "instrument_id"])
    return counts, gaps, {
        "documented_suspension_dates": len(suspensions),
        "early_proportional_return_tolerance": LEGACY_RETURN_TOLERANCE,
        "early_verified_linked_securities": sum(
            row["continuous_proportional_price_passed"] for row in early_checks.values()
        ),
        "early_crosschecked_daily_returns": sina_dolt_crosschecks + new_reference_checks + legacy_reference_checks,
        "early_sina_dolt_crosschecked_daily_returns": sina_dolt_crosschecks,
        "additional_early_daily_returns_from_close_reference": new_reference_checks + legacy_reference_checks,
        "early_price_crosscheck": early_checks,
    }


def build(inception: Path, source: Path, destination: Path) -> dict:
    index, schedule, weights, sessions = input_data(inception)
    index, schedule = maintenance_scope(index, schedule)
    required = required_prices(index, schedule, weights, sessions)
    counts, gaps, checks = audit_prices(inception, source, destination, required, sessions)
    counts.to_csv(destination / "daily_price_checks.csv", index=False)
    gaps.to_csv(destination / "unexplained_price_dates.csv", index=False)
    resolved = [
        "verified_proportional_price", "reported_no_trade",
        "legacy_proportional_link_verified", "documented_suspension",
    ]
    unresolved = counts.loc[~counts["price_audit_status"].isin(resolved)].groupby(
        ["index_code", "weight_as_of"], as_index=False
    )["rows"].sum()
    report = schedule.merge(unresolved.rename(columns={
        "weight_as_of": "signal_date", "rows": "unresolved_price_rows",
    }), on=["index_code", "signal_date"], how="left", validate="one_to_one")
    report["unresolved_price_rows"] = report["unresolved_price_rows"].fillna(0).astype("Int64")
    report.loc[~report["complete_weight_snapshot"], "unresolved_price_rows"] = pd.NA
    report["price_checks_passed"] = report["unresolved_price_rows"].eq(0).fillna(False)
    report["ready"] = (report["price_checks_passed"] & report["weight_publication_before_execution_verified"]
                       & report["execution_membership_verified"])
    report.to_csv(destination / "readiness_calendar.csv", index=False)
    missing_initial_weight = sorted(set(SAMPLE_COUNTS) - set(
        index.groupby("index_code")["trade_date"].min().rename("weight_as_of").reset_index()
        .merge(weights[["index_code", "weight_as_of"]].drop_duplicates())["index_code"]
    ))
    result = {
        "ready": bool(report["ready"].all() and not missing_initial_weight and unresolved.empty),
        "latest_index_session": index["trade_date"].max(),
        "maintenance_start_by_index": index.groupby("index_code")["trade_date"].min().to_dict(),
        "missing_maintenance_start_snapshot_indices": missing_initial_weight,
        "sources_for_ticker_changes": [entry[-1] for entry in TICKER_CHANGES],
        "sources_for_delisting_checks": [entry[-1] for entry in DELISTINGS],
        **{key: value for key, value in checks.items() if key != "early_price_crosscheck"},
        "by_index": {},
    }
    (destination / "early_price_crosscheck.json").write_text(json.dumps(checks["early_price_crosscheck"], indent=2) + "\n")
    for code, block in report.groupby("index_code"):
        price_counts = counts[counts["index_code"].eq(code)].groupby("price_audit_status")["rows"].sum()
        result["by_index"][code] = {
            "required_months": len(block),
            "complete_weight_months": int(block["complete_weight_snapshot"].sum()),
            "ready_months": int(block["ready"].sum()),
            "missing_weight_months": block.loc[~block["complete_weight_snapshot"], "signal_date"].tolist(),
            "unexplained_price_dates": int(gaps["index_code"].eq(code).sum()),
            "price_rows_by_status": {key: int(n) for key, n in price_counts.items()},
        }
    (destination / "readiness.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inception", type=Path, default=INCEPTION)
    parser.add_argument("--price-source", type=Path, default=DAILY_SOURCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-ready", action="store_true")
    args = parser.parse_args()
    output = args.output or args.inception / "readiness"
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temporary:
        scratch = Path(temporary)
        result = build(args.inception, args.price_source, scratch)
        for path in sorted(scratch.iterdir(), key=lambda item: item.name == "readiness.json"):
            target = output / path.name
            buffer = target.with_suffix(target.suffix + ".partial")
            copyfile(path, buffer)
            buffer.replace(target)
    print(json.dumps(result, indent=2))
    if args.require_ready and not result["ready"]:
        raise SystemExit(1)
