import errno
from pathlib import Path
import sys

import pandas as pd
import pyarrow as pa
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from apply_daily_amount_repairs import amend_table, publish
from audit_intraday_5m import audit, exclude_block_vwap, key_codes, pin_sealed_file, publish_accepted_endpoints, repair_endpoints, seal_bars
from build_intraday_5m_qfq import publish_endpoints, save_json, save_parquet
from build_minutes_from_trade_archive import aggregate
from freeze_a_share_dataset import freeze
from quant_research.experiment_registry import sha256_file
from rebase_intraday_code_changes import rebase


def write_shard(root, name, daily, *, valid=True, source="fallback_5m", legacy=False):
    key = Path(f"source={source}") / name
    bars_path = root / "bars" / key / "data.parquet"
    audit_path = root / "audit" / key
    bar_fields = daily[["instrument_id", "trade_date", "qfq_multiplier"]]
    bars = pd.concat([bar_fields.assign(timestamp=bar_fields["trade_date"] + pd.Timedelta(minutes=minute))
                      for minute in (895, 900)], ignore_index=True)
    for field in ("open", "high", "low", "close"):
        bars[field] = 10.0
        bars[f"qfq_{field}"] = 5.0
    bars["shares"] = 50 if valid else 45
    bars["amount"] = bars["shares"] * 10.0
    bars["quote_valid"] = bars["trades_valid"] = bars["complete_grid"] = True
    save_parquet(bars_path, bars)
    endpoints = daily[["instrument_id", "trade_date"]].assign(bars_present=2, preclose1455=5.0, tail_vwap=5.0,
                    daily_volume_compatible=valid, share_relative_error=0.0, amount_relative_error=0.0)
    save_parquet(audit_path / "endpoints.parquet", endpoints)
    receipt = {"rows": len(bars), "stock_days": len(endpoints), "source_digest": name, "bars_sha256": sha256_file(bars_path)}
    if not legacy:
        receipt["endpoints_sha256"] = sha256_file(audit_path / "endpoints.parquet")
    save_json(audit_path / "manifest.json", receipt)


def test_verified_daily_amount_refreshes_only_the_affected_record_and_tail_vwap():
    today = pd.Timestamp("2022-07-20")
    original = pa.table({"instrument_id": ["sz.301221", "sz.301222"],
                         "trade_date": [today.date(), today.date()], "volume": [300, 50],
                         "amount": [800.0, None], "vwap_est": [800 / 300, None], "close": [11.0, 12.0]})
    patch = pd.DataFrame({"instrument_id": ["sz.301221"], "trade_date": ["2022-07-20"], "volume": [300],
                          "original_amount": [800.0], "corrected_amount": [3200.0]})
    revised = amend_table(original, patch)
    assert revised.column("amount").to_pylist() == [3200.0, None]
    assert revised.column("vwap_est").to_pylist() == [3200 / 300, None]
    assert revised.column("close").equals(original.column("close"))
    with pytest.raises(ValueError, match="previous daily"):
        amend_table(original, patch.assign(volume=299))
    bars = pd.DataFrame({"instrument_id": ["sz.301221"] * 2, "trade_date": [today] * 2,
                         "timestamp": [today + pd.Timedelta(hours=14, minutes=55), today + pd.Timedelta(hours=15)],
                         "qfq_multiplier": [0.5] * 2, "qfq_close": [5.0, 5.5], "shares": [100, 200],
                         "amount": [1000.0, 2200.0], "quote_valid": True, "trades_valid": True, "complete_grid": True})
    stale = pd.DataFrame({"instrument_id": ["sz.301221"], "trade_date": [today], "tail_vwap": [None]})
    endpoints = repair_endpoints(bars, stale, patch, sparse=False)
    assert endpoints["daily_volume_compatible"].item()
    assert endpoints["tail_vwap"].item() == pytest.approx(0.5 * 3200 / 300)


def test_acceptance_requires_reconciliation_and_seals_whole_day_replacements(tmp_path):
    output = tmp_path / "intraday"
    reference = tmp_path / "reference"
    daily = pd.DataFrame({"instrument_id": ["sh.600000", "sz.000001"],
                          "trade_date": [pd.Timestamp("2026-01-05")] * 2,
                          "qfq_multiplier": 0.5, "volume": 100, "amount": 1000.0})
    save_parquet(reference / "daily/year=2026/data.parquet", daily)
    save_json(reference / "daily_manifest.json", {"observed_daily_rows": 2, "upstream_manifest_sha256": "test"})
    write_shard(output, "primary", daily.iloc[:1], valid=False, source="trades_1m", legacy=True)
    first = audit(output, reference, workers=2)
    assert first["backlog_counts"] == {"missing_bars": 1}
    assert first["accepted_daily_total_differences"] == 1
    publish_accepted_endpoints(output, reference, first, workers=2)
    partial = pd.read_parquet(output / "accepted_endpoints.parquet")
    assert partial["instrument_id"].tolist() == ["sh.600000"]
    assert not partial["daily_volume_compatible"].item()
    assert partial["tail_vwap"].item() == pytest.approx(5.0)
    with pytest.raises(ValueError, match="must pass acceptance"):
        seal_bars(output, reference, first)
    write_shard(output / "candidates/test", "replacement", daily)
    accepted = audit(output, reference, workers=2)
    assert accepted["state"] == "passed"
    assert accepted["accepted_replacements"] == 2
    assert accepted["accepted_daily_total_differences"] == 0
    sealed = seal_bars(output, reference, accepted)
    prices = pd.read_parquet(sealed / "endpoints.parquet")
    assert set(prices["instrument_id"]) == set(daily["instrument_id"])
    assert len(list(sealed.glob("bars/**/data.parquet"))) == 1


def test_beijing_verified_session_selects_bars_without_gross_volume(tmp_path):
    output, reference = tmp_path / "intraday", tmp_path / "reference"
    daily = pd.DataFrame({"instrument_id": ["bj.920261"], "trade_date": [pd.Timestamp("2024-06-18")],
                          "qfq_multiplier": 0.5, "volume": 100, "amount": 1000.0})
    save_parquet(reference / "daily/year=2024/data.parquet", daily)
    save_json(reference / "daily_manifest.json", {"observed_daily_rows": 1, "upstream_manifest_sha256": "test"})
    write_shard(output, "gross", daily, source="trades_1m")
    write_shard(output / "candidates/session", "regular", daily, valid=False)
    patch = daily[["instrument_id", "trade_date", "volume"]].assign(trade_date="2024-06-18",
                     original_amount=1000.0, corrected_amount=900.0, corrected_volume=90)
    witness = tmp_path / "verified.parquet"
    save_parquet(witness, patch)
    revised = tmp_path / "session_reference"
    publish(reference, revised, witness, patch, manifest_name="daily_manifest.json", regular_session=True)
    assert pd.read_parquet(reference / "daily/year=2024/data.parquet")["volume"].item() == 100
    accepted = audit(output, revised, workers=2)
    assert accepted["state"] == "passed"
    assert accepted["accepted_replacements"] == 1
    sealed = seal_bars(output, revised, accepted)
    endpoints = pd.read_parquet(sealed / "endpoints.parquet")
    assert endpoints["tail_vwap"].item() == pytest.approx(5.0)


def test_historical_shanghai_trade_archive_accepts_literal_null_marker(tmp_path):
    path = tmp_path / "trades.parquet"
    save_parquet(path, pd.DataFrame({"wind_code": ["601313.SH", "601313.SH"], "date": [20170220, 20170220],
                 "time": [93_010_000, 93_020_000], "trade_code": ["\0", "C"],
                 "price": [150_000, 151_000], "volume": [100, 200]}))
    daily = pd.DataFrame({"instrument_id": ["sh.601313"], "volume": [100], "amount": [1500.0], "close": [15.0]})
    bars, check = aggregate(path, "20170220", daily)
    assert bars["shares"].item() == 100
    assert bars["amount"].item() == 1500.0
    assert check["share_relative_error"].item() == 0


def test_definite_block_trade_in_closing_bar_only_suppresses_vwap(tmp_path):
    day = pd.Timestamp("2021-12-09")
    keys = pd.DataFrame({"instrument_id": ["bj.920185"], "trade_date": [day]})
    block = keys.assign(block_shares=410212, block_amount=45168443.32)
    block.index = key_codes(block)
    source = tmp_path / "source.parquet"
    save_parquet(source, keys.assign(timestamp=day + pd.Timedelta(hours=15), low=160.5, high=161.0,
                 shares=414965, amount=45930951.97))
    mark = exclude_block_vwap(keys.assign(preclose1455=160.0, tail_vwap=111.0), source, block)
    assert mark["block_trade_in_tail"].item()
    assert mark["preclose1455"].item() == 160.0
    assert mark["tail_vwap"].isna().all()


def test_late_primary_arrival_can_overlap_an_existing_fallback(tmp_path):
    daily = pd.DataFrame({"instrument_id": ["sh.600000", "sz.000001"],
                          "trade_date": [pd.Timestamp("2026-01-05")] * 2,
                          "qfq_multiplier": 0.5, "volume": 100, "amount": 1000.0})
    output = tmp_path / "intraday"
    reference = tmp_path / "reference"
    save_parquet(reference / "daily/year=2026/data.parquet", daily)
    save_json(reference / "daily_manifest.json", {"observed_daily_rows": 2, "upstream_manifest_sha256": "test"})
    write_shard(output, "published_fallback", daily)
    write_shard(output, "arrived", daily.iloc[:1], source="trades_1m")
    publish_endpoints(output, reference, "test", "working.parquet", {}, working=True)
    assert len(pd.read_parquet(output / "working.parquet")) == 2
    accepted = audit(output, reference, workers=2)
    assert accepted["state"] == "passed"
    assert accepted["accepted_replacements"] == 1
    sealed = seal_bars(output, reference, accepted)
    fallback = pd.read_parquet(sealed / "bars/source=fallback_5m/published_fallback/data.parquet")
    assert fallback["instrument_id"].tolist() == ["sz.000001"] * 2


def test_rebase_keeps_raw_trades_and_applies_corrected_identity_and_price_scale():
    old, new = "sh.600849", "sh.601607"
    day = pd.Timestamp("2009-01-05")
    marks = pd.to_datetime([f"{day.date()} 14:55", f"{day.date()} 15:00"])
    bars = pd.DataFrame({"instrument_id": [old, old, new, new], "trade_date": day,
                         "timestamp": marks.tolist() * 2, "security_id": new, "anchor_date": day,
                         "qfq_multiplier": 0.5, "qfq_segment_start_session": 1,
                         "shares": 100, "amount": 1000.0, "complete_grid": True,
                         "quote_valid": True, "trades_valid": True})
    for field in ("open", "high", "low", "close"):
        bars[field], bars[f"qfq_{field}"] = 10.0, 5.0
    endpoints = pd.DataFrame({"instrument_id": [old, new], "trade_date": day,
                              "share_relative_error": 0.0, "amount_relative_error": 0.0})
    quotes = pd.DataFrame({"instrument_id": [old], "trade_date": [day], "security_id": old,
                           "anchor_date": day, "qfq_multiplier": 0.6, "qfq_segment_start_session": 2})

    aligned, corrected = rebase(bars, endpoints, quotes, [old, new], sparse=False)
    assert aligned["instrument_id"].tolist() == [old, old]
    assert aligned["security_id"].tolist() == [old, old]
    assert aligned["shares"].tolist() == [100, 100]
    assert aligned["amount"].tolist() == [1000.0, 1000.0]
    assert aligned["qfq_close"].tolist() == [6.0, 6.0]
    assert corrected.loc[0, ["preclose1455", "tail_vwap"]].tolist() == [6.0, 6.0]
    assert rebase(bars, endpoints, quotes.iloc[:0], [old, new], sparse=False)[1].empty


def test_sealing_copies_verified_bytes_if_the_filesystem_rejects_hardlinks(tmp_path, monkeypatch):
    source = tmp_path / "working.parquet"
    source.write_bytes(b"verified snapshot")
    destination = tmp_path / "sealed.parquet"

    def no_hardlinks(*args):
        raise OSError(errno.EPERM, "hardlinks disabled")

    monkeypatch.setattr("audit_intraday_5m.os.link", no_hardlinks)
    pin_sealed_file(source, destination, sha256_file(source))
    assert destination.read_bytes() == source.read_bytes()
    assert not destination.is_symlink()


def test_freeze_requires_aligned_snapshots_and_pins_bars_and_training_data(tmp_path):
    minute, daily, output = (tmp_path / name for name in ("minute", "daily", "frozen"))
    row = pd.DataFrame({"instrument_id": ["sh.600000"], "trade_date": [pd.Timestamp("2006-01-04")]})
    files = {"backlog_sha256": "acceptance_backlog.parquet",
             "accepted_daily_total_differences_sha256": "accepted_daily_total_differences.parquet",
             "accepted_replacements_sha256": "accepted_replacements.parquet"}
    for path in ("accepted_endpoints.parquet", "bars/part.parquet", *files.values()):
        save_parquet(minute / path, row)
    save_json(minute / "acceptance.json",
              {"state": "open", "snapshot_sha256": "verified", "expected_stock_days": 2, "accepted_stock_days": 1,
               "missing_stock_days": 1, "invalid_stock_days": 0, "shard_errors": [], "unexpected_stock_days": 0,
               **{key: sha256_file(minute / value) for key, value in files.items()}})
    quotes = sha256_file(minute / "accepted_endpoints.parquet")
    bars = sha256_file(minute / "bars/part.parquet")
    save_json(minute / "accepted_endpoints.json",
              {"sha256": quotes, "acceptance_snapshot_sha256": "verified", "accepted_stock_days": 1,
               "full_grid_stock_days": 1, "bar_partitions": {"0": {"path": "bars/part.parquet", "sha256": bars}}})
    relative = "daily/year=2006/data.parquet"
    save_parquet(daily / relative, row)
    panel = {"upstream": {"minute_acceptance": "older", "minute_endpoints": quotes}, "observed_trades": 2,
             "start_date": "2006-01-04", "end_date": "2006-01-04", "factor_columns": ["size"], "rows": 1,
             "partitions": {relative: {"sha256": sha256_file(daily / relative)}},
             "non_null": dict.fromkeys(("close1d", "close5d", "vwap1d", "vwap5d"), 0)}
    save_json(daily / "manifest.json", panel)
    with pytest.raises(ValueError, match="same checked snapshot"):
        freeze(minute, daily, output, workers=2)
    assert not (output / "manifest.json").exists()

    panel["upstream"]["minute_acceptance"] = "verified"
    save_json(daily / "manifest.json", panel)
    released = freeze(minute, daily, output, workers=2)
    assert released["state"] == "frozen" and released["coverage_state"] == "partial"
    frozen_bar = output / f"five_minute/bars/{bars[:2]}/{bars}.parquet"
    save_parquet(minute / "bars/part.parquet", row.assign(instrument_id="sh.600001"))
    assert not frozen_bar.is_symlink()
    assert sha256_file(frozen_bar) == bars
    assert pd.read_parquet(output / "daily_panel" / relative).equals(row)
