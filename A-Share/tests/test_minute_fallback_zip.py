from pathlib import Path

import pandas as pd
import pytest


def test_rounded_lot_recovery_requires_an_exact_quantity_within_one_lot(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_minute_fallback_5m import restore_odd_lots

    bars = pd.DataFrame({"open": [5.0, 5.0, 5.0], "high": [5.0, 6.0, 5.0], "low": [5.0, 5.0, 5.0],
                         "close": [5.0, 5.0, 5.0], "shares": [100, 100, 100], "amount": [615.0, 615.0, 1000.0]})

    assert restore_odd_lots(bars).tolist() == [100, 100, 100]
    assert restore_odd_lots(bars, rounded=True).tolist() == [123, 100, 100]


def test_early_local_recovery_keeps_real_bars_when_daily_close_differs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_minute_fallback_5m import reconcile_bars

    day = pd.Timestamp("2006-01-04")
    keys = {"instrument_id": "sh.600250", "trade_date": day}
    reference = pd.DataFrame([{**keys, "security_id": "sh.600250", "anchor_date": day,
                               "qfq_segment_start_session": 1, "qfq_multiplier": 0.8,
                               "close": 3.31, "volume": 300, "amount": 1000.0}])
    bars = pd.DataFrame([{**keys, "timestamp": day + pd.Timedelta(minutes=minute), "open": price,
                          "high": price, "low": price, "close": price, "shares": 100, "amount": price * 100}
                         for minute, price in [(895, 3.31), (900, 3.34)]])
    assert reconcile_bars(bars, reference, 5, sparse=False)[1].empty
    adjusted, audit, _ = reconcile_bars(bars, reference, 5, sparse=False,
                                        allow_daily_difference=True, require_daily_close=False)
    assert adjusted["qfq_close"].tolist() == pytest.approx([2.648, 2.672])
    assert audit["tail_vwap"].item() == pytest.approx(2.66)


@pytest.mark.parametrize("year_column", [False, True])
def test_zip_bars_keep_the_timestamp_when_a_year_column_is_present(monkeypatch, year_column):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_minute_fallback_zip import normalized_csv

    date = pd.Timestamp("2022-01-05")
    reference = pd.DataFrame([{"instrument_id": "bj.920010", "trade_date": date, "security_id": "bj.920010",
                               "anchor_date": date, "qfq_segment_start_session": 1, "qfq_multiplier": 0.75,
                               "close": 11.0, "volume": 200, "amount": 2200.0}])
    header = "股票代码,k线结束时间,开盘价,收盘价,最高价,最低价,成交量,成交额"
    record = "bj920010,2022-01-05 15:00:00,11.0,11.0,11.0,11.0,2,2200.0"
    if year_column:
        header += ",年份"
        record += ",2022"
    bars, audit, candidates, volume_multiplier = normalized_csv(
        f"{header}\n{record}\n".encode("gb18030"), reference)

    assert candidates == len(audit) == len(bars) == 1
    assert volume_multiplier == 100
    assert bars.iloc[0]["timestamp"] == date + pd.Timedelta(hours=15)
    assert bars.iloc[0]["qfq_close"] == 8.25


def test_zip_historical_code_requires_the_correct_archive_member(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_minute_fallback_zip import normalized_csv

    date = pd.Timestamp("2024-01-02")
    reference = pd.DataFrame([{"instrument_id": "bj.920010", "trade_date": date, "security_id": "bj.920010",
                               "anchor_date": date, "qfq_segment_start_session": 1, "qfq_multiplier": 0.75,
                               "close": 11.0, "volume": 50, "amount": 550.0}])
    row = b"bj831010,2024-01-02 15:00:00,11.0,11.0,11.0,11.0,0,550.0,2024\r\n"
    bars, audit, _, _ = normalized_csv(row, reference, "bj.831010")
    assert bars["instrument_id"].tolist() == audit["instrument_id"].tolist() == ["bj.920010"]
    assert bars["shares"].tolist() == [50]
    with pytest.raises(ValueError, match="verified historical"):
        normalized_csv(row, reference, "bj.831011")
