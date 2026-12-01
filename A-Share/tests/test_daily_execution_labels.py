import json
from math import log

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from quant_research.daily_execution_labels import build, scheduled, tail_prices
from quant_research.experiment_registry import sha256_file


def test_holding_labels_use_fixed_sessions_and_one_adjustment(tmp_path, monkeypatch):
    dates = np.arange(np.datetime64("2026-11-13"), np.datetime64("2026-11-23"))
    sessions = np.array([0, 1, 2, 6, 7])
    prices = pa.table({
        "instrument_id": ["sz.300114", "sz.300114", "sz.302132", "sz.302132", "sz.302132"],
        "security_id": ["sz.300114"] * 5, "session_id": sessions,
        "trade_date": pa.array(dates[sessions], type=pa.date32()),
        "available_date": pa.array(dates[sessions + 1], type=pa.date32()),
        "canonical_security_day": [True] * 5, "observed_trade": [True] * 5,
        "open": [19., 20., 10., 12., 13.], "close": [20., 21., 11., 13., 14.],
        "vwap_est": [19.5, 20.5, 10.75, 12.5, 13.5],
        "qfq_log_scale": [0., 0., log(2), log(2), 0.], "qfq_segment_start_session": [0, 0, 0, 0, 7],
        "trade_status": [1] * 5,
    })
    bars = pd.DataFrame({"instrument_id": ["sz.300114"] * 2 + ["sz.302132"] * 3,
                         "trade_date": [str(dates[1])] * 2 + [str(dates[2])] * 2 + [str(dates[6])],
                         "bar_end": ["145500000", "150000000", "145500000", "150000000", "145500000"],
                         "shares": [100, 300, 200, 100, 100], "amount": [2000, 6300, 2100, 1100, 1300]})
    path = tmp_path / "bars.parquet"
    bars.to_parquet(path)
    auction = pd.DataFrame({"instrument_id": ["sz.300114", "sz.302132", "sz.302132"],
                            "trade_date": dates[[1, 2, 6]], "auction": [21., 11., 13.]})
    result = scheduled(prices, dates, {"tail_vwap": tail_prices(path), "auction": auction}, daily_fallbacks=True).to_pylist()

    assert result[0]["open1d"] == pytest.approx(0.)
    assert result[0]["open5d"] == pytest.approx(12 * 2 / 20 - 1)
    assert result[0]["close1d"] == pytest.approx(11 * 2 / 21 - 1)
    assert result[0]["signal_close1d"] == pytest.approx(21 / 20 - 1)
    assert result[0]["auction5d"] == pytest.approx(13 * 2 / 21 - 1)
    assert result[0]["tail_vwap1d"] == pytest.approx((3200 / 300) * 2 / (8300 / 400) - 1)
    assert result[0]["tail_vwap5d"] is None
    assert result[0]["open_to_close1d"] == pytest.approx(11 * 2 / 20 - 1)
    assert result[0]["open_to_close5d"] == pytest.approx(13 * 2 / 20 - 1)
    assert result[0]["daily_vwap1d"] == pytest.approx(10.75 * 2 / 20.5 - 1)
    assert result[0]["daily_vwap5d"] == pytest.approx(12.5 * 2 / 20.5 - 1)
    assert [result[0][key].isoformat() for key in ("entry_date", "exit1d_date", "exit5d_date",
                                                   "label1d_known_date", "label5d_known_date")] == [
        str(dates[index]) for index in (1, 2, 6, 3, 7)
    ]
    assert not result[1]["exit1d_bar_observed"] and result[1]["open1d"] is None
    assert result[1]["exit5d_bar_observed"] and result[1]["close5d"] is None

    already_adjusted = auction.rename(columns={"auction": "preclose1455"}).copy()
    already_adjusted["preclose1455"] /= np.array([2., 1., 1.])
    minute = scheduled(prices, dates, {"auction": None, "preclose1455": already_adjusted,
                                       "tail_vwap": already_adjusted.rename(columns={"preclose1455": "tail_vwap"})},
                       adjusted_minute=True).to_pylist()
    assert minute[0]["preclose1455_1d"] == pytest.approx(11 / 10.5 - 1)
    assert minute[0]["tail_vwap5d"] == pytest.approx(13 / 10.5 - 1)

    relative = "daily/year=2026/data.parquet"
    qfq = tmp_path / "qfq"
    (qfq / relative).parent.mkdir(parents=True)
    pq.write_table(prices, qfq / relative)
    qfq_manifest = qfq / "manifest.json"
    qfq_manifest.write_text(json.dumps({"partitions": {relative: {"sha256": sha256_file(qfq / relative)}}}))
    calendar = tmp_path / "data/a_share_full/calendar.parquet"
    calendar.parent.mkdir(parents=True)
    pq.write_table(pa.table({"cal_date": dates.astype(str).tolist(), "is_open": ["1"] * len(dates)}), calendar)
    endpoints = tmp_path / "endpoints.parquet"
    already_adjusted.assign(tail_vwap=already_adjusted["preclose1455"]).to_parquet(endpoints, index=False)
    endpoints.with_suffix(".json").write_text(json.dumps({"sha256": sha256_file(endpoints),
        "qfq_manifest_sha256": sha256_file(qfq_manifest), "frequency_minutes": 5}))
    monkeypatch.setattr("quant_research.daily_execution_labels.ROOT", tmp_path)
    stage = tmp_path / "labels"
    receipt = build(stage, qfq, None, None, None, daily_fallbacks=True, minute_endpoints=endpoints)
    assert receipt["factor_manifest_sha256"] is None
    assert receipt["observed_signal_rows"] == len(prices)
    assert pq.ParquetFile(stage / relative).read()["tail_vwap5d"][0].as_py() == pytest.approx(13 / 10.5 - 1)
