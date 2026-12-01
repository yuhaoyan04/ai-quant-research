import json
from datetime import date

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from quant_research.daily_qfq import VERSION, adjust_partition, rolling_window


def bar(session, close, pre_close, **fields):
    return {
        "instrument_id": "sz.300114", "security_id": "sz.300114", "session_id": session,
        "canonical_security_day": True, "observed_trade": True, "trade_status": 1,
        "open": close, "high": close, "low": close, "close": close, "pre_close": pre_close,
        "return_reference_consistent": True if pre_close is not None else None,
        "return_1d": close / pre_close - 1 if close is not None and pre_close is not None else None,
        **fields,
    }


def test_adjustment_links_across_known_suspension_and_breaks_at_unknown_history():
    state = {}
    first = [bar(99, 10.0, 10.0), bar(100, 10.0, 10.0, observed_trade=False, trade_status=0)]
    second = [
        bar(101, None, None, canonical_security_day=False, observed_trade=False, trade_status=0),
        bar(101, 5.5, 5.0, instrument_id="sz.302132"),
        bar(102, 6.0, None),
        bar(103, 7.0, 6.0, return_reference_consistent=False),
        bar(104, None, None, observed_trade=False),
        bar(105, 8.0, 7.0),
        bar(107, 9.0, 8.0),
    ]
    adjust_partition(pa.Table.from_pylist(first), state)
    result, audit = adjust_partition(pa.Table.from_pylist(second), state)

    assert result["qfq_status"].to_pylist() == [
        "noncanonical", "linked", "missing_reference", "inconsistent_reference", "invalid_trade",
        "invalid_previous_trade", "session_gap",
    ]
    assert result["qfq_segment_start_session"].to_pylist() == [None, 99, 102, 103, None, 105, 107]
    assert result["qfq_history_multiplier"][1].as_py() == 0.5
    assert result["qfq_return_1d"][1].as_py() == pytest.approx(0.1)
    assert audit["resumption_links"] == audit["scaled_links"] == 1


def test_rolling_window_uses_only_bars_available_at_requested_anchor(tmp_path):
    rows = [
        bar(1, 10.0, 10.0, trade_date=date(2024, 12, 30), available_date=date(2024, 12, 31)),
        bar(2, 11.0, 10.0, trade_date=date(2024, 12, 31), available_date=date(2025, 1, 2)),
        bar(3, 6.0, 5.5, trade_date=date(2025, 1, 2), available_date=date(2025, 1, 3)),
        bar(4, 8.0, None, trade_date=date(2025, 1, 3), available_date=date(2025, 1, 6)),
    ]
    state = {}
    files = []
    for year, records in ((2024, rows[:2]), (2025, rows[2:])):
        relative = f"daily/year={year}/data.parquet"
        path = tmp_path / relative
        path.parent.mkdir(parents=True)
        adjusted, _ = adjust_partition(pa.Table.from_pylist(records), state)
        pq.write_table(adjusted, path)
        files.append(relative)
    (tmp_path / "manifest.json").write_text(json.dumps({"version": VERSION, "partitions": files}), encoding="utf-8")

    before = rolling_window("sz.300114", date(2025, 1, 2), root=tmp_path)
    assert before["qfq_close"].tolist() == [10.0, 11.0]
    assert set(before["qfq_anchor_date"]) == {date(2024, 12, 31)}
    after = rolling_window("sz.300114", date(2025, 1, 3), root=tmp_path, lookback=2)
    assert after["qfq_close"].tolist() == pytest.approx([5.5, 6.0])
    assert (after["available_date"] <= date(2025, 1, 3)).all()
    after_break = rolling_window("sz.300114", date(2025, 1, 6), root=tmp_path)
    assert after_break["qfq_close"].tolist() == [8.0]
