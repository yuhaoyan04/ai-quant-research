from math import log

import numpy as np
import pyarrow as pa
import pytest

from quant_research.daily_label_candidates import scheduled_labels


def test_labels_match_calendar_endpoints_and_rebase_prices():
    days = np.array(["2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27",
                     "2026-11-30", "2026-12-01"], dtype="datetime64[D]")
    sessions = [0, 1, 2, 4]
    table = pa.table({
        "instrument_id": ["sz.300114", "sz.302132", "sz.302132", "sz.302132"],
        "security_id": ["sz.300114"] * 4, "session_id": sessions,
        "trade_date": pa.array(days[sessions], type=pa.date32()),
        "available_date": pa.array(days[np.array(sessions) + 1], type=pa.date32()),
        "canonical_security_day": [True] * 4, "observed_trade": [True] * 4,
        "open": [9., 5.5, 6.5, 8.], "close": [10., 6., 7., 9.],
        "qfq_log_scale": [0., log(2), log(2), 0.], "qfq_segment_start_session": [0, 0, 0, 4],
        "trade_status": [1] * 4,
    })
    result = scheduled_labels(table, days).to_pylist()

    assert result[0]["close1d"] == pytest.approx(6 / 5 - 1)
    assert result[0]["open1d"] == pytest.approx(6.5 / 5.5 - 1)
    assert result[0]["close1d_lag1"] == pytest.approx(7 / 6 - 1)
    assert result[0]["intraday_t1"] == pytest.approx(6 / 5.5 - 1)
    assert result[0]["overnight_to_entry"] == pytest.approx(5.5 / 5 - 1)
    assert result[0]["holding_label_known_date"].isoformat() == "2026-11-26"
    assert result[1]["exit_status"] == "missing_bar" and result[1]["open1d"] is None
    assert result[2]["entry_status"] == "missing_bar" and result[2]["close1d"] is None
