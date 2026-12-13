import numpy as np
import pandas as pd

from index_research.events import delisting_loss, schedule


def test_temporary_adjustment_uses_next_session_and_keeps_later_snapshot_out_of_event():
    dates = ["2024-08-02", "2024-08-05", "2024-08-06", "2024-08-07", "2024-08-08"]
    snapshots = pd.DataFrame(
        {
            "weight_as_of": [dates[0], dates[0], dates[3], dates[3]],
            "instrument_id": ["a", "b", "a", "c"],
            "normalized_benchmark_weight": [0.7, 0.3, 0.6, 0.4],
        }
    )
    event = pd.DataFrame(
        {
            "effective_date": [dates[3]],
            "notice_close_date": [dates[2]],
            "outgoing": ["b"],
            "incoming": ["c"],
        }
    )
    initial, temporary, archived = schedule(dates, snapshots, {}, event)
    assert initial.members.tolist() == ["a", "b"]
    assert temporary.members.tolist() == ["a", "c"]
    assert (
        temporary.day == dates[3]
        and temporary.prior == dates[2]
        and temporary.close_weights is None
    )
    assert archived.day == dates[4] and archived.close_weights["c"] == 0.4


def test_minimum_price_write_down_applies_to_outgoing_weight():
    holding = pd.Series({"out": 0.02, "other": 0.98})
    prices = pd.Series({"out": 0.2, "other": 10.0})
    loss = delisting_loss(
        holding, prices, {"outgoing": "out", "terminal_price": 0.00001}
    )
    np.testing.assert_allclose(loss, -0.019999)
