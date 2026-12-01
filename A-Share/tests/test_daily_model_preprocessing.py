from datetime import date

import pyarrow as pa

from quant_research.daily_model_preprocessing import MODEL_KEYS, TARGET_DATES, TARGET_HORIZONS, make_splits, mask_targets


def test_target_maturity_uses_each_horizon_and_preserves_signal_keys():
    cutoff = date(2022, 12, 31)
    first = date(2022, 12, 22)
    next_year = date(2023, 1, 3)
    last = date(2023, 1, 31)
    splits = make_splits(first, last, date(2023, 2, 1), date(2022, 12, 23), cutoff)
    assert splits[1].label_cutoff == cutoff and splits[2].start == date(2023, 1, 1)

    labels = pa.table({
        "instrument_id": ["sh.600000"] * 3, "security_id": ["sh.600000"] * 3,
        "trade_date": [first, date(2022, 12, 27), date(2022, 12, 28)],
        "available_date": [date(2022, 12, 23), date(2022, 12, 28), date(2022, 12, 29)],
        "session_id": [1, 4, 5],
        "label1d_known_date": [date(2022, 12, 27), cutoff, None],
        "label5d_known_date": [cutoff, next_year, next_year],
        **{name: [first, first, first] for name in TARGET_DATES if name.startswith(("entry", "exit"))},
        **{name: [0.1, 0.2, None if horizon == 5 else 0.3] for name, horizon in TARGET_HORIZONS.items()},
    })
    targets, purged = mask_targets(labels, splits[1].label_cutoff)
    assert targets.select(MODEL_KEYS).equals(labels.select(MODEL_KEYS))
    assert targets["open1d"].to_pylist() == [0.1, 0.2, None]
    assert targets["open5d"].to_pylist() == [0.1, None, None]
    assert purged["open1d"] == purged["open5d"] == 1
