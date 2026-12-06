from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parents[2] / "enhancement/scripts"


def test_auction_extract_uses_matches_excludes_cancels_and_continuous(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT_DIR))
    from build_opening_auction import matches

    rows = pd.DataFrame({
        "wind_code": ["000001.SZ"] * 4 + ["600001.SH"],
        "date": 20240102,
        "time": [92500000, 92500120, 92500000, 93000000, 92500000],
        "trade_id": [1, 2, 3, 4, 1],
        "trade_code": ["F", "F", "4", "F", "\0"],
        "price": [100000, 100000, 100000, 101000, 90000],
        "volume": [100., 200., 1000., 9000., 500.],
    })
    tape = tmp_path / "tape.parquet"
    rows.to_parquet(tape, index=False)
    daily = pd.DataFrame({"security_id": ["stableA", "stableB"],
                          "instrument_id": ["sz.000001", "sh.600001"], "open": [10., 9.01],
                          "volume": [10000., 10000.]})
    quotes, report = matches(tape, "2024-01-02", daily)
    assert quotes.security_id.tolist() == ["stableA"]
    assert quotes.auction_volume_shares.tolist() == [300]
    assert report["securities_with_tape_records"] == 2
    assert report["unreconciled_tape_securities"] == 1
