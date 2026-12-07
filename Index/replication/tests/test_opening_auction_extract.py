from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def test_normalized_symbols_and_bad_records_do_not_certify_partial_volume(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "enhancement/scripts"))
    from build_opening_auction import matches

    records = [
        ("000001.sz", 20240108, 92500000, 1, "0", 100000., 100.),
        ("000002.SZ", 20240108, 92500000, 2, "F", 100000., 100.),
        ("000002.SZ", 20240108, 92500001, None, "F", 100000., 200.),
        ("600000.SH", 20240108, 92500000, 3, "F", 100000., 100.),
        ("600000.SH", 20240108, 92500001, 4, None, 100000., 200.),
    ]
    table = pd.DataFrame(records, columns=["wind_code", "date", "time", "trade_id", "trade_code", "price", "volume"])
    tape = tmp_path / "tape.parquet"
    pq.write_table(pa.Table.from_pandas(table), tape)
    daily = pd.DataFrame({"security_id": ["id1", "id2", "id3"],
                          "instrument_id": ["sz.000001", "sz.000002", "sh.600000"],
                          "open": [10., 10., 10.], "volume": [1000., 1000., 1000.]})
    result, stats = matches(tape, "2024-01-08", daily)
    assert result.security_id.tolist() == ["id1"]
    assert result.auction_volume_shares.tolist() == [100]
    assert stats["unknown_execution_code_securities"] == 1
    assert stats["invalid_execution_record_securities"] == 1


def test_nullable_large_trade_identifiers_keep_exact_integer_identity(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "enhancement/scripts"))
    from build_opening_auction import matches

    table = pa.table({"wind_code": ["000001.SZ", "000001.SZ", "000002.SZ"],
                      "date": [20240108] * 3, "time": [92500000] * 3,
                      "trade_id": pa.array([2**53, 2**53 + 1, None], type=pa.uint64()),
                      "trade_code": ["F"] * 3, "price": [100000.] * 3, "volume": [100., 200., 100.]})
    tape = tmp_path / "tape.parquet"
    pq.write_table(table, tape)
    daily = pd.DataFrame({"security_id": ["a", "b"], "instrument_id": ["sz.000001", "sz.000002"],
                          "open": [10., 10.], "volume": [1000., 1000.]})
    result, stats = matches(tape, "2024-01-08", daily)
    assert result.security_id.tolist() == ["a"]
    assert result.auction_volume_shares.tolist() == [300]
    assert stats["invalid_execution_record_securities"] == 1
