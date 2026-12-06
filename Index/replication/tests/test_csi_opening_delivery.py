from hashlib import md5, sha256
import json

import pandas as pd
import pytest

from index_build.csi_opening_delivery import decode_opening_workbook, read_deliveries
from index_build.governance import AdmissionError


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def delivery(tmp_path, monkeypatch):
    from index_build import csi_opening_delivery as csi

    index_code, day = "000852", "2024-06-17"
    columns = [csi.FIELDS, (day, index_code, "600000", "Shanghai", "10.50", "900", "90.000"),
               (day, index_code, "000001", "Shenzhen", "4.00", "100", "10.000")]

    class Sheet:
        nrows = len(columns)

        def row_values(self, i):
            return list(columns[i])

        def col_values(self, j, start):
            return [row[j] for row in columns[start:]]

        def sheet_by_name(self, name):
            assert name == "Index Constituents Data"
            return self

    monkeypatch.setitem(csi.BASKET_SIZES, index_code, 2)
    monkeypatch.setattr(csi.xlrd, "open_workbook", lambda **_: Sheet())
    workbook = tmp_path / "000852weightnextday20240614.xls"
    workbook.write_bytes(b"source workbook fixture")
    flag = workbook.with_suffix(".flg")
    flag.write_text(f"{workbook.name}|{workbook.stat().st_size}|20240614|160823|3|"
                    f"{md5(workbook.read_bytes(), usedforsecurity=False).hexdigest()}|\n")
    evidence = tmp_path / "sftp-receipt.txt"
    evidence.write_text("fixture for original download receipt, not the flag")
    member_proof = tmp_path / "effective-list-original.txt"
    member_proof.write_text("independent original membership evidence fixture")
    members = tmp_path / "members.csv"
    pd.DataFrame({"index_code": index_code, "effective_date": day,
                  "instrument_id": ["sh.600000", "sz.000001"]}).to_csv(members, index=False)
    timing = tmp_path / "timing.json"
    log = {"index_code": index_code, "effective_date": day, "workbook_sha256": checksum(workbook),
           "flag_sha256": checksum(flag), "first_observed_at": "2024-06-14T18:00:00+08:00",
           "membership_observed_at": "2024-06-14T19:00:00+08:00"}
    for key, path in (("delivery_evidence", evidence), ("membership", members), ("membership_evidence", member_proof)):
        log[key], log[f"{key}_sha256"] = path.name, checksum(path)
    manifest = {"effective_date": day, "workbook": workbook.name, "workbook_sha256": checksum(workbook),
                "flag": flag.name, "flag_sha256": checksum(flag), "receipt": timing.name}

    def write_receipt():
        timing.write_text(json.dumps(log))
        pd.DataFrame([{**manifest, "receipt_sha256": checksum(timing)}]).to_csv(tmp_path / "deliveries.csv", index=False)

    write_receipt()
    return day, workbook, flag, pd.Index(["2024-06-14", "2024-06-17"]), log, write_receipt


def test_native_empty_or_wrong_file_flag_rejected(delivery):
    day, book, flag, sessions, _, _ = delivery
    weights, generated = decode_opening_workbook(book.name, book.read_bytes(), flag.read_bytes(), "000852", day, sessions)
    assert generated.isoformat() == "2024-06-14T16:08:23+08:00"
    assert weights.benchmark_weight.tolist() == [.9, .1]
    with pytest.raises(AdmissionError, match="checksum"):
        decode_opening_workbook(book.name, b"X" * book.stat().st_size, flag.read_bytes(), "000852", day, sessions)


def test_generation_clock_cannot_substitute_for_actual_receipt(tmp_path, delivery):
    day, _, _, sessions, log, update = delivery
    assert set(read_deliveries(tmp_path, sessions)) == {day}
    log["first_observed_at"] = "2024-06-17T09:15:00+08:00"
    update()
    with pytest.raises(AdmissionError, match="available by the cutoff"):
        read_deliveries(tmp_path, sessions)


def test_native_membership_must_match_independent_effective_list(tmp_path, delivery):
    day, _, _, sessions, log, update = delivery
    members = tmp_path / "members.csv"
    data = pd.read_csv(members, dtype=str)
    data["instrument_id"] = ["sh.600000", "sz.000002"]
    data.to_csv(members, index=False)
    log["membership_sha256"] = checksum(members)
    update()
    with pytest.raises(AdmissionError, match="Independent effective membership"):
        read_deliveries(tmp_path, sessions)


def test_reopened_month_uses_the_effective_basket_on_each_documented_change(monkeypatch, tmp_path):
    from pathlib import Path
    import sys

    script_dir = Path(__file__).resolve().parents[2] / "enhancement/scripts"
    monkeypatch.syspath_prepend(str(script_dir))
    import repair_csi1000_readiness as repair
    from index_build.governance import READINESS_FLAGS

    session = pd.Index(["2024-05-31", "2024-06-03", "2024-06-14", "2024-06-17",
                        "2024-06-28", "2024-07-01"])
    calendar = pd.DataFrame([
        {"index_code": "000852", "signal_date": "2024-05-31", "execution_date": "2024-06-03",
         **dict.fromkeys(READINESS_FLAGS, False), "unresolved_price_rows": 1},
        {"index_code": "000852", "signal_date": "2024-06-28", "execution_date": "2024-07-01",
         **dict.fromkeys(READINESS_FLAGS, False), "unresolved_price_rows": 1},
    ])
    close_snapshots = {"2024-06-28": {"incoming"}}
    effective = pd.DataFrame({"effective_date": ["2024-06-17"]})
    native = {"2024-06-03": pd.DataFrame({"instrument_id": ["old"]})}
    checked, rows = repair.audit_native_windows(calendar, native, effective, close_snapshots, session,
                                               "2024-07-01", None, None)
    assert rows[0]["missing_change_deliveries"] == ["2024-06-17"]
    assert checked.at[0, "weight_publication_before_execution_verified"]
    assert not checked.at[0, "price_checks_passed"]

    def prices(_, __, owned, weight_as_of):
        assert owned["2024-06-14"] == {"old"}
        assert owned["2024-06-17"] == {"incoming"}
        assert weight_as_of == "2024-05-31"
        return pd.DataFrame(), 10

    monkeypatch.setattr(repair, "verify_window_prices", prices)
    native["2024-06-17"] = pd.DataFrame({"instrument_id": ["incoming"]})
    checked, rows = repair.audit_native_windows(calendar, native, effective, close_snapshots, session,
                                               "2024-07-01", None, None)
    assert rows[0]["unresolved_price_rows"] == 0
    assert checked.at[0, "price_checks_passed"]
    from index_build.governance import audit_archive
    ledger_file = tmp_path / "readiness.csv"
    checked.to_csv(ledger_file, index=False)
    assert audit_archive(ledger_file)["indices"][0]["eligible"] == 1


def test_weekly_binding_uses_new_members_and_issuer_weights(monkeypatch):
    from pathlib import Path
    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "enhancement/scripts"))
    import bind_opening_roster as binding

    monkeypatch.setattr(binding, "loadings", lambda stocks, names: stocks[["size"]].to_numpy())
    risk_ids = [f"stock_{i:04d}" for i in range(1001)]
    symbols = [f"ticker_{i:04d}" for i in range(1001)]
    risk = pd.DataFrame({"security_id": risk_ids, "size": np.arange(1001),
                         "exposure_date": "2024-06-14"}, index=symbols)
    local_close = pd.Series(.001, index=risk_ids[:-1])
    closing_lot = np.full(1000, .0005)
    closing_lot[-1] = .5005
    authorized = pd.Series(closing_lot, index=risk_ids[1:])
    admitted = pd.Series(closing_lot, index=symbols[1:])
    result = binding.bind_dated_basket("2024-06-17", admitted, authorized, local_close, risk, np.ones(1001),
                                       ["size"], "2024-06-14")
    assert result.set_index("security_id").benchmark_weight.equals(authorized)
    assert result.iloc[-1]["size"] == 1000
    with pytest.raises(AdmissionError, match="differs from the admitted weekly basket"):
        binding.bind_dated_basket("2024-06-17", admitted, local_close, local_close, risk, np.ones(1001),
                                  ["size"], "2024-06-14")


def test_issuer_next_opening_file_itself_establishes_membership(tmp_path, delivery):
    day, _, _, sessions, log, update = delivery
    for key in list(log):
        if key.startswith("membership"):
            del log[key]
    update()
    result = read_deliveries(tmp_path, sessions)[day]
    assert result.instrument_id.tolist() == ["sh.600000", "sz.000001"]
    assert result.benchmark_weight.tolist() == [.9, .1]
    del log["delivery_evidence"]
    update()
    with pytest.raises(AdmissionError, match="original delivery evidence"):
        read_deliveries(tmp_path, sessions)
