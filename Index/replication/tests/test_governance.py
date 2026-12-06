from hashlib import sha256
import json

import pandas as pd
import pytest

from index_build.governance import (
    AdmissionError,
    INPUT_KINDS,
    READINESS_FLAGS,
    assert_basket,
    assert_decision_inputs,
    assert_marks,
    audit_archive,
    require_archive_coverage,
    reserve_frozen_window,
    seal_attempt,
    training_mask,
)
from index_build.order_plan import Position, Quote, admit_bundle, plan_orders


DIGEST = "a" * 64


def test_archive_recomputes_gate_and_fails_closed(tmp_path):
    ledger = tmp_path / "archive.csv"
    row = {"index_code": "000852", "signal_date": "2026-10-30", "execution_date": "2026-11-02",
           **dict.fromkeys(READINESS_FLAGS, True), "ready": True}
    row["weight_publication_before_execution_verified"] = False
    pd.DataFrame([row]).to_csv(ledger, index=False)
    result = audit_archive(ledger)["indices"][0]
    assert result["eligible"] == 0
    assert result["weights_complete"] == 1
    row["weight_publication_before_execution_verified"] = "unknown"
    pd.DataFrame([row]).to_csv(ledger, index=False)
    with pytest.raises(AdmissionError, match="evidence flags"):
        audit_archive(ledger)


def test_scoped_archive_uses_exchange_month_anchors_and_ignores_later_windows(tmp_path):
    calendar = tmp_path / "calendar.csv"
    pd.DataFrame({"trade_date": ["2023-12-29", "2024-01-02", "2024-01-31",
                                "2024-02-01", "2024-02-29", "2024-03-01"]}).to_csv(calendar, index=False)
    ledger = tmp_path / "archive.csv"
    rows = pd.DataFrame([
        {"index_code": "000852", "signal_date": "2023-12-29", "execution_date": "2024-01-02",
         **dict.fromkeys(READINESS_FLAGS, True)},
        {"index_code": "000852", "signal_date": "2024-01-31", "execution_date": "2024-02-01",
         **dict.fromkeys(READINESS_FLAGS, False)},
    ])
    rows.to_csv(ledger, index=False)
    require_archive_coverage(ledger, "000852", "2024-01-02", "2024-01-31", calendar_path=calendar)
    with pytest.raises(AdmissionError, match="published_pre_order=1"):
        require_archive_coverage(ledger, "000852", "2024-01-02", "2024-02-29", calendar_path=calendar)
    rows.iloc[:1].to_csv(ledger, index=False)
    with pytest.raises(AdmissionError, match="Incomplete month-end calendar"):
        require_archive_coverage(ledger, "000852", "2024-01-02", "2024-02-29", calendar_path=calendar)


def test_bitemporal_gate_uses_the_actual_order_and_receipt_cutoffs():
    rows = pd.DataFrame([{
        "kind": name, "event_at": "2026-12-04T09:30:00+08:00" if name in {"weights", "membership"} else "2026-12-03T15:00:00+08:00",
        "first_seen_at": "2026-12-03T16:00:00+08:00", "source_sha256": DIGEST,
        "valid_until": "2026-12-05T09:30:00+08:00",
    } for name in sorted(INPUT_KINDS)])
    order, cutoff = "2026-12-04T01:30:00Z", "2026-12-04T01:15:00Z"
    assert_decision_inputs(rows, order, cutoff)
    corrected = rows.copy()
    corrected.loc[corrected.kind.eq("features"), "first_seen_at"] = cutoff
    with pytest.raises(AdmissionError, match="after the cutoff"):
        assert_decision_inputs(corrected, order, cutoff)
    corrected = rows.copy()
    corrected.loc[corrected.kind.eq("membership"), "event_at"] = "2026-12-04T09:31:00+08:00"
    with pytest.raises(AdmissionError, match="not valid"):
        assert_decision_inputs(corrected, order, cutoff)


def test_todays_survivors_cannot_replace_historical_members():
    weights = pd.DataFrame({"security_id": ["active", "delisting"], "weight": [.7, .3]})
    assert_basket(weights, pd.Series(["delisting", "active"]))
    with pytest.raises(AdmissionError, match="contemporaneous membership"):
        assert_basket(weights, pd.Series(["active", "present_day_new_listing"]))


def test_held_exits_need_a_documented_value():
    held = pd.Series([100, 200], index=["live", "delisting"])
    values = pd.DataFrame({"security_id": ["live", "delisting"], "status": ["quoted", "delisting_cash"],
                           "marked_fen": [1300, 0], "known_at": ["2026-12-03T07:00:00Z"] * 2,
                           "source_sha256": [DIGEST] * 2})
    assert_marks(held, values, "2026-12-03T07:00:00Z")
    with pytest.raises(AdmissionError, match="retained position"):
        assert_marks(held, values.iloc[:1], "2026-12-03T07:00:00Z")


def test_purge_follows_both_label_maturity_and_availability():
    calendar = pd.bdate_range("2024-01-01", periods=7)
    labels = pd.DataFrame({"signal_date": ["2024-01-01"] * 4,
                           "label_end": ["2024-01-02", "2024-01-03", "2024-01-05", "2024-01-02"],
                           "label_available_date": ["2024-01-03", "2024-01-04", "2024-01-05", None]})
    assert training_mask(labels, "2024-01-05", calendar, embargo=1).tolist() == [True, False, False, False]


def test_lock_rejects_retries_overlap_and_unadmitted_evidence(tmp_path):
    db = tmp_path / "holdout.sqlite"
    terms = {"stream": "000852", "protocol_sha256": DIGEST, "frozen_at": "2020-01-01T00:00:00Z",
             "archive_ready": True}
    seal_attempt(db, first="2021-01-01", last="2021-12-31", **terms)
    with pytest.raises(AdmissionError, match="already been reserved"):
        seal_attempt(db, first="2021-11-01", last="2022-03-01", **{**terms, "protocol_sha256": "b" * 64})
    with pytest.raises(AdmissionError, match="ready ledger"):
        seal_attempt(db, first="2022-01-01", last="2022-12-31", **{**terms, "archive_ready": False})


def test_frozen_protocol_is_bound_to_its_bytes_and_verified_scope(tmp_path):
    readiness = tmp_path / "readiness.csv"
    pd.DataFrame([{"index_code": "000852", "signal_date": "2020-12-31", "execution_date": "2021-01-04",
                   **dict.fromkeys(READINESS_FLAGS, True)}]).to_csv(readiness, index=False)
    protocol = tmp_path / "protocol.json"
    spec = {"index_code": "000852", "first": "2021-01-04", "last": "2021-01-04",
            "scheduled_rebalances": ["2021-01-04"],
            "last_previously_seen": "2020-12-31", "frozen_at": "2020-12-30T01:00:00Z"}
    payload = json.dumps(spec).encode()
    protocol.write_bytes(payload)
    with pytest.raises(AdmissionError, match="preregistered"):
        reserve_frozen_window(protocol, DIGEST, readiness, tmp_path / "attempts.sqlite")
    reserve_frozen_window(protocol, sha256(payload).hexdigest(), readiness, tmp_path / "attempts.sqlite")


def test_order_plan_respects_cash_and_retains_blocked_or_unsellable_inventory():
    quote = Quote(1000, "2026-12-03T01:00:00Z", 100, 100, 900, True, True)
    orders = plan_orders({"B": .8}, {"A": Position(500, 100)}, {"A": quote, "B": quote},
                         nav_fen=1_000_000, cash_fen=100_100, cutoff="2026-12-03T01:10:00Z", fee_bp=10)
    assert [(order.security_id, order.planned_shares) for order in orders] == [("A", -100), ("B", 100)]
    assert orders[0].limits == ("sellable_inventory",)
    assert orders[1].reserved_fen == 100_100
    assert "confirmed_cash" in orders[1].limits
    with pytest.raises(AdmissionError, match="market data for A"):
        plan_orders({}, {"A": Position(500, 500)}, {}, nav_fen=1_000_000, cash_fen=0,
                    cutoff="2026-12-03T01:10:00Z", fee_bp=0)


def test_adapter_admits_point_in_time_book_before_forming_orders(tmp_path):
    order, cutoff = "2024-03-05T01:30:00Z", "2024-03-05T01:20:00Z"
    quote = {"price_fen": 1000, "first_seen_at": "2024-03-05T01:10:00Z", "buy_lot": 100,
             "sell_lot": 100, "max_order_shares": 300, "can_buy": True, "can_sell": True}
    raw = {"weights": [{"security_id": "current", "weight": 1.}], "membership": ["current"],
           "liquidity": {"current": quote, "removed": quote}, "features": {}, "risk": {}}
    evidence = []
    for kind, values in raw.items():
        file = tmp_path / f"{kind}.json"
        content = json.dumps(values).encode()
        file.write_bytes(content)
        evidence.append({"kind": kind, "event_at": "2024-03-04T07:00:00Z",
                         "first_seen_at": "2024-03-05T01:11:00Z", "valid_until": "2024-03-06T07:00:00Z",
                         "source_file": file.name, "source_sha256": sha256(content).hexdigest()})
    bundle = {"order_at": order, "cutoff": cutoff, "evidence": evidence,
              "target_weights": {"current": .6},
              "holdings": {"removed": {"shares": 300, "sellable": 0}}, "nav_fen": 800_000,
              "cash_fen": 200_000, "fee_bp": 10}
    orders = admit_bundle(bundle, tmp_path)
    assert [(o.security_id, o.planned_shares) for o in orders] == [("current", 100), ("removed", 0)]
    membership = tmp_path / "membership.json"
    original = membership.read_bytes()
    membership.write_text('["current", "wrong"]')
    with pytest.raises(AdmissionError, match="checksum mismatch for membership"):
        admit_bundle(bundle, tmp_path)
    membership.write_bytes(original)
    evidence[0]["first_seen_at"] = "2024-03-05T01:29:00Z"
    with pytest.raises(AdmissionError, match="after the cutoff"):
        admit_bundle(bundle, tmp_path)
