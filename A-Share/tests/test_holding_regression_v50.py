from datetime import date
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import diagnose_holding_regression_v50 as study
from quant_research.intraday_backtest import load_settings


def account():
    a = study.EvidenceGatedAccount(
        load_settings(), capital=1e6, execution_mode="strict"
    )
    a.positions = {"sz.000001": 100}
    a.prices = {"sz.000001": 10.0}
    a.begin(date(2024, 1, 3))
    return a


def test_unexplained_reference_gap_never_creates_units_or_cash(monkeypatch):
    monkeypatch.setitem(study.CTX, "approved", {})
    a = account()
    a.apply_action("sz.000001", 5.0)
    assert a.positions["sz.000001"] == 100 and a.cash == 1e6 and not a.actions


def test_evidence_approved_proxy_preserves_value(monkeypatch):
    monkeypatch.setitem(study.CTX, "approved", {date(2024, 1, 3): {"sz.000001"}})
    a = account()
    a.apply_action("sz.000001", 5.0)
    assert a.positions["sz.000001"] == 200 and a.cash == 1e6 and len(a.actions) == 1


def test_reused_worker_does_not_leak_no_buffer_policy_into_next_case(monkeypatch):
    monkeypatch.setitem(study.old.CFG, "variants", dict(study.old.CFG["variants"]))
    monkeypatch.setattr(study.old, "CONTEXT", dict(study.old.CONTEXT))
    monkeypatch.setattr(study.old, "DirectionAccount", study.old.DirectionAccount)
    monkeypatch.setitem(study.CTX, "rankings", {"new": {}})
    monkeypatch.setattr(study.old, "choose", study.BASE_CHOOSE)
    monkeypatch.setattr(
        study.old,
        "simulate",
        lambda task: study.old.choose(["A", "B", "C", "D"], ["C"], count=2, keep=4),
    )
    assert study.one(("ridge", "new_forecast_top200")) == ["A", "B"]
    assert study.one(("ridge", "new_forecast_buffer400")) == ["C", "A"]
