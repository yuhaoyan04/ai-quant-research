import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_research_quote_release as release


@pytest.fixture
def receipts(tmp_path, monkeypatch):
    panel, audit, public = tmp_path / "panel", tmp_path / "audit.json", tmp_path / "release"
    panel.mkdir()
    stage = release.read_json(release.STAGE)
    stage.pop("research_quote_release", None)
    stage_fixture = tmp_path / "stage.json"
    release.write_json(stage_fixture, stage)
    monkeypatch.setattr(release, "STAGE", stage_fixture)
    yearly_inventory = panel / "yearly.csv"
    yearly_inventory.write_text("year,rows\n")
    sources = {"Index/enhancement/data/a.parquet": "a" * 64}
    quality, reserve, *_ = release.frozen_qa()
    years = release.HISTORICAL_YEARS + release.ISOLATED_YEARS
    panel_rows, audit_rows = [], []
    for year in years:
        part = panel / f"year={year}/data.parquet"
        part.parent.mkdir()
        part.write_text(str(year))
        rows = {2024: quality["history_rows"] - 18, **{
            row["year"]: row["candidate_rows"] for row in reserve["years"]
        }}.get(year, 1)
        dates = [f"{year}-01-04", f"{year}-12-30"]
        stats = {
            "rows": rows,
            "observed_trade_rows": rows,
            "eligible_rows": rows,
            "disputed_rows": int(year == 2007),
            "disputed_carry_rows": 2 if year == 2007 else 0,
            "invalid_trade_ohlc": 0,
            "invalid_trade_size": 0,
            "invalid_trade_reference": 0,
            "first_row_invalid_trade_reference": 0,
            "active_without_observed_trade": 0,
            "missing_mark_rows": 0,
            "missing_st_rows": 0,
        }
        panel_rows.append(dict(
            year=year, sha256=release.digest(part), sessions=1,
            first_date=dates[0], last_date=dates[1], **stats,
        ))
        audit_rows.append(dict(
            year=year, sha256=release.digest(part), sessions=1,
            first_session=dates[0], last_session=dates[1],
            execution_eligible_rows=rows, valuation_mark_rows=rows,
            disputed_or_related_halt_rows=3 if year == 2007 else 0, **stats,
        ))
    panel_manifest = panel / "manifest.json"
    release.write_json(panel_manifest, {
        "protocol": "retrospective_quote_panel_v1",
        "sources": {"a.parquet": "a" * 64},
        "builder_sha256": release.digest(release.ENHANCEMENT / "scripts/build_retrospective_price_panel.py"),
        "input_columns": sorted(release.MARKET_COLUMNS),
        "output_columns": sorted(release.MARKET_COLUMNS | release.TREATMENT_COLUMNS),
        "computed_returns": False,
        "reserved_strategy_test_open": False,
        "years": panel_rows,
        "yearly_sha256": release.digest(yearly_inventory),
        "totals": {key: sum(row[key] for row in panel_rows) for key in stats},
    })
    release.write_json(audit, {
        "protocol": "independent_retrospective_price_panel_audit_v1",
        "overall_passed": True,
        "panel_manifest_sha256": release.digest(panel_manifest),
        "source_code_sha256": release.digest(release.ENHANCEMENT / "scripts/audit_retrospective_price_panel.py"),
        "verified_input_sha256": sources,
        "checks": dict.fromkeys(release.AUDIT_CHECKS, True),
        "strategy_test_state": "SEALED",
        "yearly": audit_rows,
        **dict.fromkeys(release.ACTIVITY_COUNTERS, 0),
    })
    monkeypatch.setattr(release, "expected_sources", lambda *_: sources)
    return panel, audit, public


def test_public_release_keeps_physical_and_strategy_gates_closed(receipts):
    panel, audit, public = receipts
    decision = release.write_release(public, panel, audit)
    assert decision == release.verify(public)
    assert decision["research_quote_release_passed"] is True
    assert decision["test_access_authorized"] is False
    assert decision["formal_trading_admission"] is False
    assert decision["complete_global_history_sealed"] is False
    assert decision["strategy_inputs_promoted"] is False
    assert decision["isolated_market_qa_years"] == [2025, 2026]


@pytest.mark.parametrize(("field", "value"), [
    ("panel_manifest_sha256", "b" * 64),
    ("strategy_test_state", "OPEN"),
    ("reserved_stock_or_portfolio_returns_computed", 1),
    ("reserved_factor_or_label_values_decoded", False),
    ("checks", {}),
])
def test_release_rejects_incompatible_audit(receipts, field, value):
    panel, audit, public = receipts
    proof = release.read_json(audit)
    proof[field] = value
    release.write_json(audit, proof)
    with pytest.raises(ValueError, match="Independent audit"):
        release.write_release(public, panel, audit)
    assert not public.exists()


def test_release_rejects_changed_private_partition(receipts):
    panel, audit, public = receipts
    (panel / "year=2025/data.parquet").write_text("changed")
    with pytest.raises(ValueError, match="Private partition changed"):
        release.write_release(public, panel, audit)
    assert not public.exists()


def test_verifier_rejects_pending_item_removed_even_if_manifest_recomputed(receipts):
    panel, audit, public = receipts
    release.write_release(public, panel, audit)
    inventory = public / "pending.json"
    release.write_json(inventory, release.read_json(inventory)[1:])
    manifest = public / "manifest.json"
    metadata = release.read_json(manifest)
    metadata["files"]["pending.json"] = release.digest(inventory)
    release.write_json(manifest, metadata)
    with pytest.raises(ValueError, match="Pending inventory differs"):
        release.verify(public)


def test_active_release_rejects_updated_manifest_in_another_directory(receipts):
    panel, audit, public = receipts
    release.write_release(public, panel, audit)
    stage = release.read_json(release.STAGE)
    stage["research_quote_release"] = {
        "bundle": str(release.DEFAULT_BUNDLE.relative_to(release.INDEX)),
        "manifest_sha256": "c" * 64,
    }
    release.write_json(release.STAGE, stage)
    with pytest.raises(ValueError, match="Active quotation release manifest changed"):
        release.verify(public)
