"""Pin the final research delivery, including effective minute quality and new results."""
import json
from pathlib import Path
import shutil
from quant_research.ingest import ROOT
from quant_research.research_review import digest, freeze_plan
from fit_rich_factor_study import write_json

P = ROOT / "data/processed/a_share_full_rebuild_v60"


def main():
    active = ROOT / "data/processed/a_share_physical_replays_v61/active_snapshot.json"
    snapshot = Path(json.loads(active.read_text())["path"])
    integrity = json.loads((snapshot / "all_matrix_integrity.json").read_text())
    stale = json.loads((snapshot / "stale_inventory_review.json").read_text())
    fits = json.loads((ROOT / "data/processed/a_share_entitlements_v60/fit_acceptance.json").read_text())
    report = json.loads((P / "report_receipt.json").read_text())
    rendered = json.loads((P / "render_validation.json").read_text())
    assert integrity["accounts_checked"] == stale["audited_accounts_inspected"] == 638
    assert stale["candidates"] == 0 and fits["fits_checked"] == 958
    assert report["report_sha256"] == digest(ROOT / "PROJECT.md")
    assert rendered["source_sha256"] == report["report_sha256"]
    assert rendered["html_sha256"] == digest(ROOT / "docs/PROJECT.html")
    assert rendered["katex_errors"] == 0 and rendered["all_figures_embedded"]
    assert rendered["tables"] == report["tables"] and rendered["figures"] == report["figure_count"]
    assert not any(x.get("holdout_accessed", x.get("holdout_outcomes_accessed", False)) for x in (integrity, stale, fits, report))
    paths = [ROOT / name for name in (
        "data/processed/a_share_audited_research_v60/release.json",
        "data/processed/a_share_end_to_end_v60/data_release.json",
        "data/processed/a_share_end_to_end_v60/training_table_release.json",
        "data/processed/a_share_end_to_end_v60/statistics_release.json",
        "data/processed/a_share_end_to_end_v60/physical_design_plan.json",
        "data/processed/a_share_entitlements_v60/fit_acceptance.json",
        "data/processed/a_share_entitlements_v60/fit_acceptance.csv",
        "data/processed/a_share_entitlements_v60/entitlement_inventory.json",
        "data/processed/a_share_entitlements_v60/factor_group_input_binding_v60.json",
        "config/data_repair_v60.yaml", "config/end_to_end_v60.yaml",
        "src/quant_research/full_market_minute_view.py",
        "scripts/publish_full_rebuild_v60.py", "scripts/run_final_research_v60.py",
        "scripts/seal_full_rebuild_v60.py", "scripts/verify_full_release_v60.py",
        "scripts/audit_effective_minute_selection_v60.py", "scripts/audit_daily_window_geometry_v60.py", "scripts/audit_minute_overrides_v60.py", "scripts/render_report_html.js",
        "config/share_exchanges_v61.yaml", "src/quant_research/share_exchanges.py",
        "scripts/physical_account_v61.py", "scripts/replay_physical_v61.py", "scripts/replay_full_market_v61.py",
        "scripts/audit_physical_replay_v61.py", "scripts/run_full_physical_matrix_v61.py", "scripts/audit_full_matrix_v61.py",
        "scripts/audit_stale_inventories_v61.py", "scripts/analyze_full_matrix_v61.py", "scripts/audit_share_exchange_effect_v61.py",
        "data/processed/a_share_entitlements_v61/share_exchanges.json")]
    paths += [P / name for name in ("minute_quality_release.json", "minute_selection_acceptance.json", "minute_override_quality_acceptance.json", "daily_window_geometry_acceptance.json", "compute_execution_addendum.json", "candidate_label_coverage.csv", "report_receipt.json", "render_validation.json")]
    paths += [P / name for name in ("share_exchange_effect_v61.json", "share_exchange_effect_v61.csv")]
    paths += [p for p in (ROOT/"data/processed/a_share_entitlements_v61/merger_proofs").iterdir() if p.is_file()]
    # The live report/config can evolve in later research. Pin an immutable
    # publication copy so a later edit does not invalidate historical evidence.
    publication={}
    for name in ("PROJECT.md","docs/PROJECT.html","README.md","config/current_research.yaml"):
        source=ROOT/name;target=P/"publication"/name
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():assert digest(target)==digest(source),"Choose a new publication version"
        else:shutil.copy2(source,target)
        paths.append(target);publication[name]=str(target.relative_to(ROOT))
    paths += list((ROOT/"docs/figures/full_v60").glob("*.png"))
    paths += [snapshot / name for name in ("snapshot.json", "execution_input_dependencies.json", "all_matrix_status.json", "all_matrix_integrity.json", "stale_inventory_review.json", "analysis/receipt.json")]
    freeze_plan(P / "delivery_release.json", dict(status="REPAIRED_RESEARCH_DATA_AND_FRESH_EXPERIMENTS_ACCEPTED", files={str(p.relative_to(ROOT)):digest(p) for p in paths},
        data_rows=12448093, active_factors=61, fits_retrained=958, physical_accounts_recomputed=638,
        holdout_accessed=False, production_approved=False, investor_specific_dividend_tax_included=False,
        auction_capacity_observed=False, special_reorganization_and_borrow_contracts_certified=False,
        publication=publication,source_sha256=digest(__file__)))
    write_json(P / "progress.json", dict(stage="DATA_MODELS_ACCOUNTS_REPORT_COMPLETE", completed=True,
        report_publication_pending=False, holdout_accessed=False, delivery_release_sha256=digest(P / "delivery_release.json")))
    print("Full repaired-data research delivery sealed", flush=True)


if __name__ == "__main__": main()
