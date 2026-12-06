"""Read-only verification of a frozen delivery; never rewrite model/account journals."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.research_review import digest, verify_cached_bundle

P = ROOT / "data/processed/a_share_full_rebuild_v60"
FITS = ROOT / "data/processed/a_share_end_to_end_v60"


def read(path):
    return json.loads(path.read_text())


def verify_files(record, base):
    assert not record.get("holdout_accessed", record.get("holdout_outcomes_accessed", False))
    def check(item):
        name, sha = item
        assert digest(base / name) == sha, name
    with ThreadPoolExecutor(max_workers=12) as pool: list(pool.map(check, record["files"].items()))


def verify(scope="all"):
    delivery = read(P / "delivery_release.json")
    assert delivery["status"] == "REPAIRED_RESEARCH_DATA_AND_FRESH_EXPERIMENTS_ACCEPTED"
    verify_files(delivery, ROOT)
    current=yaml.safe_load((ROOT/"config/current_research.yaml").read_text())
    if current.get("delivery_release")==str((P/"delivery_release.json").relative_to(ROOT)):
        for live,archived in delivery.get("publication",{}).items():
            assert digest(ROOT/live)==digest(ROOT/archived),"Active publication differs from its accepted copy"
    if scope in {"data", "audit", "all"}:
        verify_files(read(ROOT / "data/processed/a_share_audited_research_v60/release.json"), ROOT)
        parent = ROOT / "data/processed/a_share_research_20060104_20261125_v1/five_minute"
        quality=read(P / "minute_quality_release.json")
        scan=read(P / "minute_audit/summary.json")
        selection=read(P / "minute_selection_acceptance.json")
        geometry=read(P / "daily_window_geometry_acceptance.json")
        verify_files(geometry, ROOT)
        verify_files({"files":geometry["evidence"],"holdout_accessed":False}, P)
        assert digest(P / "minute_audit/summary.json") == quality["source_scan_sha256"]
        assert digest(parent / "manifest.json") == scan["parent_manifest_sha256"]
        assert digest(parent / "security_days.parquet") == selection["active_index_sha256"]
        assert digest(P / "minute_audit/effective_conflict_selection.parquet") == selection["evidence_sha256"]
        manifest = read(parent / "manifest.json")
        # These pinned files are unchanged physical archives; no 2025 rows are decoded.
        records = {v["path"]:v["sha256"] for v in manifest["bar_partitions"].values()}
        verify_files({"files":records,"holdout_accessed":False}, parent)
    if scope in {"prepare", "fit", "audit", "all"}:
        for name in ("data_release.json", "training_table_release.json", "statistics_release.json"):
            verify_files(read(FITS / name), FITS)
        accepted = ROOT / "data/processed/a_share_entitlements_v60"
        receipt = read(accepted / "fit_acceptance.json")
        assert digest(accepted / "fit_acceptance.csv") == receipt["acceptance_sha256"]
        rows = pd.read_csv(accepted / "fit_acceptance.csv")
        assert len(rows) == 958 and rows.passed.all()
        def check_fit(row):
            folder = FITS / "fits" / row["id"]
            assert digest(folder / "receipt.json") == row["receipt_sha256"]
            assert digest(folder / "prediction.npy") == row["prediction_sha256"]
            model = folder / "model.joblib"
            assert digest(model if model.exists() else folder / "factor_weights.csv") == row["model_or_weights_sha256"]
        with ThreadPoolExecutor(max_workers=8) as pool: list(pool.map(check_fit, rows.to_dict("records")))
    if scope in {"execution", "audit", "all"}:
        base = ROOT / "data/processed/a_share_physical_replays_v61"
        snapshot = Path(read(base / "active_snapshot.json")["path"])
        journal = read(snapshot / "all_matrix_status.json")
        assert journal["finished"] == journal["planned"] == 638
        integrity = read(snapshot / "all_matrix_integrity.json")
        assert integrity["journal_sha256"] == digest(snapshot / "all_matrix_status.json")
        verify_files(read(snapshot / "execution_input_dependencies.json"), ROOT)
        def check_account(row):
            assert row["status"] == "ACCOUNT_ARITHMETIC_PASSED_NOT_FINAL_PERFORMANCE"
            folder = snapshot / "accounts" / row["id"]
            receipt = read(folder / "receipt.json")
            assert digest(folder / "receipt.json") == row["accounting_audit"]["receipt_sha256"]
            assert read(folder / "physical_accounting_acceptance.json") == row["accounting_audit"]
            verify_cached_bundle(folder, receipt)
        with ThreadPoolExecutor(max_workers=8) as pool: list(pool.map(check_account, journal["results"]))
    print("Frozen repaired-data delivery verified without rewriting artifacts:", scope, flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser();p.add_argument("--scope",choices=("data","prepare","fit","execution","audit","analysis","all"),default="all")
    verify(p.parse_args().scope)
