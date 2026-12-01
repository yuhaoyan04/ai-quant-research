"""Metadata-only clock audit; preserve every raw value and correlation sample."""

import json
from pathlib import Path
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.feature_expansion import NAMES as V28_NAMES

P = ROOT / "data/processed/a_share_factor_library_v29"


def window_clock(item):
    name = item["name"]
    if item["origin"] == "existing_93":
        if name in V28_NAMES:
            return "valid_trade_observations_within_qfq_segment"
        if name in {
            "float_mcap_est",
            "log_float_mcap",
            "log_float_shares",
            "earnings_yield_ttm",
            "book_to_price_mrq",
            "sales_yield_ttm",
            "net_cashflow_yield_ttm",
            "roe_proxy",
            "net_margin_proxy",
            "net_cashflow_margin_proxy",
            "net_cashflow_to_earnings_proxy",
        }:
            return "point_in_time_no_rolling_window"
        return "legacy_consecutive_exchange_sessions_reset_on_gap_or_qfq_break"
    if item["family"] == "interactions" or name == "nonlinear_size_residual":
        return "same_signal_date_known_research_eligible_cross_section"
    if name.startswith(
        (
            "calendar_aligned_beta_",
            "annual_idiosyncratic_vol_",
            "market_correlation_",
            "market_coskewness_",
        )
    ):
        return (
            "stock_observation_window_requires_all_return_links_single_exchange_session"
        )
    if name.startswith(("down_market_beta_", "up_market_beta_")):
        return "stock_observation_window_min10_single_session_conditional_pairs"
    if name.startswith("market_relative_momentum_"):
        return "stock_observation_endpoints_with_matched_market_calendar_endpoints"
    if name == "lagged_market_correlation_60d":
        return "stock_observation_window_requires_current_and_previous_links_single_session"
    return "valid_trade_observations_within_qfq_segment"


def run():
    path = P / "catalog.json"
    c = json.loads(path.read_text())
    m = json.loads((P / "manifest.json").read_text())
    if c.get("clock_annotation_version") == "v1":
        print("Factor clock annotations already current")
        return
    assert not (P / "release.json").exists(), "Published metadata is immutable"
    old_m_hash = sha256_file(P / "manifest.json")
    old_c_hash = sha256_file(path)
    (P / "catalog_before_clock_annotation.json").write_bytes(path.read_bytes())
    (P / "manifest_before_clock_annotation.json").write_bytes(
        (P / "manifest.json").read_bytes()
    )
    for item in c["computed"]:
        item["window_clock"] = window_clock(item)
    c["clock_annotation_version"] = "v1"
    c["initial_source_probe"] = c.pop("fundamental_source_probe", {})
    if (P / "source_probe.json").exists():
        c["fundamental_source_probe"] = json.loads(
            (P / "source_probe.json").read_text()
        )
    path.write_text(json.dumps(c, indent=2, ensure_ascii=False) + "\n")
    new_c_hash = sha256_file(path)
    m["catalog_sha256"] = new_c_hash
    m["clock_annotation_version"] = "v1"
    (P / "manifest.json").write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n")
    new_m_hash = sha256_file(P / "manifest.json")
    diagnostics = P / "training_diagnostics.json"
    if diagnostics.exists():
        d = json.loads(diagnostics.read_text())
        assert d["manifest_sha256"] == old_m_hash and d["catalog_sha256"] == old_c_hash
        d.update(
            manifest_sha256=new_m_hash,
            catalog_sha256=new_c_hash,
            metadata_only_clock_annotation=True,
        )
        diagnostics.write_text(json.dumps(d, indent=2) + "\n")
    for selected in (P / "selections").glob("*.yaml"):
        d = yaml.safe_load(selected.read_text())
        assert d["pool_manifest_sha256"] == old_m_hash
        d.update(
            pool_manifest_sha256=new_m_hash,
            training_diagnostics_sha256=sha256_file(diagnostics),
        )
        selected.write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False))
    audit = P / "audit.json"
    if audit.exists():
        d = json.loads(audit.read_text())
        assert d["manifest_sha256"] == old_m_hash and d["catalog_sha256"] == old_c_hash
        d.update(
            manifest_sha256=new_m_hash,
            catalog_sha256=new_c_hash,
            metadata_only_clock_annotation=True,
        )
        audit.write_text(json.dumps(d, indent=2) + "\n")
    receipt = {
        "old_manifest_sha256": old_m_hash,
        "new_manifest_sha256": new_m_hash,
        "old_catalog_sha256": old_c_hash,
        "new_catalog_sha256": new_c_hash,
        "raw_partition_digests_unchanged": True,
        "raw_values_changed": False,
        "correlation_values_changed": False,
        "source_probe_update": "Initial host attempt retained; actual public endpoint probe recorded.",
        "reason": "Differentiate legacy consecutive-session windows, newer observed-trade windows and market paired-return eligibility; no formulas or data values changed.",
    }
    (P / "clock_annotation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt)


if __name__ == "__main__":
    run()
