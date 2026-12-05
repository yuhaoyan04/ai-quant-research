"""Prepare corrected dated schedules without changing any frozen parent bytes."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

OLD = ROOT / "data/processed/a_share_audited_research_v52"
ACTIONS = ROOT / "data/processed/a_share_actions_v54"
P = ROOT / "data/processed/a_share_audited_research_v54"


def run():
    if (P / "release.json").exists():
        raise RuntimeError("Frozen release; choose a new version")
    P.mkdir(parents=True, exist_ok=True)
    evidence = P / "evidence"
    evidence.mkdir(exist_ok=True)
    for source in (OLD / "evidence").iterdir():
        if source.name in {
            "supplemental_actions.parquet",
            "primary_action_corrections.parquet",
        }:
            continue
        target = evidence / source.name
        if not target.exists():
            target.symlink_to(source, target_is_directory=source.is_dir())
    # These products contain RAW quantities/prices, not a frozen adjustment map.
    for name in [
        "raw_windows.parquet",
        "raw_windows_manifest.json",
        "raw_window_chunks",
        "bse_raw_bars.parquet",
        "bse_window.parquet",
        "minute_override_manifest.json",
        "minute_chunks",
    ]:
        source = OLD / name
        if source.exists() and not (P / name).exists():
            (P / name).symlink_to(source, target_is_directory=source.is_dir())
    primary = pd.read_parquet(OLD / "evidence/dividend_events.parquet")
    canonical = pd.DataFrame(
        dict(
            instrument_id=primary.code,
            effective_date=pd.to_datetime(primary.dividOperateDate, errors="coerce"),
            notice_date=pd.to_datetime(primary.dividPlanDate, errors="coerce"),
            cash=pd.to_numeric(primary.dividCashPsBeforeTax, errors="coerce"),
            bonus=pd.to_numeric(primary.dividStocksPs, errors="coerce"),
            reserve=pd.to_numeric(primary.dividReserveToStockPs, errors="coerce"),
            rights=0.0,
            rights_price=0.0,
            term_basis="vendor_nominal",
        )
    )
    extra = pd.read_parquet(OLD / "evidence/supplemental_actions.parquet")
    for col in ["effective_date", "notice_date"]:
        extra[col] = pd.to_datetime(extra[col], errors="coerce")
    extra["term_basis"] = "supplemental_nominal"
    keys = ["instrument_id", "effective_date"]
    canonical = canonical.drop_duplicates(keys)
    extra_keys = pd.MultiIndex.from_frame(extra[keys])
    canonical_keys = pd.MultiIndex.from_frame(canonical[keys])
    canonical = pd.concat(
        [canonical, extra.loc[~extra_keys.isin(canonical_keys)]], ignore_index=True
    )
    certified = pd.read_parquet(ACTIONS / "differential_actions.parquet")
    for col in ["effective_date", "notice_date"]:
        certified[col] = pd.to_datetime(certified[col])
    certified["term_basis"] = "primary_published_reference_terms"
    assert not certified.duplicated(keys).any()
    doc_keys = pd.MultiIndex.from_frame(certified[keys])
    canonical = canonical.loc[~pd.MultiIndex.from_frame(canonical[keys]).isin(doc_keys)]
    canonical = pd.concat([canonical, certified], ignore_index=True)
    terms = ["cash", "bonus", "reserve", "rights", "rights_price"]
    valid = (
        canonical.effective_date.notna()
        & canonical.notice_date.notna()
        & canonical.notice_date.lt(canonical.effective_date)
        & canonical.effective_date.lt("2025-01-01")
        & np.isfinite(canonical[terms]).all(axis=1)
        & canonical[terms].ge(0).all(axis=1)
        & canonical[terms[:4]].sum(axis=1).gt(0)
    )
    canonical = canonical.loc[valid].copy()
    canonical["source"] = "composed_schedule_with_complete_candidate_corrections_v54"
    # Keep older providers independently, for conservative alternative corroboration.
    schedule = pd.concat([extra, canonical], ignore_index=True)
    schedule = schedule.loc[
        schedule.notice_date.notna()
        & schedule.effective_date.notna()
        & schedule.notice_date.lt(schedule.effective_date)
    ].copy()
    schedule.to_parquet(evidence / "supplemental_actions.parquet", index=False)
    certified.to_parquet(evidence / "primary_action_corrections.parquet", index=False)
    config = yaml.safe_load((ROOT / "config/data_repair_v52.yaml").read_text())
    config.update(
        protocol="complete_normal_candidate_actions_v54",
        output=str(P.relative_to(ROOT)),
    )
    config["primary_corrections"] = "evidence/primary_action_corrections.parquet"
    config["corporate_action_basis"] = (
        "Dated issuer-corroborated reference-return reinvestment proxy; physical entitlements/rights subscription are not synthesized from reference-price ratios."
    )
    configpath = ROOT / "config/data_repair_v54.yaml"
    configpath.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    write_json(
        P / "preparation.json",
        dict(
            parent_release_sha256=digest(OLD / "release.json"),
            primary_corrections=len(certified),
            corrected_schedule_rows=len(canonical),
            schedule_sha256=digest(evidence / "supplemental_actions.parquet"),
            parser_manifest_sha256=digest(ACTIONS / "parse_manifest.json"),
            source_sha256=digest(__file__),
            holdout_accessed=False,
            parent_bytes_modified=False,
        ),
    )
    print("Corrected schedule prepared", len(certified), len(canonical), flush=True)


if __name__ == "__main__":
    run()
