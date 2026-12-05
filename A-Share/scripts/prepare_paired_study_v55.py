"""Reuse audited algorithms with repaired data and a new preregistered matrix."""

import json
import shutil
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json
from research_end_to_end_v51 import P, DATA, CFG


def run():
    assert (
        P.name == "a_share_end_to_end_v55"
        and DATA.name == "a_share_audited_research_v54"
    )
    dest = P / "data_audit"
    dest.mkdir(parents=True, exist_ok=True)
    for name in [
        "acceptance.json",
        "primary_action_acceptance.json",
        "dated_action_proofs.parquet",
    ]:
        shutil.copy2(DATA / name, dest / name)
    f = pd.read_csv(DATA / "action_audit.csv")
    exceptions = f.loc[
        f.qfq_status.eq("linked") & f.action_evidence.eq("primary_document")
    ]
    exceptions.to_csv(dest / "primary_document_exceptions.csv", index=False)
    primary = json.loads((DATA / "primary_action_acceptance.json").read_text())
    proofs = pd.read_parquet(DATA / "dated_action_proofs.parquet")
    write_json(
        dest / "certificate.json",
        dict(
            status="PASSED_RESEARCH_REFERENCE_RETURN",
            parent_release_sha256=digest(DATA / "release.json"),
            nonidentity_links=primary["all_nonidentity_connections"],
            dated_terms_verified=primary["independent_dated_proofs"],
            primary_document_exceptions=len(exceptions),
            suspension_interval_compositions=int(
                proofs.trade_date.ne(proofs.effective_dates).sum()
            ),
            unsupported_scaled_links=0,
            prior_held_uncorroborated_events_repaired=primary[
                "previously_held_now_proved"
            ],
            economics=primary["economic_basis"],
            holdout_accessed=False,
        ),
    )
    folder = P / "open_windows"
    folder.mkdir(exist_ok=True)
    ancestor = ROOT / "data/processed/a_share_end_to_end_v51/open_windows"
    manifest = json.loads((ancestor / "manifest.json").read_text())
    assert digest(ancestor / "windows.parquet") == manifest["sha256"]
    assert digest(DATA / "bse_raw_bars.parquet") == manifest["bse_sha256"]
    assert digest(DATA / "restored_raw_bars.parquet") == manifest["restored_sha256"]
    w = pd.read_parquet(ancestor / "windows.parquet")
    raw = pd.read_parquet(
        DATA / "history.parquet", columns=["security_id", "trade_date", "high", "low"]
    )
    compared = w.merge(
        raw,
        on=["security_id", "trade_date"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_daily"),
    )
    assert len(compared) == len(w) and np.array_equal(
        compared.security_id, w.security_id
    )
    v = compared.amount / compared.shares.where(compared.shares.gt(0))
    active = (
        compared.quote_valid
        & compared.trades_valid
        & compared.shares.gt(0)
        & compared.amount.gt(0)
    )
    conflict = active & (
        v.lt(compared.low_daily - 0.010001) | v.gt(compared.high_daily + 0.010001)
    )
    assert (
        conflict.sum() == 17
        and compared.loc[conflict, "instrument_id"].str.startswith("bj.").all()
    )
    compared.loc[conflict].to_parquet(
        folder / "daily_range_conflicts.parquet", index=False
    )
    w["daily_range_conflict"] = conflict.to_numpy()
    w.loc[conflict.to_numpy(), "trades_valid"] = False
    w.to_parquet(folder / "windows.parquet", index=False)
    write_json(
        folder / "manifest.json",
        dict(
            rows=len(w),
            sha256=digest(folder / "windows.parquet"),
            ancestor_sha256=digest(ancestor / "windows.parquet"),
            ancestor_manifest_sha256=digest(ancestor / "manifest.json"),
            quarantined_range_conflicts=int(conflict.sum()),
            raw_quantities_preserved=True,
            auction_volume_observed=False,
            holdout_accessed=False,
            source_sha256=digest(__file__),
        ),
    )
    print(
        "Paired study raw opening windows ready",
        len(w),
        "quarantined",
        int(conflict.sum()),
        flush=True,
    )


if __name__ == "__main__":
    run()
