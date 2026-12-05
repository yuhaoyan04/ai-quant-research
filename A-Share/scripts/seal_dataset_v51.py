"""Freeze a logical research dataset without copying or rewriting raw parents."""

import json
import numpy as np
import pandas as pd
from research_end_to_end_v51 import P, DATA, CFG
from quant_research.research_review import digest, freeze_plan
from fit_rich_factor_study import write_json


def run():
    cert = json.loads((P / "data_audit/certificate.json").read_text())
    assert cert["unsupported_scaled_links"] == 0
    assert cert["parent_release_sha256"] == digest(DATA / "release.json")
    checks = []
    for name in ("raw", "rank", "z", "close5d", "open5d"):
        x = np.load(P / f"inputs/{name}.npy", mmap_mode="r")
        nan = inf = 0
        for i in range(0, len(x), 100000):
            nan += int(np.isnan(x[i : i + 100000]).sum())
            inf += int(np.isinf(x[i : i + 100000]).sum())
        if name in ("raw", "rank", "z"):
            assert nan == inf == 0
        else:
            assert inf == 0
        checks.append(
            dict(
                array=name,
                rows=len(x),
                columns=x.shape[1],
                missing_cells=nan,
                infinite_cells=inf,
            )
        )
    pd.DataFrame(checks).to_csv(
        P / "data_audit/model_interface_quality.csv", index=False
    )
    changes = pd.read_csv(DATA / "action_audit.csv")
    bad = changes.loc[changes.action_evidence.eq("unconfirmed_break")].copy()
    raw = pd.read_parquet(
        DATA / "history.parquet",
        columns=[
            "security_id",
            "trade_date",
            "return_reference_consistent",
            "qfq_status",
            "adjustflag",
        ],
    )
    assert raw.adjustflag.astype(str).eq("3").all()
    # action_audit uses ISO strings, so normalize before joining flags.
    bad["trade_date"] = pd.to_datetime(bad.trade_date)
    joined = bad.merge(
        raw[["security_id", "trade_date", "return_reference_consistent"]],
        on=["security_id", "trade_date"],
        validate="one_to_one",
    )
    consistent = joined.return_reference_consistent.fillna(False).astype(bool)
    counts = dict(
        unconfirmed_breaks=len(joined),
        self_consistent_unconfirmed=int(consistent.sum()),
        inconsistent_or_missing_reference=int((~consistent).sum()),
    )
    assert counts["self_consistent_unconfirmed"] + counts[
        "inconsistent_or_missing_reference"
    ] == len(joined)
    assert all(v >= 0 for v in counts.values())
    write_json(P / "data_audit/unconfirmed_summary.json", counts)
    paths = [
        P / "inputs/manifest.json",
        P / "inputs/keys.parquet",
        P / "open_windows/windows.parquet",
        P / "open_windows/manifest.json",
        P / "data_audit/acceptance.json",
        P / "data_audit/certificate.json",
        P / "data_audit/dated_action_proofs.parquet",
        P / "data_audit/model_interface_quality.csv",
        *sorted((P / "inputs").glob("*.npy")),
    ]
    release = dict(
        status="FROZEN_FOR_RESEARCH",
        physical_parent=str(DATA.relative_to(DATA.parents[2])),
        parent_release_sha256=digest(DATA / "release.json"),
        daily_partitions=f"{DATA.name}/daily/year=YYYY/data.parquet",
        minute_view="quant_research.audited_minute_view.AuditedMinuteView",
        research_start="2010-01-01",
        research_end_exclusive="2025-01-01",
        labels=CFG["labels"],
        factor_count=61,
        holdout_accessed=False,
        production_approved=False,
        opening_auction_volume_verified=False,
        financial_PIT="User-authorized vendor availability assumption, not independently certified",
        **counts,
        files={str(p.relative_to(P)): digest(p) for p in paths},
    )
    freeze_plan(P / "data_release.json", release)
    print("Logical dataset frozen", counts, flush=True)


if __name__ == "__main__":
    run()
