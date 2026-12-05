"""Independent state/label audit plus primary-document correction coverage."""

import json
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from quant_research.corporate_action_evidence import corroborate_connections
from quant_research.factor_formula_audit import reconstruct, FACTORS
from audit_research_factors import benchmark
from build_audited_data_v48 import P, calendar
from fit_rich_factor_study import write_json


def run():
    import audit_audited_data_v48

    assert P.name == "a_share_audited_research_v54"
    audit_audited_data_v48.run()
    evidence = P / "evidence/primary_action_corrections.parquet"
    corrections = pd.read_parquet(evidence)
    corpus = ROOT / "data/processed/a_share_actions_v52"
    for r in corrections.itertuples():
        assert r.notice_date < r.effective_date < pd.Timestamp("2025-01-01")
        assert digest(corpus / "pdf" / f"{r.article_code}.pdf") == r.pdf_sha256
        expected = (r.previous_close - r.cash + r.rights * r.rights_price) / (
            1 + r.bonus + r.reserve + r.rights
        )
        assert abs(expected - r.published_reference) <= 0.010001 + 2e-6 * abs(
            r.previous_close
        )
        assert r.cash + r.bonus + r.reserve + r.rights > 0
    f = pd.read_parquet(P / "history.parquet")
    corrected = (
        corrections[["security_id", "effective_date"]]
        .rename(columns={"effective_date": "trade_date"})
        .merge(
            f[["security_id", "trade_date", "qfq_status", "qfq_history_multiplier"]],
            on=["security_id", "trade_date"],
            validate="one_to_one",
        )
    )
    assert corrected.qfq_status.eq("linked").all(), corrected.loc[
        ~corrected.qfq_status.eq("linked")
    ].to_dict("records")
    active = f.loc[f.observed_trade].sort_values(["security_id", "trade_date"]).copy()
    active["previous_date"] = active.groupby("security_id").trade_date.shift()
    active["previous_close"] = active.groupby("security_id").close.shift()
    active["reference_ratio"] = active.pre_close / active.previous_close
    links = active.loc[
        active.qfq_status.eq("linked")
        & active.qfq_history_multiplier.sub(1).abs().gt(1e-10)
    ]
    primary = pd.read_parquet(P / "evidence/dividend_events.parquet").rename(
        columns={"code": "instrument_id"}
    )
    primary = primary.loc[primary.dividOperateDate.str.len().eq(10)].copy()
    primary["trade_date"] = pd.to_datetime(primary.dividOperateDate)
    for c in ["dividCashPsBeforeTax", "dividStocksPs", "dividReserveToStockPs"]:
        primary[c] = pd.to_numeric(primary[c], errors="coerce").fillna(0)
    ok, proof = corroborate_connections(
        links,
        primary,
        pd.read_parquet(P / "evidence/supplemental_actions.parquet"),
        0.010001 + 2e-6 * abs(links.previous_close.to_numpy()),
        return_proof=True,
    )
    exceptions = links.action_evidence.eq("primary_document").to_numpy()
    assert (ok | exceptions).all()
    proof.to_parquet(P / "dated_action_proofs.parquet", index=False)
    print("Every nonidentity scale has dated corroboration", len(links), flush=True)
    selected = set(corrections.security_id)
    sample = active.loc[active.security_id.isin(selected)].copy().reset_index(drop=True)
    market = benchmark(calendar().to_numpy(dtype="datetime64[D]"))
    full = reconstruct(sample, market)
    prefix = (
        sample.loc[sample.trade_date.lt("2023-01-01")].copy().reset_index(drop=True)
    )
    left = reconstruct(prefix, market)
    keys = pd.MultiIndex.from_frame(sample[["security_id", "trade_date"]])
    loc = keys.get_indexer(
        pd.MultiIndex.from_frame(prefix[["security_id", "trade_date"]])
    )
    for name in FACTORS:
        np.testing.assert_allclose(
            np.asarray(full[name])[loc],
            left[name],
            atol=1e-9,
            rtol=1e-9,
            equal_nan=True,
            err_msg=name,
        )
    for year in range(2010, 2025):
        d = pd.read_parquet(
            P / f"daily/year={year}/data.parquet",
            columns=["security_id", "trade_date", *FACTORS],
        )
        d = d.loc[d.security_id.isin(selected)]
        loc = keys.get_indexer(
            pd.MultiIndex.from_frame(d[["security_id", "trade_date"]])
        )
        good = loc >= 0
        for name in FACTORS:
            np.testing.assert_allclose(
                d.loc[good, name],
                np.asarray(full[name])[loc[good]],
                atol=1e-8,
                rtol=1e-6,
                equal_nan=True,
                err_msg=name,
            )
    # Complete execution-period normal-stock coverage, not only old holdings.
    changes = pd.read_csv(P / "action_audit.csv")
    changes.trade_date = pd.to_datetime(changes.trade_date)
    unknown = changes.loc[
        changes.action_evidence.eq("unconfirmed_break")
        & changes.trade_date.ge("2020-01-01")
    ]
    unknown = unknown.merge(
        f[["security_id", "trade_date", "is_st"]],
        on=["security_id", "trade_date"],
        validate="one_to_one",
    )
    normal = unknown.loc[
        unknown.is_st.eq(0) & unknown.instrument_id.str[:2].isin(["sh", "sz"])
    ]
    assert normal.empty, normal[["instrument_id", "trade_date"]].to_dict("records")
    print(
        "No uncorroborated normal-stock action links in 2020-2024 SH/SZ pool",
        flush=True,
    )
    # Every previously held unknown connection must now have a proved link.
    old = (
        ROOT
        / "data/processed/a_share_end_to_end_v51/unconfirmed_exposure_details.parquet"
    )
    held = pd.read_parquet(old)
    held.trade_date = pd.to_datetime(held.trade_date)
    held = held.loc[held.consistent].drop_duplicates(["security_id", "trade_date"])
    repaired = held[["security_id", "trade_date"]].merge(
        f[["security_id", "trade_date", "qfq_status"]],
        on=["security_id", "trade_date"],
        validate="one_to_one",
    )
    assert repaired.qfq_status.eq("linked").all(), repaired.loc[
        ~repaired.qfq_status.eq("linked")
    ].to_dict("records")
    repaired.to_csv(P / "prior_held_action_repair.csv", index=False)
    write_json(
        P / "primary_action_acceptance.json",
        dict(
            passed=True,
            corrected_connections=len(corrections),
            all_nonidentity_connections=len(links),
            independent_dated_proofs=int(ok.sum()),
            primary_document_exceptions=int(exceptions.sum()),
            corrected_securities=len(selected),
            causality_sample_rows=len(sample),
            previously_held_unknown_connections=len(held),
            previously_held_now_proved=int(repaired.qfq_status.eq("linked").sum()),
            evidence_sha256=digest(evidence),
            source_sha256=digest(__file__),
            economic_basis="Reference-return reinvestment proxy; no claim of literal physical entitlements",
            holdout_accessed=False,
        ),
    )
    print(
        "Primary correction acceptance passed", len(corrections), len(held), flush=True
    )


if __name__ == "__main__":
    run()
