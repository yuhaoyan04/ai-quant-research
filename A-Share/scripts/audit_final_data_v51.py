"""Read-only rerun of the frozen audit, plus dated-event connection proofs."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from quant_research.corporate_action_evidence import corroborate_connections
from fit_rich_factor_study import write_json

DATA = ROOT / "data/processed/a_share_audited_research_v49"
OUT = ROOT / "data/processed/a_share_end_to_end_v51/data_audit"


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    release_sha = digest(DATA/"release.json")
    release = json.loads((DATA/"release.json").read_text())
    def check(item):
        name,sha=item
        assert digest(ROOT/name)==sha,name
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(check,release["files"].items()))
    print("Frozen parent hashes verified",len(release["files"]),flush=True)
    os.environ["AUDITED_RESEARCH_CONFIG"]="config/data_repair_v49.yaml"
    import audit_audited_data_v48 as audit
    assert audit.P==DATA
    audit.write_json=lambda path,obj:write_json(OUT/path.name,obj)
    audit.run()
    f=pd.read_parquet(DATA/"history.parquet",columns=["security_id","instrument_id","trade_date","close","pre_close","observed_trade","qfq_history_multiplier","qfq_status","action_evidence"])
    f=f.loc[f.observed_trade].sort_values(["security_id","trade_date"])
    f["previous_date"]=f.groupby("security_id").trade_date.shift()
    f["previous_close"]=f.groupby("security_id").close.shift()
    f["reference_ratio"]=f.pre_close/f.previous_close
    links=f.loc[f.qfq_status.eq("linked") & f.qfq_history_multiplier.sub(1).abs().gt(1e-10)].copy()
    primary=pd.read_parquet(DATA/"evidence/dividend_events.parquet").rename(columns={"code":"instrument_id"})
    primary=primary.loc[primary.dividOperateDate.str.len().eq(10)].copy()
    primary["trade_date"]=pd.to_datetime(primary.dividOperateDate)
    for col in ["dividCashPsBeforeTax","dividStocksPs","dividReserveToStockPs"]:
        primary[col]=pd.to_numeric(primary[col],errors="coerce").fillna(0)
    supplemental=pd.read_parquet(DATA/"evidence/supplemental_actions.parquet")
    ok,proof=corroborate_connections(links,primary,supplemental,0.010001+2e-6*np.abs(links.previous_close.to_numpy()),return_proof=True)
    exceptions=links.action_evidence.eq("primary_document").to_numpy()
    assert (ok|exceptions).all(),links.loc[~(ok|exceptions)].head().to_dict("records")
    # A resumed security can reflect dated actions during suspension. A shifted
    # provider date is not accepted merely because the opening price jumped.
    resumed=proof.trade_date.ne(proof.effective_dates)
    proof.to_parquet(OUT/"dated_action_proofs.parquet",index=False)
    links.loc[exceptions].to_csv(OUT/"primary_document_exceptions.csv",index=False)
    assert digest(DATA/"release.json")==release_sha
    result=dict(status="PASSED_RESEARCH_REFERENCE_RETURN",parent_release_sha256=release_sha,
        frozen_files_verified=len(release["files"]),nonidentity_links=len(links),dated_terms_verified=int(ok.sum()),primary_document_exceptions=int(exceptions.sum()),
        suspension_interval_compositions=int(resumed.sum()),unsupported_scaled_links=0,price_clock="Ex-right/ex-dividend date; payment date is not used as a mechanical price correction date",
        economics="Proportional reference-return reinvestment proxy. No second dividend; not literal after-tax entitlement or rights-cashflow accounting",
        remaining="Unconfirmed links retain explicit segment breaks. Complete economic continuity cannot be certified for every security",
        holdout_accessed=False,source_sha256=digest(__file__))
    write_json(OUT/"certificate.json",result)
    print(result,flush=True)


if __name__=="__main__":
    run()
