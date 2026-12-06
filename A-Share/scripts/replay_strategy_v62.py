"""Bind the unchanged physical account engine to fresh full-market inputs.

The old numerical snapshot is never loaded. Market, forecasts, entitlements
and implementation hashes jointly name the new replay snapshot.
"""

from collections import defaultdict
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

os.environ["PAIRED_RESEARCH_CONFIG"]="config/end_to_end_v60.yaml"

import pandas as pd
import replay_strategy_engine_v62 as physical
from replay_physical_v58 import KnownTerminalAccount, merged_restrictions
from build_entitlement_registry_v56 import load_registry
from build_rights_registry_v56 import load_rights
from quant_research.ingest import ROOT
from quant_research.listing_status import read_listing_notices
from quant_research.research_review import digest, freeze_plan
from fit_rich_factor_study import write_json
import research_end_to_end_v51 as fits

BASE=ROOT/"data/processed/a_share_strategy_v62"
EVIDENCE=ROOT/"data/processed/a_share_entitlements_v61"


def prepare_entitlements():
    # Parent evidence is immutable; a missing input must not create an empty registry.
    assert (EVIDENCE/"share_exchanges.json").is_file()


def setup():
    assert fits.P.name=="a_share_end_to_end_v60" and fits.DATA.name=="a_share_audited_research_v60"
    physical.setup_clocks()
    names=("distributions_working.parquet","calendar_review_queue.csv","rights_working.parquet","rights_review_queue.csv",
        "restructuring_reviews.parquet","withdrawn_distribution_schedules.json","rights_exact_terms_candidate.json",
        "rights_exact_terms_comparison.csv","closure_notices.csv","closure_reviews.json","reviewed_dates.json","share_exchanges.json")
    files={name:digest(EVIDENCE/name) for name in names}
    implementations={name:digest(ROOT/name) for name in (
        "scripts/replay_strategy_v62.py","scripts/replay_strategy_engine_v62.py",
        "scripts/short_account_v62.py","scripts/strategy_signals_v62.py","src/quant_research/short_entitlements.py",
        "scripts/audit_strategy_account_v62.py","scripts/run_strategy_study_v62.py",
        "src/quant_research/cost_aware_weights.py","config/strategy_optimization_v62.yaml","scripts/replay_physical_v58.py",
        "scripts/physical_account_v61.py","src/quant_research/share_exchanges.py","config/share_exchanges_v61.yaml",
        "scripts/physical_account_v56.py","scripts/direction_account_v51.py","scripts/replay_end_to_end_v51.py",
        "src/quant_research/physical_entitlements.py","src/quant_research/rights_subscriptions.py",
        "src/quant_research/physical_sleeves.py","src/quant_research/intraday_backtest.py","config/physical_entitlements_v56.yaml")}
    lineage=dict(data_release=digest(fits.DATA/"release.json"),model_inputs=digest(fits.P/"data_release.json"),
        statistics=digest(fits.P/"statistics_release.json"),
        short_contract_sources=digest(BASE/"source_evidence/sources.json"))
    key=hashlib.sha256(json.dumps(dict(files=files,implementations=implementations,lineage=lineage),sort_keys=True).encode()).hexdigest()[:16]
    physical.BASE=BASE;physical.EVIDENCE=EVIDENCE;physical.P=BASE/f"snapshot_{key}"
    (physical.P/"inputs").mkdir(parents=True,exist_ok=True)
    for name,sha in files.items():
        target=physical.P/"inputs"/name
        if not target.exists():shutil.copy2(EVIDENCE/name,target)
        assert digest(target)==sha
    distributions=load_registry(physical.P/"inputs/distributions_working.parquet")
    rights=load_rights(physical.P/"inputs/rights_working.parquet")
    zero=pd.read_parquet(physical.P/"inputs/restructuring_reviews.parquet")
    zero_keys=set(zip(pd.to_datetime(zero.ex_date).dt.date,zero.security_id))
    by_ex=defaultdict(list)
    for event in distributions:by_ex[event.ex_date].append(event)
    bulk=pd.read_parquet(ROOT/"data/processed/a_share_audited_research_v48/evidence/eastmoney_events.parquet")
    records=defaultdict(set)
    for r in bulk.to_dict("records"):
        code=r["SECUCODE"][-2:].lower()+"."+r["SECURITY_CODE"]
        records[code,r["EX_DIVIDEND_DATE"][:10]].add(str(r.get("EQUITY_RECORD_DATE") or "")[:10])
    pending=pd.read_csv(physical.P/"inputs/calendar_review_queue.csv")
    pending_R=physical.pending_record_codes(pending,records,zero_keys)
    for r in pd.read_csv(physical.P/"inputs/rights_review_queue.csv").itertuples():
        pending_R[date.fromisoformat(r.record_date)].add(r.code)
    from quant_research.short_entitlements import BorrowableExchange
    refs={}
    for year in range(2020,2025):
        relevant=[e for e in rights if e.ex_date.year==year]
        if relevant:
            frame=pd.read_parquet(fits.DATA/f"daily/year={year}/data.parquet",columns=["security_id","trade_date","pre_close"],filters=[("security_id","in",list({e.security_id for e in relevant}))])
            mapping={(pd.Timestamp(r.trade_date).date(),r.security_id):r.pre_close for r in frame.itertuples()}
            for e in relevant:
                v=mapping.get((e.ex_date,e.security_id))
                if v is not None and pd.notna(v) and v>0:refs[e.ex_date,e.security_id]=float(v)
    assert len(refs)==len([e for e in rights if 2020<=e.ex_date.year<=2024]), "Missing official rights EX reference"
    physical.CTX["rights_ex_references"]=refs
    print("Official rights EX references",len(refs),flush=True)
    physical.CTX.update(physical_distributions=distributions,physical_rights=rights,physical_by_ex=by_ex,
        physical_zero=zero_keys,physical_pending_R=pending_R)
    expected={}
    for r in pd.read_parquet(fits.DATA/"dated_action_proofs.parquet").itertuples():
        expected[pd.Timestamp(r.trade_date).date(),r.instrument_id]={date.fromisoformat(v) for v in re.findall(r"\d{4}-\d{2}-\d{2}",str(r.effective_dates))}
    for r in pd.read_csv(fits.P/"data_audit/primary_document_exceptions.csv").itertuples():
        day=pd.Timestamp(r.trade_date).date();expected[day,r.instrument_id]={day}
    proved={(e.ex_date,e.security_id) for e in distributions}|{(e.ex_date,e.security_id) for e in rights}|zero_keys
    physical.CTX.update(physical_expected_dates=expected,physical_proved_dates=proved)
    notices=read_listing_notices(physical.P/"inputs/closure_notices.csv",date(2024,12,31))
    physical.CTX["restrictions"]=merged_restrictions(physical.CTX["days"],physical.CTX["restrictions"],notices)
    from quant_research.share_exchanges import load_exchanges
    exchanges=tuple(BorrowableExchange(**e.__dict__) for e in load_exchanges(physical.P/"inputs/share_exchanges.json"))
    primary=json.loads((physical.P/"inputs/share_exchanges.json").read_text())
    for proof in primary["sources"]:
        assert digest(ROOT/proof["pdf_path"])==proof["pdf_sha256"]
        assert digest(ROOT/proof["text_path"])==proof["text_sha256"]
    references={}
    for event in exchanges:
        row=physical.CTX["markets"]["close"][event.ex_date].get(event.target_id)
        assert row is not None and row.pre_close>0
        references[event.ex_date,event.target_id]=float(row.pre_close)
    physical.CTX.update(share_exchanges=exchanges,exchange_references=references)
    freeze_plan(physical.P/"snapshot.json",dict(status="WORKING_NOT_ACCEPTED_PERFORMANCE",files=files,
        implementation_sha256=implementations,lineage=lineage,holdout_accessed=False,
        source_sha256=digest(__file__),fits_reused_without_retraining=True,price_xy_and_model_inputs_unchanged_since_v60=True,
        account_source_sha256=digest(ROOT/"scripts/physical_account_v56.py"),
        note="Data60 forecasts reused; declared ensembles, cash-and-stock borrower compensation, daily ACT/360 costs, own-cash margin and 180-day recalls"))
    write_json(BASE/"active_snapshot.json",dict(path=str(physical.P),provisional=True))
    print("Fresh physical data/forecasts bound",physical.P,flush=True)


def verify_execution_inputs():
    snapshot=json.loads((physical.P/"snapshot.json").read_text())
    expected=dict(snapshot["implementation_sha256"])
    source_manifest=BASE/'source_evidence/sources.json'
    expected[str(source_manifest.relative_to(ROOT))]=digest(source_manifest)
    for row in json.loads(source_manifest.read_text()):
        assert row['status']=='saved'
        expected[row['file']]=row['sha256']
    old=json.loads((ROOT/"data/processed/a_share_audited_research_v49/release.json").read_text())["files"]
    for name in ("config/intraday_backtest.yaml","data/a_share_full/delisting_notices_research_v2/listing_notices.csv"):
        expected[name]=old[name]
    for release,base in ((fits.DATA/"release.json",ROOT),(fits.P/"data_release.json",fits.P),(fits.P/"statistics_release.json",fits.P)):
        for name,sha in json.loads(release.read_text())["files"].items():expected[str((base/name).relative_to(ROOT))]=sha
    from concurrent.futures import ThreadPoolExecutor
    def check(item):
        name,sha=item;assert digest(ROOT/name)==sha,name
    with ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(check,expected.items()))
    for name,sha in snapshot["files"].items():assert digest(physical.P/"inputs"/name)==sha
    obj=dict(files=expected,snapshot_sha256=digest(physical.P/"snapshot.json"),holdout_accessed=False)
    freeze_plan(physical.P/"execution_input_dependencies.json",obj)
    return obj


if __name__=="__main__":prepare_entitlements()
