"""Promote reviewed raw repairs into a completely rebuilt research dataset.

Immutable ancestors are read only. All 61 factors and six calendar-lagged
targets are recalculated, and all cross-sectional transforms are refitted.
Unproved corporate actions remain explicit segment breaks, never fake cash.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil

os.environ["AUDITED_RESEARCH_CONFIG"] = "config/data_repair_v60.yaml"
os.environ["AUDITED_RESEARCH_ROOT"] = "data/processed/a_share_audited_research_v60"

import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.factor_formula_audit import FACTORS, reconstruct
from quant_research.research_review import digest, freeze_plan
from audit_research_factors import benchmark
from fit_rich_factor_study import write_json
from build_audited_data_v48 import P, CFG, CONFIG, calendar, endpoint_stage

OLD = ROOT / "data/processed/a_share_audited_research_v54"
PATCH = ROOT / "data/processed/a_share_actions_v59/daily_patch"
STUDY = ROOT / "data/processed/a_share_end_to_end_v60"


def merge_issuer(old, replacement):
    assert replacement.security_id.eq("sh.600387").all()
    out = pd.concat([old.loc[old.security_id.ne("sh.600387")], replacement], ignore_index=True)
    assert not out.duplicated(["security_id", "trade_date"]).any()
    return out


def raw():
    P.mkdir(parents=True, exist_ok=True)
    for name in ("evidence", "bse_raw_bars.parquet", "bse_window.parquet", "minute_override_manifest.json", "status_repair_evidence.csv"):
        target = P / name
        if not target.exists():
            target.symlink_to(OLD / name, target_is_directory=(OLD/name).is_dir())
    old = pd.read_parquet(OLD / "history.parquet")
    patch = pd.read_parquet(PATCH / "history.parquet")
    f = merge_issuer(old, patch).sort_values(["security_id", "session_id"]).reset_index(drop=True)
    assert len(f) == len(old)+2616 and f.trade_date.max() < pd.Timestamp("2025-01-01")
    f.to_parquet(P / "history.parquet", index=False)
    audit = pd.read_csv(OLD / "action_audit.csv")
    a = patch.loc[patch.observed_trade].copy()
    a["previous_close"] = a.close.shift()
    a["reference_ratio"] = a.pre_close/a.previous_close
    a["vendor_ratio"] = np.nan
    a["adjustment_accepted"] = a.action_evidence.ne("unconfirmed_break")
    a["trade_date"] = a.trade_date.dt.strftime("%Y-%m-%d")
    a = a.loc[a.previous_close.notna() & a.reference_ratio.sub(1).abs().gt(1e-10),audit.columns]
    pd.concat([audit.loc[audit.security_id.ne("sh.600387")],a],ignore_index=True).to_csv(P/"action_audit.csv",index=False)
    proof = pd.read_parquet(OLD / "dated_action_proofs.parquet")
    proof = pd.concat([proof.loc[proof.instrument_id.ne("sh.600387")],pd.read_parquet(PATCH/"dated_action_proofs.parquet")],ignore_index=True)
    assert not proof.duplicated(["instrument_id","trade_date"]).any()
    proof.to_parquet(P/"dated_action_proofs.parquet",index=False)
    bars = pd.read_parquet(PATCH/"five_minute.parquet")
    from build_raw_windows_v49 import derive
    w = pd.read_parquet(OLD/"raw_windows.parquet")
    extra = derive(bars)[w.columns]
    w = merge_issuer(w,extra).sort_values(["trade_date","security_id"])
    w.to_parquet(P/"raw_windows.parquet",index=False)
    write_json(P/"raw_windows_manifest.json",dict(rows=len(w),sha256=digest(P/"raw_windows.parquet"),holdout_accessed=False,
        parent_sha256=digest(OLD/"raw_windows.parquet"),repair_acceptance_sha256=digest(PATCH/"independent_audit.json")))
    restored = pd.read_parquet(OLD/"restored_raw_bars.parquet")
    pd.concat([restored,bars[restored.columns]],ignore_index=True).to_parquet(P/"restored_raw_bars.parquet",index=False)
    folder=STUDY/"open_windows";folder.mkdir(parents=True,exist_ok=True)
    opened=pd.read_parquet(ROOT/"data/processed/a_share_end_to_end_v55/open_windows/windows.parquet")
    extra=bars.loc[bars.timestamp.dt.strftime("%H:%M").eq("09:35")].copy()
    extra["daily_range_conflict"]=False
    # The inherited opening tape is research-execution (2020+) only.
    extra=extra.loc[extra.trade_date.ge(opened.trade_date.min())]
    opened=merge_issuer(opened,extra[opened.columns]).sort_values(["trade_date","security_id"])
    opened.to_parquet(folder/"windows.parquet",index=False)
    write_json(folder/"manifest.json",dict(rows=len(opened),sha256=digest(folder/"windows.parquet"),holdout_accessed=False,
        raw_quantities_preserved=True,auction_volume_observed=False,source_sha256=digest(__file__)))
    for name in ("raw_manifest.json","primary_action_acceptance.json"):
        obj=json.loads((OLD/name).read_text())
        obj.update(source_sha256=digest(__file__),parent_release_sha256=digest(OLD/"release.json"),holdout_accessed=False)
        if name=="raw_manifest.json":obj.update(rows=len(f),history_sha256=digest(P/"history.parquet"),config_sha256=digest(CONFIG))
        else:obj.update(all_nonidentity_connections=len(proof)+3,independent_dated_proofs=len(proof))
        write_json(P/name,obj)
    print("Full history/raw windows merged",len(f),len(w),len(opened),flush=True)


def factors():
    f=pd.read_parquet(P/"history.parquet").sort_values(["security_id","session_id"]).reset_index(drop=True)
    active=f.loc[f.observed_trade].copy().reset_index()
    print("Recomputing all61 factors over full market",len(active),flush=True)
    values=reconstruct(active,benchmark(calendar().to_numpy(dtype="datetime64[D]")))
    for name in FACTORS:
        col=np.full(len(f),np.nan);col[active["index"]]=values[name];f[name]=col
    changes=[]
    for year in range(2010,2025):
        part=f.loc[f.trade_date.dt.year.eq(year)].sort_values(["trade_date","security_id"])
        dest=P/f"daily/year={year}/data.parquet";dest.parent.mkdir(parents=True,exist_ok=True)
        part.to_parquet(dest,index=False)
        old=pd.read_parquet(OLD/f"daily/year={year}/data.parquet",columns=["security_id","trade_date",*FACTORS])
        common=old.merge(part[["security_id","trade_date",*FACTORS]],on=["security_id","trade_date"],suffixes=("_old","_new"),validate="one_to_one")
        unaffected=common.security_id.ne("sh.600387")
        for name in FACTORS:
            np.testing.assert_allclose(common.loc[unaffected,name+"_old"],common.loc[unaffected,name+"_new"],atol=1e-8,rtol=1e-6,equal_nan=True,err_msg=name)
        changes.append(dict(year=year,rows=len(part),added=len(part)-len(old),all61_unaffected_values_agree=True))
        print("All factors rebuilt",year,len(part),flush=True)
    pd.DataFrame(changes).to_csv(P/"full_factor_rebuild_comparison.csv",index=False)
    write_json(P/"factor_manifest.json",dict(factor_columns=list(FACTORS),source_sha256=digest(ROOT/"src/quant_research/factor_formula_audit.py"),
        builder_sha256=digest(__file__),history_sha256=digest(P/"history.parquet"),holdout_accessed=False))


def prepare():
    from refit_audited_models_v48 import prepare as prepare_inputs
    from replay_audited_models_v48 import prepare_market
    prepare_inputs();prepare_market()


def freeze():
    accepted=json.loads((P/"acceptance.json").read_text());assert accepted["research_dataset_passed"]
    paths=[p for p in P.rglob("*") if p.is_file() and p.name!="release.json"]
    paths += [CONFIG,ROOT/"scripts/build_full_research_v60.py",ROOT/"src/quant_research/factor_formula_audit.py"]
    with ThreadPoolExecutor(max_workers=12) as pool: hashes=dict(zip([str(p.relative_to(ROOT)) for p in paths],pool.map(digest,paths)))
    freeze_plan(P/"release.json",dict(status="FROZEN_FOR_RESEARCH",files=hashes,dataset=str(P.relative_to(ROOT)),
        acceptance=accepted,holdout_outcomes_accessed=False,production_approved=False,historical_holdout_pristine=False,
        parent_release_sha256=digest(OLD/"release.json"),corporate_action_basis=CFG["corporate_action_basis"],
        repaired_single_issuer_history_fully_merged=True,all61_factors_recomputed=True,all_six_labels_recomputed=True))
    print("Full new dataset frozen",len(hashes),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=("raw","factors","labels","audit","prepare","freeze","all"));args=parser.parse_args()
    if (P/"release.json").exists():raise RuntimeError("Immutable release exists; choose a new version")
    stages=["raw","factors","labels","audit","prepare","freeze"] if args.stage=="all" else [args.stage]
    for stage in stages:
        if stage=="labels":endpoint_stage()
        elif stage=="audit":
            from audit_audited_data_v48 import run
            run()
        else:globals()[stage]()
