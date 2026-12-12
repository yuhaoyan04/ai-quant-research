"""Fixed selected-strategy execution stress, excluded from candidate selection."""
import argparse,json,multiprocessing,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from quant_research.strict_integrity import require,sha256,verify_files
from quant_research.research_review import freeze_plan
from quant_research.account_audit_v77 import reconcile,metrics
from audit_remaining_v77 import readflows
from build_factors_v82 import B,P,ROOT,save

SCENARIOS={"impact_double":{"impact_coefficient":1.0},"capacity_one_percent":{"participation":.01}}
S=B/"execution_stress"

def register():
    freeze_plan(B/"execution_stress_plan.json",dict(source_sha256=sha256(__file__),
        physical_plan_sha256=sha256(B/"physical_plan.json"),scenarios=SCENARIOS,
        scope="All five cuts and both labels for the selected candidate, after unchanged primary selection.",
        no_candidate_promotion_from_stress=True,unchanged_signals_targets=True,
        parent_reuse="If control selected, independently audit all 20 hash-sealed V81 stress accounts; otherwise execute 20 new accounts.",
        holdout_accessed=False))

def audit_case(s,folder):
    r=json.loads((folder/"receipt.json").read_text())
    require(r["spec"]==s,"Stress account spec mismatch");verify_files(folder,r["files"],workers=1)
    frames={k:pd.read_parquet(folder/f"{k}.parquet") for k in ["nav","positions","fills","claims","sleeves"]}
    e=reconcile(frames["nav"],frames["positions"],frames["fills"],frames["claims"],readflows(folder),frames["sleeves"])
    nav=frames["nav"];f=frames["fills"]
    require(pd.to_datetime(nav.trade_date).max()<pd.Timestamp("2025-01-01"),"Stress crossed frozen boundary")
    require(nav.short_weight.eq(0).all() and nav.borrow_fee.eq(0).all() and (frames["positions"].shares>=0).all(),"Stress introduced short")
    if len(f):
        cap=f.groupby(["trade_date","security_id"]).agg(shares=("shares","sum"),volume=("window_volume","first"))
        require((cap.shares<=np.floor(s.get("participation",.05)*cap.volume)).all(),"Stress capacity violation")
    stat=metrics(nav.nav,nav.trade_date)
    for k,v in stat.items():require((v is None and r["result"][k] is None) or (v is not None and abs(v-r["result"][k])<2e-9),"Stress metric mismatch")
    return dict(status="PASS",id=s["id"],label=s["label"],cut=s["cut"],scenario=s["execution_scenario"],
        ledger_max_error=max(e.values()),receipt_path=str((folder/"receipt.json").relative_to(ROOT)),
        receipt_sha256=sha256(folder/"receipt.json"),result=r["result"])

def one(s):
    import replay_modular_v82 as replay
    r=replay.one(s);require(r["status"]=="AUDITED","Stress failure retained: "+str(r))
    return audit_case(s,S/"physical/accounts"/s["id"])

def main(workers=12):
    register();selected=json.loads((B/"selection.json").read_text())["selected"]
    S.mkdir(exist_ok=True);rows=[]
    if selected=="control":
        specs=[s for s in json.loads((P/"replay_plan.json").read_text())["specs"] if s["execution_scenario"] in SCENARIOS]
        require(len(specs)==20,"Missing sealed control stress inventory")
        freeze_plan(S/"resolved_plan.json",dict(selected=selected,specs=specs,mode="hash-sealed-parent-reuse",selection_sha256=sha256(B/"selection.json")))
        parent=json.loads((P/"delivery_release.json").read_text())["files"]
        for s in specs:
            folder=P/"replay_f64/accounts"/s["id"];name=str((folder/"receipt.json").relative_to(ROOT))
            require(sha256(folder/"receipt.json")==parent[name],"Parent stress receipt changed")
            rows.append(audit_case(s,folder))
    else:
        specs=[]
        for template in json.loads((B/"physical_plan.json").read_text())["specs"]:
            if template["variant82"]!=selected:continue
            for name,overrides in SCENARIOS.items():
                specs.append(dict(template,**overrides,id=template["id"]+"__stress__"+name,execution_scenario=name))
        require(len(specs)==20,"Selected paired stress inventory incomplete")
        freeze_plan(S/"resolved_plan.json",dict(selected=selected,specs=specs,mode="new-physical-ledgers",selection_sha256=sha256(B/"selection.json")))
        import replay_modular_v82 as replay
        replay.setup();parent=replay.BOOK.physical.P;destination=S/"physical"
        (destination/"inputs").mkdir(parents=True,exist_ok=True)
        for p in (parent/"inputs").iterdir():
            if p.is_file() and not (destination/"inputs"/p.name).exists():shutil.copyfile(p,destination/"inputs"/p.name)
        shutil.copyfile(parent/"snapshot.json",destination/"parent_snapshot.json")
        freeze_plan(destination/"snapshot.json",dict(parent_snapshot_path=str((parent/"snapshot.json").relative_to(ROOT)),
            parent_snapshot_sha256=sha256(parent/"snapshot.json"),parent_snapshot_archive="parent_snapshot.json",
            implementation_sha256={str(Path(__file__).relative_to(ROOT)):sha256(__file__)},holdout_accessed=False))
        replay.BOOK.physical.P=destination
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("fork")) as pool:
            for f in as_completed([pool.submit(one,s) for s in specs]):
                rows.append(f.result());save(S/"progress.json",dict(completed=len(rows),planned=20))
    pd.DataFrame([dict(label=r["label"],cut=r["cut"],scenario=r["scenario"],**{k:r["result"][k] for k in ["sharpe","cagr","calmar","max_drawdown","annual_turnover","mean_gross"]}) for r in rows]).to_csv(S/"results.csv",index=False)
    save(B/"execution_stress_acceptance.json",dict(status="PASS",checked=len(rows),selected=selected,rows=rows,source_sha256=sha256(__file__),holdout_accessed=False))
    print("Execution stress accepted",selected,len(rows),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--register-only",action="store_true");p.add_argument("--workers",type=int,default=12)
    a=p.parse_args();register() if a.register_only else main(a.workers)
