"""Recover only XGBoost receipts whose numerical artifacts predate a NaN-sentinel JSON failure."""
import argparse,fcntl,json,time
from pathlib import Path
import joblib,numpy as np,pandas as pd
from quant_research.strict_integrity import require,sha256,verify_files
from quant_research.model_metadata_v82 import normalize_native_marker
from quant_research.research_review import freeze_plan
from train_modular_v82 import context,identifier
from build_factors_v82 import B,ROOT,save

def register():
    plan=json.loads((B/"fit_plan.json").read_text())
    require(plan["source_sha256"]==sha256(ROOT/"scripts/train_modular_v82.py"),"Numerical trainer changed")
    freeze_plan(B/"metadata_adapter_plan.json",dict(original_fit_plan_sha256=sha256(B/"fit_plan.json"),
        numerical_trainer_sha256=plan["source_sha256"],
        adapter_sha256=sha256(ROOT/"src/quant_research/model_metadata_v82.py"),
        safe_entry_sha256=sha256(ROOT/"scripts/train_metadata_safe_v82.py"),recovery_source_sha256=sha256(__file__),
        reason="XGBoost get_params() missing=NaN is a native sentinel, not a nonfinite observation or metric; strict original JSON rejected receipts after model/prediction/IC completion.",
        change="Typed native sentinel metadata only. Numerical training, sampling, windows, parameters and prediction files unchanged.",
        seconds_recovery="Original monotonic timing unavailable; null explicitly retained, never invented.",
        original_failure_preserved=True,model_strategy_holdout_accessed=False))
    return [t for t in plan["tasks"] if t["model"]=="xgb"]

def run_once():
    tasks=register();c=None;recovered=[];pending=[]
    lock=(B/".metadata_recovery.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
    pools=json.loads((B/"selections.json").read_text())["pools"]
    for t in tasks:
        folder=B/"fits"/identifier(t);receipt=folder/"receipt.json"
        if receipt.exists():continue
        artifacts=[folder/n for n in ["model.joblib","prediction.npy","daily_ic.csv"]]
        if not all(p.exists() and p.stat().st_size for p in artifacts) or time.time()-max(p.stat().st_mtime for p in artifacts)<20:
            pending.append(identifier(t));continue
        before=[p.stat().st_mtime_ns for p in artifacts]
        model=joblib.load(artifacts[0]);parameters=model.get_params()
        require(isinstance(parameters.get("missing"),float) and np.isnan(parameters["missing"]),"Unexpected nonfinite parameter failure")
        try:json.dumps(parameters,allow_nan=False)
        except ValueError:pass
        else:raise ValueError("Receipt recovery not justified by native sentinel serialization")
        require(model.get_booster().num_boosted_rounds()==300,"Incomplete XGBoost training")
        c=context() if c is None else c
        cols=pools[t["pool"]];require(model.n_features_in_==len(cols),"Recovered feature schema mismatch")
        label=t["label"];cut=f'{t["cut"]}-01-01';y=c["y"][label]
        ix=np.flatnonzero((c["dates"]>=np.datetime64("2010-01-01"))&(c["dates"]<np.datetime64(cut))&
             ~np.isnat(c["known"])&(c["known"]<np.datetime64(cut))&np.isfinite(y[:,0]))
        first=int(np.searchsorted(c["dates"],np.datetime64(cut)));last=len(c["dates"])
        prediction=np.load(artifacts[1],mmap_mode="r")
        require(len(prediction)==last-first,"Recovered prediction boundary mismatch")
        for i in range(0,len(prediction),200000):require(np.isfinite(prediction[i:i+200000]).all(),"Recovered nonfinite forecast")
        daily=pd.read_csv(artifacts[2])
        expected_days=c["day_dates"][c["day_dates"]>=np.datetime64(cut)]
        require(len(daily)==len(expected_days) and np.array_equal(pd.to_datetime(daily.date).to_numpy("datetime64[ns]"),expected_days),"IC artifact not complete")
        require(before==[p.stat().st_mtime_ns for p in artifacts],"Artifacts changed during recovery")
        r=dict(task=t,first=first,last=last,factors=len(cols),train_rows=len(ix),last_known=str(c["known"][ix].max()),
          daily_ic=float(daily.ic.mean()),seconds=None,parameters=parameters,certificate=None,
          source_sha256=sha256(ROOT/"scripts/train_modular_v82.py"),selection_sha256=sha256(B/"selections.json"),
          holdout_accessed=False,files={p.name:sha256(p) for p in artifacts},
          metadata_recovery=dict(source_sha256=sha256(__file__),plan_sha256=sha256(B/"metadata_adapter_plan.json"),
              numerical_artifacts_reused=True,original_error="Out of range float values are not JSON compliant: nan",
              timing_status="Unavailable after original writer failure",diagnostic="Daily IC mean reconstructed from original CSV"))
        normalize_native_marker(r);save(receipt,r)
        recovered.append(identifier(t));print("Recovered metadata",identifier(t),flush=True)
    record=dict(recovered_this_call=recovered,pending_artifacts=pending,expected_xgb_cases=len(tasks),holdout_accessed=False)
    save(B/"metadata_recovery_progress.json",record);return record

if __name__=="__main__":run_once()
