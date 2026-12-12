"""Independent saved-model and raw-ledger verification of every registered V82 result."""
import argparse,json,multiprocessing
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import joblib,numpy as np,pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from quant_research.strict_integrity import require,sha256,verify_files
from quant_research.account_audit_v77 import reconcile,metrics
from quant_research.model_audit_v76 import replay_bootstrap,linear_certificate
from audit_remaining_v77 import readflows
from train_modular_v82 import context,identifier,load_stats
from build_factors_v82 import B,P,save
from quant_research.research_review import freeze_plan
from quant_research.nonparametric_audit_v82 import certificate as factor_certificate
CACHED_FITS={}

def fit_one(t):
    c=context();path=B/"fits"/identifier(t);r=json.loads((path/"receipt.json").read_text())
    require(t==r["task"] and not r["holdout_accessed"],"Fit task differs")
    require(r["source_sha256"]==sha256(Path(__file__).with_name("train_modular_v82.py")) and
            r["selection_sha256"]==sha256(B/"selections.json"),"Fit provenance differs")
    verify_files(path,r["files"],workers=1)
    cached=CACHED_FITS.get(identifier(t))
    if cached and cached["receipt_sha256"]==sha256(path/"receipt.json"):
        require(cached["source_sha256"]==sha256(__file__) and cached["status"]=="PASS","Cached independent audit source differs")
        return cached
    cut=str(t["cut"]) if isinstance(t["cut"],str) else f'{t["cut"]}-01-01'
    y=c["y"][t["label"]];yc=["raw","median","z","rank"].index(t["y"])
    train=(c["dates"]>=np.datetime64(t.get("start","2010-01-01")))&(c["dates"]<np.datetime64(cut))&\
          ~np.isnat(c["known"])&(c["known"]<np.datetime64(cut))&np.isfinite(y[:,0])
    ix=np.flatnonzero(train)
    require(len(ix)==r["train_rows"] and str(c["known"][ix].max())==r["last_known"],"Training mask differs")
    pools=json.loads((B/"selections.json").read_text())["pools"];names=pools[t["pool"]]
    cols=[c["names"].index(n) for n in names];model=joblib.load(path/"model.joblib")
    saved=np.load(path/"prediction.npy",mmap_mode="r")
    first,last=r["first"],r["last"]
    require(len(saved)==last-first and first==np.searchsorted(c["dates"],np.datetime64(cut)) and
            last==np.searchsorted(c["dates"],np.datetime64(t.get("end","2025-01-01"))),"Forecast row boundaries")
    fit_certificate=None
    if isinstance(model,dict):
        stats=load_stats(t["x"] if "coefficients" in model else "rank",t["label"])
        mask=(c["day_dates"]>=np.datetime64(t.get("start","2010-01-01")))&(c["day_dates"]<np.datetime64(cut))&\
             (c["day_known"]<np.datetime64(cut))&(stats["counts"]>0)
        if "coefficients" in model:
            ci=np.r_[0,np.asarray(cols)+1];gram=stats["gram"][mask].mean(0)[np.ix_(ci,ci)]
            rhs=stats["cross"][mask].mean(0)[ci,yc]
            if t["model"]=="ols":
                coef=model["coefficients"];gradient=gram@coef-rhs
                require(np.max(abs(gradient))<1e-7,"Direct-SVD training normal residual differs")
                fit_certificate=dict(normal_residual=float(np.max(abs(gradient))))
            else:
                fit_certificate=linear_certificate(gram,rhs,model["coefficients"],t["model"],raw=t["x"]=="raw")
                if np.isposinf(fit_certificate["condition"]):
                    fit_certificate["condition"]=None
                    fit_certificate["condition_status"]="Singular unregularized Gram; finite penalized objective independently certified"
        else:
            # Original trainer normalizes w=ic in place for *_ic. Its saved
            # training_ic is therefore normalized, while *_equal keeps raw IC.
            # Do not mutate completed models. Publish the independent raw IC
            # with an explicit field convention and certify actual weights.
            fit_certificate=factor_certificate(stats["ic"][mask][:,cols],model,t["model"].endswith("equal"))
    elif t["model"]=="xgb":
        require(model.get_booster().num_boosted_rounds()==300 and np.isnan(model.get_params()["missing"]),"XGBoost native schema")
        require(r["parameters"]["missing"]=="NaN" and r.get("native_parameter_markers"),"XGBoost native marker metadata")
    elif t["model"]=="catboost":require(model.tree_count_==240,"CatBoost tree count differs")
    elif t["model"]=="gbdt":require(model.n_iter_==240 and not model.early_stopping,"GBDT stopping policy differs")
    root_errors=[]
    if t["model"] in ["rf","extratrees"]:
        dates=c["dates"][ix];_,counts=np.unique(dates,return_counts=True)
        weights=np.repeat(len(ix)/(len(counts)*counts),counts)
        require(model._n_samples==len(ix) and np.allclose(model._sample_weight,weights,atol=0,rtol=2e-14),"Stored sampling weights differ")
        require(model.n_features_in_==len(cols) and model.max_features==min(30,len(cols)) and model.max_depth==12 and
                model.min_samples_leaf==256 and len(model.estimators_)==128 and model.max_samples==.1,"Forest controls differ")
        for k in [0,127]:
            tree=model.estimators_[k]
            ref=replay_bootstrap(weights,y[ix,yc],tree.random_state,model._n_samples_bootstrap)
            error=abs(ref["mean"]-tree.tree_.value[0,0,0]);root_errors.append(error)
            require(error<2e-12 and ref["unique"]==tree.tree_.n_node_samples[0],"Bootstrap roots differ")
    maximum=0.;checked=0
    with threadpool_limits(limits=2):
        for start in range(first,last,100000):
            end=min(start+100000,last)
            kind="z" if t["model"].startswith("z_") else t["x"]
            x=c["x"][kind][start:end][:,cols]
            if isinstance(model,dict):
                if "weights" in model:actual=x.astype(float)@model["weights"]
                else:actual=x.astype(float)@model["coefficients"][1:]+model["coefficients"][0]
            else:actual=model.predict(x)
            actual=np.asarray(actual,dtype="float32")
            reference=np.asarray(saved[start-first:end-first],float)
            error=float(np.max(abs(actual.astype(float)-reference),initial=0))
            tolerance=max(2e-10,float(np.max(abs(reference),initial=0))*4*np.finfo(np.float32).eps)
            require(error<=tolerance,"Saved model/forecast mismatch beyond float32 replay tolerance")
            maximum=max(maximum,error);checked+=len(actual)
    # Diagnose the gap between a full-market IC and the pool the account can buy.
    adv_column=c["names"].index("amount_mean_20d")
    liquid=[]
    for s in c["slices"]:
        if s.start<first or s.stop>last:continue
        pp=np.asarray(saved[s.start-first:s.stop-first],float);yy=y[s,0]
        eligible=c["x"]["raw"][s,adv_column]>=5e7
        valid=eligible&np.isfinite(yy)
        if valid.sum()<30 or np.ptp(pp[valid])==0:continue
        liquid.append(float(np.corrcoef(rankdata(pp[valid]),rankdata(yy[valid]))[0,1]))
    result=dict(task=t,status="PASS",checked_predictions=checked,maximum_error=maximum,bootstrap_roots=len(root_errors),
                max_bootstrap_error=max(root_errors,default=0),liquid_rank_ic=float(np.mean(liquid)) if liquid else None,
                liquid_ic_days=len(liquid),fit_certificate=fit_certificate,receipt_sha256=sha256(path/"receipt.json"),source_sha256=sha256(__file__))
    save(B/"fit_audit"/(identifier(t)+".json"),result)
    return result

def account_one(s):
    controls=np.array([s["stock_cap"],s["beta_cap"],s["turnover_cost"],s["resize_band"],s["adv_floor_cny"],s.get("participation",.05),s.get("impact_coefficient",.5)],float)
    require(np.isfinite(controls).all() and 0<s["stock_cap"]<=1 and s["turnover_cost"]>=0 and
            s.get("participation",.05)>0 and s.get("impact_coefficient",.5)>=0,"Invalid registered portfolio/execution control")
    folder=B/"physical/accounts"/s["id"];r=json.loads((folder/"receipt.json").read_text())
    require(r["spec"]==s,"Account spec changed");verify_files(folder,r["files"],workers=1)
    frames={k:pd.read_parquet(folder/f"{k}.parquet") for k in ["nav","positions","fills","claims","sleeves"]}
    err=reconcile(frames["nav"],frames["positions"],frames["fills"],frames["claims"],readflows(folder),frames["sleeves"])
    stat=metrics(frames["nav"].nav,frames["nav"].trade_date)
    for k,v in stat.items():
        require((v is None and r["result"][k] is None) or (v is not None and abs(v-r["result"][k])<2e-9),"Performance formula differs: "+k)
    nav=frames["nav"];fills=frames["fills"]
    require(nav.short_weight.eq(0).all() and nav.borrow_fee.eq(0).all() and (frames["positions"].shares>=0).all(),"Unintended short")
    if len(fills):
        cap=fills.groupby(["trade_date","security_id"]).agg(shares=("shares","sum"),volume=("window_volume","first"))
        require((cap.shares<=np.floor(.05*cap.volume)).all(),"Capacity exceeded")
    reproduction=None
    if s["variant82"]=="control":
        old_id=f'research81__{s["label"]}__{s["cut"][:4]}__control__d12'
        old=pd.read_parquet(P/"replay_f64/accounts"/old_id/"nav.parquet")
        require(nav.trade_date.equals(old.trade_date),"Control calendar differs")
        columns=["nav","cash","return","fees","slippage","overnight_pnl","intraday_pnl","corporate_action_pnl"]
        reproduction=float(abs(nav[columns].to_numpy()-old[columns].to_numpy()).max())
        require(reproduction<1e-5,"Control failed to reproduce")
    resolved=dict(label=s["label"],model_families=s.get("families",[s["family"]] if "family" in s else
                   ["rf","extratrees"] if s["signal_source"]=="control" else []),
                  input=s.get("input","rank"),target=s.get("target","median"),allocation=s["allocation"],
                  training_policy=s.get("training_policy","static"),test_months=s.get("test_months"))
    result=dict(status="PASS",id=s["id"],ledger_max_error=max(err.values()),control_max_error=reproduction,resolved_protocol=resolved,
                receipt_sha256=sha256(folder/"receipt.json"),result=r["result"])
    save(B/"account_audit"/(s["id"]+".json"),result)
    return result

def model_contracts():
    c=context();days=0
    for i,s in enumerate(c["slices"]):
        known=c["known"][s];first=c["day_known"][i]
        require(np.all((known==first)|(np.isnat(known)&np.isnat(first))),"Per-row and daily label maturity differ")
        days+=1
    errors=[]
    for label in ["close5d","open5d"]:
        for year in range(2020,2025):
            cut=f"{year}-01-01"
            base=dict(label=label,cut=year,pool="prune90",model="ridge",x="rank",y="median",stage="pool")
            adaptive=dict(base,cut=cut,stage="adaptive",start="2010-01-01",end=f"{year}-07-01",policy="expanding")
            p=B/"fits"/identifier(base);q=B/"fits"/identifier(adaptive)
            a=joblib.load(p/"model.joblib")["coefficients"];b=joblib.load(q/"model.joblib")["coefficients"]
            error=float(np.max(abs(a-b)));require(error<1e-12,"Same-cut static/expanding Ridge differs")
            errors.append(error)
    # A separate covariance implementation checks the vectorized IC statistics.
    ic_errors=[]
    for label in ["close5d","open5d"]:
        stats=load_stats("rank",label)
        for i in [0,len(c["slices"])//3,2*len(c["slices"])//3]:
            s=c["slices"][i];y=c["y"][label][s,0];ok=np.isfinite(y)
            x=rankdata(c["x"]["rank"][s][ok].astype(float),axis=0)
            yy=rankdata(y[ok]);reference=np.corrcoef(np.column_stack([x,yy]),rowvar=False)[-1,:-1]
            actual=stats["ic"][i]
            require(np.array_equal(np.isfinite(reference),np.isfinite(actual)),"IC constant/missing convention differs")
            valid=np.isfinite(reference);error=float(np.max(abs(reference[valid]-actual[valid]),initial=0))
            require(error<1e-12,"Training IC formula differs")
            ic_errors.append(error)
    save(B/"model_contracts_acceptance.json",dict(status="PASS",maturity_days=days,static_adaptive_pairs=10,
         coefficient_max_error=max(errors),independent_ic_crosssections=len(ic_errors),independent_ic_max_error=max(ic_errors),holdout_accessed=False))

def main(stage,workers,partial=False):
    freeze_plan(B/"independent_audit_plan.json",dict(source_sha256=sha256(__file__),
        nonparametric_helper_sha256=sha256(Path(__file__).parents[1]/"src/quant_research/nonparametric_audit_v82.py"),
        fit_plan_sha256=sha256(B/"fit_plan.json"),physical_plan_sha256=sha256(B/"physical_plan.json"),
        scope="Every registered model and account; independent formulas, forecasts, weights and raw ledgers.",
        holdout_accessed=False))
    if stage=="models":
        plan=json.loads((B/"fit_plan.json").read_text());jobs=plan["tasks"];context();model_contracts();func=fit_one
        if partial:
            jobs=[t for t in jobs if (B/"fits"/identifier(t)/"receipt.json").exists()]
            require(len(jobs)<len(plan["tasks"]),"Use full audit once all models are complete")
            freeze_plan(B/"partial_model_audit_inventory.json",dict(tasks=jobs,source_sha256=sha256(__file__),holdout_accessed=False))
        elif (B/"partial_model_audit_acceptance.json").exists():
            previous=json.loads((B/"partial_model_audit_acceptance.json").read_text())
            require(previous["source_sha256"]==sha256(__file__) and previous["status"]=="PARTIAL_AUDIT_COMPLETE","Partial audit provenance differs")
            verify_files(B,previous["files"])
            for name in previous["files"]:
                result=json.loads((B/name).read_text());CACHED_FITS[identifier(result["task"])]=result
    else:
        plan=json.loads((B/"physical_plan.json").read_text());jobs=plan["specs"];func=account_one
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("fork")) as pool:
        rows=[]
        for f in as_completed([pool.submit(func,t) for t in jobs]):
            rows.append(f.result())
            if len(rows)%20==0:print("Audited",stage,len(rows),"/",len(jobs),flush=True)
    if partial:
        freeze_plan(B/"partial_model_audit_acceptance.json",dict(status="PARTIAL_AUDIT_COMPLETE",checked=len(rows),
            files={str((Path("fit_audit")/(identifier(r["task"])+".json"))):sha256(B/"fit_audit"/(identifier(r["task"])+".json")) for r in rows},
            holdout_accessed=False,source_sha256=sha256(__file__)))
    else:
        save(B/f"audit_{stage}_acceptance.json",dict(status="PASS",planned=len(jobs),checked=len(rows),results=rows,
             holdout_accessed=False,source_sha256=sha256(__file__)))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["models","accounts"]);p.add_argument("--workers",type=int,default=12)
    p.add_argument("--partial-completed",action="store_true")
    a=p.parse_args();require(not a.partial_completed or a.stage=="models","Partial account audit not supported")
    main(a.stage,a.workers,a.partial_completed)
