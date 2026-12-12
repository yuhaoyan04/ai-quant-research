"""Registered factor/transform/model panel. All selection is pre-2020, never future Y."""
import argparse, json, time, multiprocessing, os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256, verify_files
from quant_research.research_review import freeze_plan
from quant_research.factor_pool_selection import select
from quant_research.model_audit_v76 import training_rows, equal_date_weights, linear_certificate
from quant_research.close1d_baselines import spearman_columns
from quant_research.local_cache_v82 import local_copy
from research_end_to_end_v51 import linear_coefficients
from build_factors_v82 import B, P, save

C={}

def context():
    if not C:
        m=json.loads((B/"inputs/manifest.json").read_text())
        accepted=json.loads((B/"factor_acceptance.json").read_text())["files"]
        parent=json.loads((P/"delivery_release.json").read_text())["files"]
        keys=pd.read_parquet(P/"inputs/keys.parquet")
        d=keys.trade_date.to_numpy("datetime64[ns]")
        require(d.max()<np.datetime64("2025-01-01"),"Boundary")
        cuts=np.r_[0,np.flatnonzero(d[1:]!=d[:-1])+1,len(d)]
        C.update(names=m["factor_columns"],keys=keys,dates=d,known=keys.known5.to_numpy("datetime64[ns]"),
                 slices=[slice(a,b) for a,b in zip(cuts[:-1],cuts[1:])],day_dates=d[cuts[:-1]],
                 day_known=keys.known5.to_numpy("datetime64[ns]")[cuts[:-1]],
                 x={k:np.load(local_copy(B/f"inputs/{k}.npy",accepted[f"inputs/{k}.npy"]),mmap_mode="r") for k in ["raw","rank","z"]},
                 y={k:np.load(local_copy(P/f"inputs/{k}.npy",parent[str((P/f"inputs/{k}.npy").relative_to(ROOT))]),mmap_mode="r") for k in ["close5d","open5d"]})
    return C

def select_pools():
    if (B/"selections.json").exists(): return
    a=json.loads((B/"factor_acceptance.json").read_text());verify_files(B,a["files"])
    c=context();catalog=json.loads((B/"factor_catalog.json").read_text())["computed"]
    coverage=pd.read_csv(B/"factor_coverage.csv").query("year<2020").groupby("name")[["finite","rows"]].sum()
    cov=(coverage.finite/coverage.rows).to_dict()
    matrix=np.load(B/"training_correlations.npz")["correlation"]
    pools={"base61":c["names"][:61],"full":c["names"]}
    detail={}
    for threshold in [.90,.98]:
        result=select(catalog,cov,c["names"],matrix,minimum_coverage=.8,maximum_correlation=threshold)
        key=f"prune{int(threshold*100)}"
        pools[key]=result["selected"];detail[key]=result
    save(B/"selections.json",dict(pools=pools,detail=detail,training_end_exclusive="2020-01-01",
          uses_outcomes=False,source_sha256=sha256(B/"factor_acceptance.json")))
    rows=[]
    for j,n in enumerate(c["names"]):
        if j<61: continue
        k=int(np.argmax(abs(matrix[j,:61])))
        rows.append(dict(name=n,training_coverage=cov[n],closest_base=c["names"][k],max_abs_base_rank_corr=float(abs(matrix[j,k]))))
    pd.DataFrame(rows).sort_values("max_abs_base_rank_corr").to_csv(B/"incremental_factor_diversity.csv",index=False)
    print("Pools",{k:len(v) for k,v in pools.items()},flush=True)

def load_stats(kind,label):
    path=B/f"statistics/{kind}_{label}.npz"
    r=json.loads(path.with_suffix(".json").read_text())
    return np.load(local_copy(path,r["sha256"]))

def stats_one(task):
    xname,label=task;c=context()
    path=B/f"statistics/{xname}_{label}.npz"
    receipt=path.with_suffix(".json")
    if receipt.exists():
        r=json.loads(receipt.read_text());require(sha256(path)==r["sha256"],"Changed statistics");return r
    nd,nf=len(c["slices"]),len(c["names"])
    grams=np.zeros((nd,nf+1,nf+1));cross=np.zeros((nd,nf+1,4));counts=np.zeros(nd,int);ic=np.full((nd,nf),np.nan)
    with threadpool_limits(limits=4):
        for i,s in enumerate(c["slices"]):
            y=c["y"][label][s];ok=np.isfinite(y[:,0]);counts[i]=ok.sum()
            if not counts[i]:continue
            x=np.column_stack([np.ones(counts[i]),c["x"][xname][s][ok].astype(float)])
            grams[i]=x.T@x/counts[i];cross[i]=x.T@y[ok]/counts[i]
            if xname=="rank":ic[i]=spearman_columns(x[:,1:],y[ok,0],30)
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez(path,gram=grams,cross=cross,counts=counts,ic=ic)
    r=dict(x=xname,label=label,days=nd,sha256=sha256(path),source_sha256=sha256(__file__))
    save(receipt,r);print("Statistics",task,flush=True);return r

def tasks():
    jobs=[]
    # The same X/Y/maturity/cuts across pools.
    for label in ["close5d","open5d"]:
        for cut in range(2020,2025):
            for pool in ["base61","full","prune90","prune98"]:
                for model in ["ridge","lasso","elasticnet","rank_equal","rank_ic","z_equal","z_ic"]:
                    jobs.append(dict(label=label,cut=cut,pool=pool,model=model,x="rank",y="median",stage="pool"))
            jobs.append(dict(label=label,cut=cut,pool="prune90",model="ols",x="rank",y="median",stage="pool"))
            # Paired X and Y ablations on both small and broad pruned pools.
            for pool in ["base61","prune90"]:
                for x in ["raw","z"]:
                    jobs.append(dict(label=label,cut=cut,pool=pool,model="ridge",x=x,y="median",stage="x"))
                for y in ["raw","z","rank"]:
                    jobs.append(dict(label=label,cut=cut,pool=pool,model="ridge",x="rank",y=y,stage="y"))
            # More features without inflating per-node forest search (30 compared variables).
            for pool in ["full","prune98"]:
                for model in ["rf","extratrees","xgb","gbdt","catboost"]:
                    jobs.append(dict(label=label,cut=cut,pool=pool,model=model,x="rank",y="median",stage="tree"))
    for label in ["close5d","open5d"]:
        for day in pd.date_range("2020-01-01","2024-12-01",freq="MS"):
            months=6 if day.month in [1,7] else 3 if day.month in [4,10] else 1
            end=min(day+pd.DateOffset(months=months),pd.Timestamp("2025-01-01"))
            for years in [None,5,8]:
                start=pd.Timestamp("2010-01-01") if years is None else day-pd.DateOffset(years=years)
                jobs.append(dict(label=label,cut=str(day.date()),pool="prune90",model="ridge",x="rank",y="median",
                     stage="adaptive",start=str(start.date()),end=str(end.date()),policy="expanding" if years is None else f"rolling{years}"))
    return jobs

def identifier(t):
    return "__".join(str(t[k]) for k in ["label","cut","pool","model","x","y","stage"])+("__"+t["policy"] if "policy" in t else "")

def register_plan():
    freeze_plan(B/"fit_plan.json",dict(tasks=tasks(),source_sha256=sha256(__file__),
        protocol_sha256=sha256(ROOT/"config/research_v82.yaml"),factor_receipt_sha256=sha256(B/"factor_acceptance.json"),
        implementation_sha256={str(p.relative_to(ROOT)):sha256(p) for p in [
            ROOT/"src/quant_research/local_cache_v82.py",ROOT/"scripts/research_end_to_end_v51.py",
            ROOT/"src/quant_research/model_audit_v76.py"]}))

def one(t):
    c=context();folder=B/"fits"/identifier(t);folder.mkdir(parents=True,exist_ok=True)
    if (folder/"receipt.json").exists():
        r=json.loads((folder/"receipt.json").read_text());verify_files(folder,r["files"],workers=1)
        require(r["task"]==t and r["source_sha256"]==sha256(__file__),"Changed fit")
        return r
    pools=json.loads((B/"selections.json").read_text())["pools"]
    cols=[c["names"].index(n) for n in pools[t["pool"]]]
    label=t["label"];cut=str(t["cut"]) if isinstance(t["cut"],str) else f'{t["cut"]}-01-01';y=c["y"][label];ycol=["raw","median","z","rank"].index(t["y"])
    ix=training_rows(c["dates"],c["known"],y[:,0],t.get("start","2010-01-01"),cut)
    first=int(np.searchsorted(c["dates"],np.datetime64(cut)));last=int(np.searchsorted(c["dates"],np.datetime64(t.get("end","2025-01-01"))))
    require(c["known"][ix].max()<np.datetime64(cut),"Immature target")
    selected=(c["day_dates"]>=np.datetime64(t.get("start","2010-01-01")))&(c["day_dates"]<np.datetime64(cut))&(c["day_known"]<np.datetime64(cut))
    tic=time.monotonic();name=t["model"];certificate=None
    with threadpool_limits(limits=4):
        if name=="ols":
            from scipy.linalg import lstsq
            design=np.column_stack([np.ones(len(ix)),c["x"][t["x"]][ix][:,cols].astype(float)])
            root=np.sqrt(equal_date_weights(c["dates"][ix]))
            design*=root[:,None]
            coef,_,rank,singular=lstsq(design,y[ix,ycol]*root,cond=1e-8,lapack_driver="gelsd")
            del design,root
            model=dict(coefficients=coef,columns=cols,rank=int(rank),singular_values=singular)
            params=dict(loss="equal-date MSE",solver="direct weighted design SVD",rcond=1e-8)
            pred=np.empty(last-first)
            for start in range(first,last,100000):
                end=min(start+100000,last)
                pred[start-first:end-first]=c["x"][t["x"]][start:end][:,cols].astype(float)@coef[1:]+coef[0]
        elif name in ["ridge","lasso","elasticnet"]:
            stats=load_stats(t["x"],label)
            mask=selected&(stats["counts"]>0);ci=np.r_[0,np.asarray(cols)+1]
            gram=stats["gram"][mask].mean(0)[np.ix_(ci,ci)]
            rhs=stats["cross"][mask].mean(0)[ci,ycol]
            coef,iterations=linear_coefficients(gram,rhs,name,raw=t["x"]=="raw")
            certificate=linear_certificate(gram,rhs,coef,name,raw=t["x"]=="raw")
            model=dict(coefficients=coef,iterations=iterations,columns=cols)
            pred=np.empty(last-first)
            for start in range(first,last,100000):
                end=min(start+100000,last)
                pred[start-first:end-first]=c["x"][t["x"]][start:end][:,cols].astype(float)@coef[1:]+coef[0]
            params=dict(loss="equal-date MSE",ridge_alpha=.01,l1_alpha=2e-5,elasticnet_alpha=4e-5,l1_ratio=.5)
        elif name in ["rank_equal","rank_ic","z_equal","z_ic"]:
            stats=load_stats("rank",label)
            mask=selected&(stats["counts"]>0)
            ic=np.nan_to_num(np.nanmean(stats["ic"][mask][:,cols],axis=0))
            w=np.sign(ic) if name.endswith("equal") else ic
            w/=max(abs(w).sum(),1e-30)
            kind="rank" if name.startswith("rank") else "z"
            pred=np.empty(last-first)
            for start in range(first,last,100000):
                end=min(start+100000,last)
                pred[start-first:end-first]=c["x"][kind][start:end][:,cols].astype(float)@w
            model=dict(weights=w,training_ic=ic,columns=cols);params=dict(sign_source="mature training targets only")
        else:
            if name=="xgb":
                from xgboost import XGBRegressor
                model=XGBRegressor(n_estimators=300,max_depth=5,learning_rate=.035,min_child_weight=256,
                     subsample=.75,colsample_bytree=.8,reg_lambda=100,tree_method="hist",max_bin=128,
                     objective="reg:squarederror",random_state=42,n_jobs=4)
            elif name=="gbdt":
                from sklearn.ensemble import HistGradientBoostingRegressor
                model=HistGradientBoostingRegressor(max_iter=240,max_leaf_nodes=31,max_depth=6,
                     learning_rate=.04,min_samples_leaf=256,l2_regularization=1,early_stopping=False,random_state=42)
            elif name=="catboost":
                from catboost import CatBoostRegressor
                model=CatBoostRegressor(iterations=240,depth=6,learning_rate=.04,l2_leaf_reg=100,
                    loss_function="RMSE",bootstrap_type="Bernoulli",subsample=.75,random_seed=42,
                    thread_count=4,verbose=False,allow_writing_files=False)
            else:
                from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor
                klass=RandomForestRegressor if name=="rf" else ExtraTreesRegressor
                model=klass(n_estimators=128,max_depth=12,min_samples_leaf=256,max_features=min(30,len(cols)),
                     bootstrap=True,max_samples=.1,random_state=42,n_jobs=4)
            model.fit(np.asarray(c["x"][t["x"]][ix][:,cols]),y[ix,ycol],sample_weight=equal_date_weights(c["dates"][ix]))
            pred=np.empty(last-first)
            for start in range(first,last,100000):
                end=min(start+100000,last)
                pred[start-first:end-first]=model.predict(c["x"][t["x"]][start:end][:,cols])
            params=model.get_params()
        pred=np.asarray(pred,dtype="float32");require(np.isfinite(pred).all(),"Invalid prediction")
    np.save(folder/"prediction.npy",pred);joblib.dump(model,folder/"model.joblib")
    daily=[]
    for s in c["slices"]:
        if s.start<first or s.stop>last:continue
        yy=y[s,0];pp=pred[s.start-first:s.stop-first].astype(float);ok=np.isfinite(yy)
        value=float(np.corrcoef(rankdata(pp[ok]),rankdata(yy[ok]))[0,1]) if ok.sum()>=30 and np.ptp(pp[ok])>0 else None
        daily.append(dict(date=str(c["dates"][s.start])[:10],ic=value,pool=len(pp),valid=int(ok.sum())))
    pd.DataFrame(daily).to_csv(folder/"daily_ic.csv",index=False)
    r=dict(task=t,first=first,last=last,factors=len(cols),train_rows=len(ix),last_known=str(c["known"][ix].max()),
           daily_ic=float(pd.DataFrame(daily).ic.mean()),seconds=time.monotonic()-tic,parameters=params,
           certificate=certificate,source_sha256=sha256(__file__),selection_sha256=sha256(B/"selections.json"),
           holdout_accessed=False,files={p.name:sha256(p) for p in folder.iterdir() if p.name!="receipt.json"})
    save(folder/"receipt.json",r)
    print("Fit",identifier(t),"IC",round(r["daily_ic"],5),"secs",round(r["seconds"]),flush=True)
    return r

def main(stage,workers):
    select_pools();context()
    jobs=tasks();register_plan()
    if stage=="statistics":
        jobs=[(x,y) for x in ["raw","rank","z"] for y in ["close5d","open5d"]];func=stats_one
    else:
        jobs=[t for t in jobs if (t["stage"]=="tree" if stage=="tree" else t["stage"]=="adaptive" if stage=="adaptive" else t["stage"] not in ["tree","adaptive"])];func=one
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("fork")) as pool:
        futures=[pool.submit(func,t) for t in jobs];rows=[]
        for f in as_completed(futures):
            rows.append(f.result())
            save(B/f"{stage}_progress.json",dict(completed=len(rows),planned=len(jobs)))
    save(B/f"{stage}_acceptance.json",dict(status="PASS",results=rows,holdout_accessed=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["statistics","linear","tree","adaptive"]);p.add_argument("--workers",type=int,default=24)
    a=p.parse_args();main(a.stage,a.workers)
