"""Matched research-only physical accounts for models, transforms, schedules and weights."""
import argparse,json,multiprocessing,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256,verify_files
from quant_research.research_review import freeze_plan
from quant_research.long_signal_ablation import symmetric_rank
from quant_research.portfolio_preferences_v82 import project_preferences
from quant_research.industry_risk_v82 import industry_weights
from quant_research.local_cache_v82 import local_copy
from build_factors_v82 import B,P,save
from train_modular_v82 import identifier
BOOK=None
VECTORS={}
INDUSTRY=None

def adaptive_task(label, day, policy, months):
    require(str(day)<"2025-01-01" and months in [1,3,6] and policy in ["expanding","rolling5","rolling8"],"Invalid research block")
    month=1+((day.month-1)//months)*months
    cut=pd.Timestamp(day.year,month,1)
    years={"expanding":None,"rolling5":5,"rolling8":8}[policy]
    start=pd.Timestamp("2010-01-01") if years is None else cut-pd.DateOffset(years=years)
    span=6 if cut.month in [1,7] else 3 if cut.month in [4,10] else 1
    end=min(cut+pd.DateOffset(months=span),pd.Timestamp("2025-01-01"))
    return dict(label=label,cut=str(cut.date()),pool="prune90",model="ridge",x="rank",y="median",stage="adaptive",
                start=str(start.date()),end=str(end.date()),policy=policy)

def forecast(t):
    key=identifier(t)
    if key not in VECTORS:
        folder=B/"fits"/key
        r=json.loads((folder/"receipt.json").read_text())
        require(r["task"]==t and not r["holdout_accessed"],"Forecast task mismatch")
        VECTORS[key]=(np.load(local_copy(folder/"prediction.npy",r["files"]["prediction.npy"]),mmap_mode="r"),r["first"],r["last"])
    return VECTORS[key]

def predictions(spec):
    import research_end_to_end_v51 as research
    from replay_end_to_end_v51 import CTX
    from strategy_signals_v63 import features
    c=research.context();out={}
    variant=spec["signal_source"];label=spec["label"];year=int(spec["cut"][:4])
    for day,s in CTX["slices"].items():
        if str(day)<spec["cut"]:continue
        require(day.year<2025,"Research boundary")
        f=features(day);col=lambda n:f["rank"][:,f["names"].index(n)]
        q=np.mean([col(n) for n in ["earnings_yield_ttm","book_to_price_mrq","sales_yield_ttm","roe_proxy","net_cashflow_to_earnings_proxy"]],axis=0)
        risk=np.mean([col(n) for n in ["volatility_60d","downside_volatility_60d","market_residual_vol_60d"]],axis=0)
        vectors=[]
        if variant=="prior_only":
            m=np.zeros(s.stop-s.start)
        elif variant=="control":
            for family in ["rf","extratrees"]:
                path=P/"fits"/f"{label}_{year}_{family}_d12"
                key=str(path)
                if key not in VECTORS:
                    r=json.loads((path/"receipt.json").read_text())
                    VECTORS[key]=(np.load(local_copy(path/"prediction.npy",r["files"]["prediction.npy"]),mmap_mode="r"),r["first"],r["last"])
                v,first,last=VECTORS[key]
                require(first<=s.start<s.stop<=last,"Control forecast coverage")
                vectors.append(symmetric_rank(v[s.start-first:s.stop-first]))
            m=np.mean(vectors,axis=0)
        else:
            pool=spec.get("factor_pool","prune90");families=spec.get("families",[spec.get("family","ridge")])
            for family in families:
                if spec.get("training_policy"):
                    t=adaptive_task(label,day,spec["training_policy"],spec["test_months"])
                else:
                    stage=spec.get("fit_stage","tree" if family in ["rf","extratrees","xgb","gbdt","catboost"] else "pool")
                    t=dict(label=label,cut=year,pool=pool,model=family,x=spec.get("input","rank"),y=spec.get("target","median"),stage=stage)
                v,first,last=forecast(t)
                require(first<=s.start<s.stop<=last,"Forecast block missing")
                vectors.append(symmetric_rank(v[s.start-first:s.stop-first]))
            m=np.mean(vectors,axis=0)
        score=.2*m+.25*q-.25*risk-.3*col("market_beta_60d")
        ids=c["keys"].security_id.iloc[s].to_numpy()
        require(len(score)==len(ids) and np.isfinite(score).all(),"Incomplete scores")
        order=np.lexsort((ids,-score));out[day]=list(zip(ids[order],score[order]))
    return out

def weights(selected,scores,rows,kind,direction,old_target,budget,*,decision):
    if not selected:return np.array([])
    spec=BOOK.SPEC
    if spec["allocation"]=="minvar_turnover":
        return BOOK.portfolio_weights(selected,scores,rows,"minvar_turnover",direction,old_target,budget,decision=decision)
    from strategy_signals_v63 import features,market_sigma
    execution=rows[selected[0]].trade_date;signal=BOOK.physical.CTX["previous"][execution]
    require(signal<execution,"Future factor in weighting")
    f=features(signal);ix=[f["index"][s] for s in selected]
    beta=f["raw"][ix,f["names"].index("market_beta_60d")]
    if spec["allocation"]=="industry_risk":
        industries=INDUSTRY[signal]
        candidate=[industries.get(s,"UNKNOWN") for s in selected]
        universe=[industries.get(s,"UNKNOWN") for s in f["index"]]
        benchmark=pd.Series(universe).value_counts(normalize=True).to_dict()
        residual=f["raw"][ix,f["names"].index("market_residual_vol_60d")]
        prior=np.array([max(0,old_target.get(s,0))*rows[s].decision_quote/max(1,budget) for s in selected])
        w,info=industry_weights([scores[s] for s in selected],beta,residual,market_sigma(signal),prior,candidate,benchmark)
    else:
        method=spec["allocation"]
        if method=="equal":u=np.ones(len(selected))
        elif method=="rank":u=(symmetric_rank([scores[s] for s in selected])+1)/2+1/len(selected)
        else:
            cap=f["raw"][ix,f["names"].index("float_mcap_est")]
            u=np.sqrt(cap) if method=="sqrt_float_cap" else cap
        w,info=project_preferences(u,beta)
    BOOK.DIAGNOSTICS.append(dict(execution_date=execution,feature_date=signal,allocation=spec["allocation"],**info))
    return w

def specs_all():
    templates=json.loads((P/"replay_plan.json").read_text())["specs"]
    templates=[s for s in templates if s["depth"]==12 and s["execution_scenario"]=="reference"]
    require(len(templates)==10,"Paired controls incomplete")
    variants=[dict(name="control",signal_source="control"),dict(name="prior_only",signal_source="prior_only")]
    for pool in ["full","prune98"]:
        variants.append(dict(name=pool+"_forest",signal_source="new",factor_pool=pool,families=["rf","extratrees"]))
        for family in ["xgb","gbdt","catboost"]:
            variants.append(dict(name=f"{pool}_{family}",signal_source="new",factor_pool=pool,family=family))
    for pool in ["base61","prune90","full","prune98"]:
        for family in ["ridge","lasso","elasticnet","rank_equal","rank_ic","z_equal","z_ic"]:
            variants.append(dict(name=f"{pool}_{family}",signal_source="new",factor_pool=pool,family=family))
    variants.append(dict(name="prune90_ols",signal_source="new",factor_pool="prune90",family="ols"))
    for pool in ["base61","prune90"]:
        for method in ["raw","z"]:
            variants.append(dict(name=f"{pool}_X{method}",signal_source="new",factor_pool=pool,family="ridge",input=method,fit_stage="x"))
        for method in ["raw","z","rank"]:
            variants.append(dict(name=f"{pool}_Y{method}",signal_source="new",factor_pool=pool,family="ridge",target=method,fit_stage="y"))
    for mode in ["expanding","rolling5","rolling8"]:
        for months in [1,3,6]:
            variants.append(dict(name=f"{mode}_{months}m",signal_source="new",training_policy=mode,test_months=months))
    variants += [dict(name="weights_"+w,signal_source="control",allocation=w)
                 for w in ["equal","rank","float_cap","sqrt_float_cap","industry_risk"]]
    specs=[]
    for template in templates:
        for v in variants:
            s=dict(template,**{k:val for k,val in v.items() if k!="name"})
            s["allocation"]=v.get("allocation","minvar_turnover")
            s["variant82"]=v["name"];s["id"]=f'modular82__{s["label"]}__{s["cut"][:4]}__{v["name"]}'
            specs.append(s)
    return specs

def setup():
    global BOOK,INDUSTRY
    import research_account_risk_v74 as book
    import replay_strategy_v63 as binding
    BOOK=book
    original=binding.write_json
    def writer(path,value):
        original(B/"setup_active_snapshot.json" if Path(path).name=="active_snapshot.json" else path,value)
    binding.write_json=writer
    try:book.setup()
    finally:binding.write_json=original
    parent=book.physical.P
    dest=B/"physical"
    (dest/"inputs").mkdir(parents=True,exist_ok=True)
    for p in (parent/"inputs").iterdir():
        if p.is_file() and not (dest/"inputs"/p.name).exists():shutil.copyfile(p,dest/"inputs"/p.name)
    if not (dest/"parent_snapshot.json").exists():shutil.copyfile(parent/"snapshot.json",dest/"parent_snapshot.json")
    freeze_plan(dest/"snapshot.json",dict(parent_snapshot_path=str((parent/"snapshot.json").relative_to(ROOT)),
        parent_snapshot_archive="parent_snapshot.json",parent_snapshot_sha256=sha256(parent/"snapshot.json"),
        implementation_sha256={str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),ROOT/"src/quant_research/industry_risk_v82.py",ROOT/"src/quant_research/portfolio_preferences_v82.py",ROOT/"src/quant_research/local_cache_v82.py"]},
        holdout_accessed=False))
    book.physical.P=dest;book.physical.predictions_for=predictions;book.physical.portfolio_weights=weights
    import research_end_to_end_v51 as research
    research.CTX.clear();research.P=P;c=research.context()
    parent_release=json.loads((P/"delivery_release.json").read_text())["files"]
    for kind in ["raw","rank","z"]:
        source=P/f"inputs/{kind}.npy"
        c["x"][kind]=np.load(local_copy(source,parent_release[str(source.relative_to(ROOT))]),mmap_mode="r")
    book.load_raw_context()
    industry=pd.read_parquet(B/"industry_keys.parquet")
    acceptance=json.loads((B/"industry_acceptance.json").read_text())
    require(sha256(B/"industry_keys.parquet")==acceptance["output_sha256"],"Industry map changed")
    industry["trade_date"]=pd.to_datetime(industry.trade_date).dt.date
    INDUSTRY={d:dict(zip(f.security_id,f.industry)) for d,f in industry.groupby("trade_date")}

def one(spec):
    VECTORS.clear()
    return BOOK.one(spec)

def register_physical():
    specs=specs_all()
    freeze_plan(B/"physical_plan.json",dict(specs=specs,source_sha256=sha256(__file__),fit_plan_sha256=sha256(B/"fit_plan.json"),
         holdout_accessed=False,gate="Both labels: median Sharpe positive delta, >=4/5 wins, worst drawdown not worse.",
         portfolios="5 sleeves; 99% target; same beta/name constraints; dated-industry ceiling+10pp, minimum feasibility slack recorded."))
    return specs

def main(stage,workers):
    specs=register_physical()
    if stage=="linear":
        selected=[s for s in specs if not s.get("training_policy") and not s.get("families") and s.get("family") not in ["xgb","gbdt","catboost"]]
    elif stage=="tree":
        selected=[s for s in specs if s.get("families") or s.get("family") in ["xgb","gbdt","catboost"]]
    elif stage=="adaptive":selected=[s for s in specs if s.get("training_policy")]
    else:selected=specs
    setup()
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("fork")) as pool:
        rows=[]
        for f in as_completed([pool.submit(one,s) for s in selected]):
            r=f.result();rows.append(r)
            save(B/f"physical_{stage}_progress.json",dict(completed=len(rows),planned=len(selected),rows=rows))
            print("Physical",r["id"],r["status"],flush=True)
    save(B/f"physical_{stage}_acceptance.json",dict(status="PASS" if all(r["status"]=="AUDITED" for r in rows) else "FAIL",
                                                rows=rows,holdout_accessed=False))
    require(all(r["status"]=="AUDITED" for r in rows),"Failed accounts retained")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["linear","tree","adaptive","all"]);p.add_argument("--workers",type=int,default=24)
    a=p.parse_args();main(a.stage,a.workers)
