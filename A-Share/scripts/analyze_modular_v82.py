"""Paired summaries, annual outcomes and a common-block max-statistic diagnostic."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.strict_integrity import require,sha256
from quant_research.account_audit_v77 import metrics
from build_factors_v82 import B,P,save

def main():
    account=json.loads((B/"audit_accounts_acceptance.json").read_text())
    model=json.loads((B/"audit_models_acceptance.json").read_text())
    require(account["status"]==model["status"]=="PASS","Independent audit incomplete")
    specs=json.loads((B/"physical_plan.json").read_text())["specs"]
    byid={s["id"]:s for s in specs}
    rows=[];annual=[];returns={}
    for a in account["results"]:
        s=byid[a["id"]];r=dict(a["result"],variant82=s["variant82"],label=s["label"],cut=s["cut"],id=s["id"],
                              factor_pool=s.get("factor_pool","base61"),allocation=s["allocation"])
        rows.append(r)
        f=pd.read_parquet(B/"physical/accounts"/s["id"]/"nav.parquet")
        dates=pd.to_datetime(f.trade_date);initial=1e8
        for year,ix in pd.Series(np.arange(len(f))).groupby(dates.dt.year.to_numpy()):
            pos=ix.to_numpy();g=f.iloc[pos];opening=initial if pos[0]==0 else f.nav.iloc[pos[0]-1]
            rr=g["return"].to_numpy();sd=rr.std(ddof=1)
            # Yearly total return and internally marked drawdown, no artificial account reset.
            wealth=np.r_[opening,g.nav];dd=float((1-wealth/np.maximum.accumulate(wealth)).max())
            annual.append(dict(label=s["label"],cut=s["cut"],variant=s["variant82"],year=int(year),
                total_return=float(g.nav.iloc[-1]/opening-1),sharpe=float(rr.mean()/sd*np.sqrt(252)) if sd else 0,
                max_drawdown=dd,ending_nav=float(g.nav.iloc[-1])))
        if s["cut"]=="2020-01-01":
            returns[(s["label"],s["variant82"])]=pd.Series(f["return"].to_numpy(),index=pd.DatetimeIndex(dates))
    full=pd.DataFrame(rows);full.to_csv(B/"accounts.csv",index=False)
    pd.DataFrame(annual).to_csv(B/"annual_results.csv",index=False)
    summary=[]
    for (label,variant),g in full.groupby(["label","variant82"]):
        require(len(g)==5 and g.cut.nunique()==5,"Missing paired cut")
        control=full.loc[full.label.eq(label)&full.variant82.eq("control")].set_index("cut")
        gg=g.set_index("cut").loc[control.index]
        item=dict(label=label,variant=variant)
        for key in ["sharpe","cagr","calmar","max_drawdown","annual_turnover"]:
            item.update({key+"_median":float(g[key].median()),key+"_min":float(g[key].min()),key+"_max":float(g[key].max())})
        delta=gg.sharpe-control.sharpe
        item.update(delta_sharpe_median=float(delta.median()),wins=int((delta>0).sum()),
            worst_drawdown_not_worse=bool(g.max_drawdown.max()<=control.max_drawdown.max()+1e-12))
        summary.append(item)
    summary=pd.DataFrame(summary);summary.to_csv(B/"paired_summary.csv",index=False)
    winners=[]
    for variant,g in summary.groupby("variant"):
        if variant=="control":continue
        if len(g)==2 and (g.delta_sharpe_median>0).all() and (g.wins>=4).all() and g.worst_drawdown_not_worse.all():
            winners.append(dict(variant=variant,minimum_label_median_sharpe=float(g.sharpe_median.min()),
                                mean_label_median_sharpe=float(g.sharpe_median.mean())))
    # Stable preregistered gate first; conservative cross-label worst-case Sharpe ranks admitted candidates.
    winners=sorted(winners,key=lambda r:(-r["minimum_label_median_sharpe"],r["variant"]))
    selected=winners[0]["variant"] if winners else "control"
    save(B/"selection.json",dict(status="RESEARCH_ONLY_PENDING_REVIEW",selected=selected,admitted=winners,
        gate="Both labels improve median net Sharpe, win >=4/5, and no worse maximum drawdown.",
        tie_break="Largest minimum of the two label median Sharpes, then stable variant name.",
        scope="Only registered candidates on reused pre-2025 research; no global optimum or independent alpha claim.",holdout_accessed=False))
    common=next(iter(returns.values())).index
    for rr in returns.values():require(rr.index.equals(common),"Bootstrap calendars differ")
    candidates=sorted(k for k in returns if k[1]!="control")
    differences=np.column_stack([(returns[k]-returns[(k[0],"control")]).to_numpy() for k in candidates])
    original_mean=differences.mean(0);centered=differences-original_mean
    rng=np.random.default_rng(42);n=len(common);draws=2000;block=20
    counts=np.zeros((draws,n))
    for i in range(draws):
        starts=rng.integers(0,n,int(np.ceil(n/block)))
        ix=((starts[:,None]+np.arange(block))%n).ravel()[:n]
        counts[i]=np.bincount(ix,minlength=n)/n
    boot=counts@centered;se=boot.std(0,ddof=1);valid=se>1e-15
    stat=np.divide(original_mean,se,out=np.zeros_like(se),where=valid)
    null=np.divide(boot,se,out=np.zeros_like(boot),where=valid)
    maxstat=np.max(null[:,valid],axis=1) if valid.any() else np.zeros(draws)
    adjusted=(1+(maxstat[:,None]>=stat).sum(0))/(draws+1)
    nominal=(1+(null>=stat).sum(0))/(draws+1)
    pd.DataFrame(dict(label=[k[0] for k in candidates],variant=[k[1] for k in candidates],
          mean_daily_excess=original_mean,block_se=se,statistic=stat,p_nominal=nominal,p_familywise=adjusted,
          degenerate_difference=~valid)).to_csv(B/"multiplicity_diagnostic.csv",index=False)
    modelrows=[]
    for a in model["results"]:
        t=a["task"];r=json.loads((B/"fits"/("__".join(str(t[k]) for k in ["label","cut","pool","model","x","y","stage"])+("__"+t["policy"] if "policy" in t else ""))/"receipt.json").read_text())
        modelrows.append(dict(**t,rank_ic=r["daily_ic"],liquid_rank_ic=a["liquid_rank_ic"],factors=r["factors"]))
    pd.DataFrame(modelrows).to_csv(B/"model_results.csv",index=False)
    save(B/"analysis_acceptance.json",dict(status="PASS",accounts=len(full),models=len(modelrows),
         bootstrap=dict(draws=draws,block_sessions=block,seed=42,paired_candidate_label_tests=len(candidates),
            scope="2020-cut continuous accounts only; common circular blocks retain cross-strategy dependence. Diagnostic does not correct earlier research reuse or guarantee stationarity."),
         source_sha256=sha256(__file__),holdout_accessed=False))
    print("Selected research candidate",selected,"admitted",len(winners),flush=True)
if __name__=="__main__":main()
