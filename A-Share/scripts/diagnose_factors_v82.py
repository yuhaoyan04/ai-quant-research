"""Training-only factor-IC bins, evaluated on known liquid stocks; no strategy selection."""
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from quant_research.research_review import freeze_plan
from quant_research.strict_integrity import require,sha256
from train_modular_v82 import context,load_stats
from build_factors_v82 import B,save

def main():
    freeze_plan(B/"factor_decile_plan.json",dict(source_sha256=sha256(__file__),fit_end_exclusive="2020-01-01",
       pool="prune90",sort="10 factor groups ordered by absolute mean mature training RankIC; directions fixed from training only.",
       signal="Equal signed RankX within group; eligibility before looking at future Y: signal-day ADV20 >= CNY50M.",
       outcomes="2020-2024 daily IC and conditional top-minus-bottom decile 5d gross return; missing Y never imputed.",
       role="Descriptive stability diagnostic only, no new fitted strategy or promotion.",holdout_accessed=False))
    c=context();pools=json.loads((B/"selections.json").read_text())["pools"]
    cols=np.array([c["names"].index(n) for n in pools["prune90"]])
    daymask=(c["day_dates"]<np.datetime64("2020-01-01"))&(c["day_known"]<np.datetime64("2020-01-01"))
    details=[];membership=[]
    with threadpool_limits(limits=2):
        for label in ["close5d","open5d"]:
            stats=load_stats("rank",label)
            ic=np.nan_to_num(np.nanmean(stats["ic"][daymask][:,cols],axis=0))
            order=np.argsort(abs(ic),kind="stable");groups=np.array_split(order,10)
            weights=np.zeros((len(c["names"]),10))
            for k,ix in enumerate(groups):
                weights[cols[ix],k]=np.sign(ic[ix])/len(ix)
                for j in ix:membership.append(dict(label=label,bin=k+1,factor=c["names"][cols[j]],training_ic=float(ic[j])))
            adv=c["names"].index("amount_mean_20d")
            for s in c["slices"]:
                if c["dates"][s.start]<np.datetime64("2020-01-01"):continue
                liquid=c["x"]["raw"][s,adv]>=5e7
                ids=c["keys"].security_id.iloc[s].to_numpy()[liquid]
                score=c["x"]["rank"][s][liquid].astype(float)@weights
                yy=c["y"][label][s,0][liquid];valid=np.isfinite(yy)
                if len(yy)<30:continue
                for k in range(10):
                    pp=score[:,k];v=None;spread=None;top_rate=None;bottom_rate=None
                    if valid.sum()>=30 and np.ptp(pp[valid])>0:
                        v=float(np.corrcoef(rankdata(pp[valid]),rankdata(yy[valid]))[0,1])
                    if np.ptp(pp)>0:
                        ordered=np.lexsort((ids,-pp));n=max(1,int(len(yy)*.1))
                        top,bottom=ordered[:n],ordered[-n:]
                        top_rate=float(valid[top].mean());bottom_rate=float(valid[bottom].mean())
                        if valid[top].any() and valid[bottom].any():
                            spread=float(np.mean(yy[top][valid[top]])-np.mean(yy[bottom][valid[bottom]]))
                    details.append(dict(label=label,date=str(c["dates"][s.start])[:10],bin=k+1,rank_ic=v,
                           conditional_gross_spread_5d=spread,top_label_coverage=top_rate,bottom_label_coverage=bottom_rate))
    daily=pd.DataFrame(details);daily.to_csv(B/"factor_decile_daily.csv",index=False)
    pd.DataFrame(membership).to_csv(B/"factor_decile_membership.csv",index=False)
    daily.groupby(["label","bin"]).mean(numeric_only=True).reset_index().to_csv(B/"factor_decile_summary.csv",index=False)
    save(B/"factor_decile_acceptance.json",dict(status="PASS",groups=20,holdout_accessed=False,
        warning="Conditional 5d gross diagnostic: overlapping holdings, no costs, no capital ledger; cannot interpret as portfolio alpha. No future label masking before selecting decile constituents.",
        source_sha256=sha256(__file__)))
if __name__=="__main__":main()
