"""Independent scalar 24-factor spot audit on raw history, including action boundaries."""
import json
import numpy as np,pandas as pd
from quant_research.factor_reference_v82 import point,STEMS
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from build_factors_v82 import B,P,ROOT,save

def main():
    freeze_plan(B/"scalar_factor_audit_v2_plan.json",dict(source_sha256=sha256(__file__),
        reference_sha256=sha256(ROOT/"src/quant_research/factor_reference_v82.py"),
        instruments=["sh.600519","sz.000001","sz.000018","sh.601318","lexicographically first BSE instrument with observed canonical approved history"],
        original_reference_archive="engineering_attempts/scalar_reference_v1/archive_manifest.json",
        sample="32 evenly spaced observations per approved segment, first-valid window boundaries, all nonunit action connections and neighboring observations; research dates only.",
        shared_production_factor_or_window_helpers=False,no_y_used=True,holdout_accessed=False))
    names=[f"{s}_{n}d" for n in [20,60,120] for s in STEMS]
    bse=pd.read_parquet(P/"history.parquet",columns=["instrument_id","observed_trade","canonical_security_day","qfq_segment_start_session"],filters=[("instrument_id",">=","bj."),("instrument_id","<","bj/")])
    bse=bse.loc[bse.observed_trade & bse.canonical_security_day & bse.qfq_segment_start_session.notna()]
    codes=["sh.600519","sz.000001","sz.000018","sh.601318"]+[min(bse.instrument_id)];del bse
    h=pd.read_parquet(P/"history.parquet",columns=["security_id","instrument_id","trade_date","observed_trade","canonical_security_day","qfq_segment_start_session","qfq_log_scale","open","high","low","close","amount"],filters=[("instrument_id","in",codes)])
    h=h.loc[h.observed_trade & h.canonical_security_day & h.qfq_segment_start_session.notna()].sort_values(["security_id","trade_date"])
    ids=h.security_id.unique().tolist();require(len(ids)>=5,"Scalar audit must actually cover all five selected securities");actual=[]
    for year in range(2010,2025):
        actual.append(pd.read_parquet(B/f"raw_factors/year={year}/data.parquet",columns=["security_id","trade_date",*names],filters=[("security_id","in",ids)]))
    actual=pd.concat(actual).set_index(["security_id","trade_date"]);require(actual.index.is_unique,"Duplicate scalar audit factor keys")
    comparisons=[];points=0
    for (sid,segment),f in h.groupby(["security_id","qfq_segment_start_session"],sort=False):
        f=f.reset_index(drop=True);indices=set(np.linspace(0,len(f)-1,min(32,len(f)),dtype=int))
        indices|={k for n in [20,60,120] for k in [n-1,n,n+1] if k<len(f)}
        action=np.flatnonzero(abs(f.qfq_log_scale.diff().fillna(0).to_numpy())>1e-12)
        indices|={k for i in action for k in [i-1,i,i+1] if 0<=k<len(f)}
        for i in sorted(indices):
            day=f.trade_date.iloc[i]
            if day<pd.Timestamp("2010-01-01"):continue
            require(day<pd.Timestamp("2025-01-01"),"Scalar audit crossed holdout")
            reference=point(f,i);row=actual.loc[(sid,day)];points+=1
            for name in names:
                x=float(row[name]);y=float(reference[name]);require(np.isnan(x)==np.isnan(y),"Scalar finite mask differs: "+str((sid,day,name,x,y)))
                if np.isfinite(y):
                    require(abs(x-y)<=2e-7+2e-5*abs(y),"Scalar formula differs: "+str((sid,day,name,x,y)))
                    comparisons.append(dict(security_id=sid,trade_date=day,name=name,actual=x,reference=y,abs_error=abs(x-y)))
    result=pd.DataFrame(comparisons);require(result.name.nunique()==24,"Scalar reference did not cover every new factor")
    result.to_parquet(B/"scalar_factor_comparisons_v2.parquet",index=False)
    save(B/"scalar_factor_v2_acceptance.json",dict(status="PASS",instruments=codes,securities=len(ids),points=points,
        checked_finite_values=len(result),factor_columns=24,maximum_abs_error=float(result.abs_error.max()),
        source_sha256=sha256(__file__),reference_sha256=sha256(ROOT/"src/quant_research/factor_reference_v82.py"),
        scope="Independent scalar spot formulas, not a full numerical audit of all factor cells; complements whole-table validity and existing window/prefix checks.",holdout_accessed=False))
    print("Scalar formula audit accepted",len(result),"finite cells",points,"points",flush=True)

if __name__=="__main__":main()
