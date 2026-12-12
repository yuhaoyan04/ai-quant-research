"""Official total-return and cost-aware style attribution; never a promotion gate."""
import json
import numpy as np,pandas as pd
from quant_research.research_review import freeze_plan
from quant_research.performance_attribution_v82 import hac_regression
from quant_research.strict_integrity import require,sha256
from build_factors_v82 import B,save

def main():
    freeze_plan(B/"attribution_plan.json",dict(source_sha256=sha256(__file__),regression_source_sha256=sha256(B.parents[2]/"src/quant_research/performance_attribution_v82.py"),
         references=["official CSI300 gross total return H00300","same-cut actual cost-aware prior_only account"],
         hac_lags=20,risk_free=0,selection_role="Descriptive only; does not change registered economic promotion gate.",
         scope="All registered pre-2025 accounts; 2020-cut values shown in the main report to avoid combining overlapping folds.",
         model_strategy_holdout_accessed=False))
    require(json.loads((B/"analysis_acceptance.json").read_text())["status"]=="PASS","Analysis missing")
    source=B/"benchmark_total_return/csi300_total_return.parquet"
    accepted=json.loads((source.parent/"acceptance.json").read_text())
    require(sha256(source)==accepted["output_sha256"],"Official total-return source changed")
    benchmark=pd.read_parquet(source).set_index("trade_date").total_return
    benchmark.index=pd.DatetimeIndex(benchmark.index).as_unit("ns")
    specs=json.loads((B/"physical_plan.json").read_text())["specs"]
    allreturns={}
    for s in specs:
        n=pd.read_parquet(B/"physical/accounts"/s["id"]/"nav.parquet",columns=["trade_date","return"])
        d=pd.DatetimeIndex(pd.to_datetime(n.trade_date)).as_unit("ns")
        require(d.max()<pd.Timestamp("2025-01-01") and d.isin(benchmark.index).all(),"Attribution outside benchmark/research")
        allreturns[s["id"]]=pd.Series(n["return"].to_numpy(),index=d)
    rows=[]
    for s in specs:
        y=allreturns[s["id"]]
        prior_id=f'modular82__{s["label"]}__{s["cut"][:4]}__prior_only'
        prior=allreturns[prior_id];require(prior.index.equals(y.index),"Style reference calendar mismatch")
        market=benchmark.reindex(y.index).to_numpy()
        capm=hac_regression(y.to_numpy(),market,20)
        style=hac_regression(y.to_numpy(),np.column_stack([market,prior.to_numpy()]),20)
        rows.append(dict(id=s["id"],label=s["label"],cut=s["cut"],variant=s["variant82"],observations=len(y),
           market_beta=capm["beta"][0],market_alpha_annual=capm["alpha_annual_arithmetic"],market_alpha_t=capm["alpha_t_hac"],
           style_adjusted_alpha_annual=style["alpha_annual_arithmetic"],style_adjusted_alpha_t=style["alpha_t_hac"],
           style_beta=style["beta"][1],reference_daily_excess=float(np.mean(y.to_numpy()-market)),
           r2_market=capm["r2"],r2_style=style["r2"]))
    pd.DataFrame(rows).to_csv(B/"performance_attribution.csv",index=False)
    save(B/"attribution_acceptance.json",dict(status="PASS",accounts=len(rows),hac_lags=20,benchmark="CSI300 gross total return H00300",
          benchmark_includes_dividends=True,benchmark_has_no_fund_fees_or_tracking_error=True,
          warning="Conditional exposure regression, not independent validation or proof of causal learned alpha. Zero RF and arithmetic annual alpha=252*intercept.",
          source_sha256=sha256(__file__),model_strategy_holdout_accessed=False))
    print("Attributed",len(rows),"research accounts",flush=True)
if __name__=="__main__":main()
