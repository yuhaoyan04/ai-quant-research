"""Conditional candidate-pool diagnostics, evaluated after the pre-fill trace is fixed."""
import json,multiprocessing
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from scipy.stats import rankdata
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from research_style_retention_v87 import B,DATA,save
C=None
DAYS=None


def corr(a,b):
    return float(np.corrcoef(rankdata(a),rankdata(b))[0,1]) if len(a)>=30 and np.ptp(a)>0 and np.ptp(b)>0 else np.nan


def one(s):
    folder=B/'physical/accounts'/s['id'];f=pd.read_parquet(folder/'decision_candidates.parquet');di=pd.read_parquet(folder/'signal_diagnostics.parquet');nav=pd.read_parquet(folder/'nav.parquet')
    rows=[];valid_count=0
    for day,g in f.groupby('signal_date'):
        first,index=DAYS[day];loc=index.get_indexer(g.security_id);require((loc>=0).all(),'Trace stock absent from signal context')
        y=C['y'][s['label']][first+loc,0];valid=np.isfinite(y);valid_count+=int(valid.sum())
        prior=.25*g.quality.to_numpy()-.25*g.risk.to_numpy()-.3*g.beta.to_numpy()
        rows.append(dict(model_ic=corr(g.model.to_numpy()[valid],y[valid]),combined_ic=corr(g.score.to_numpy()[valid],y[valid]),
            model_prior_correlation=corr(g.model.to_numpy(),prior),weight_model_correlation=corr(g.optimizer_weight.to_numpy(),g.model.to_numpy()),
            positive_weight_fraction=float(g.optimizer_weight.gt(1e-5).mean())))
    d=pd.DataFrame(rows);previous=np.r_[1e8,nav.nav.to_numpy()[:-1]]
    return dict(variant=s['variant87'],label=s['label'],cut=s['cut'],candidate_model_ic=float(d.model_ic.mean()),
        candidate_combined_ic=float(d.combined_ic.mean()),candidate_model_prior_corr=float(d.model_prior_correlation.mean()),
        candidate_weight_model_corr=float(d.weight_model_correlation.mean()),positive_target_fraction=float(d.positive_weight_fraction.mean()),
        candidate_label_coverage=valid_count/len(f),candidate_rows=len(f),annual_observed_cost_bps=float(((nav.fees+nav.slippage)/previous).mean()*252*1e4),
        model_sigma_in_native=float(di.full_rank_sigma_in_native.mean()),native_rank_sigma=float(di.native_rank_sigma.mean()),
        novelty_scale=float(di.novelty_scale.mean()) if 'novelty_scale' in di else None,
        used_model_sigma=float(di.used_model_sigma.mean()) if 'used_model_sigma' in di else None,
        residual_sigma=float(di.residual_sigma.mean()) if 'residual_sigma' in di else None,
        style_r2=float(di.style_r2.mean()) if 'style_r2' in di and di.style_r2.notna().any() else None)


def main():
    global C,DAYS
    freeze_plan(B/'diagnostic_plan.json',dict(source_sha256=sha256(__file__),plan_sha256=sha256(B/'plan.json'),
        scope='Every saved pre-fill candidate pool; forward Y read only after simulation. Coverage disclosed, never impute labels or feed diagnostics back into orders.',
        caveat='Candidate IC is conditional on an endogenously selected pool; not independent model validation, not net PnL. Observed cost addback is not a zero-cost replay.',holdout_accessed=False))
    import research_end_to_end_v51 as research
    research.P=DATA;research.CTX.clear();C=research.context()
    DAYS={pd.Timestamp(C['dates'][s.start]).date():(s.start,pd.Index(C['keys'].security_id.iloc[s])) for s in C['slices'] if C['dates'][s.start]>=np.datetime64('2020-01-01')}
    specs=json.loads((B/'plan.json').read_text())['specs'];rows=[]
    with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('fork')) as pool:
        for f in as_completed([pool.submit(one,s) for s in specs]):rows.append(f.result())
    pd.DataFrame(rows).to_csv(B/'candidate_diagnostics.csv',index=False)
    # Preserve each matched fold, rather than interpreting a difference of medians
    # as the median of paired differences. These diagnostics never select orders.
    accounts=pd.read_csv(B/'accounts.csv');paired=[]
    for label,g in accounts.groupby('label'):
        for reference in ['control','reference_full']:
            baseline=g.loc[g.variant87.eq(reference)].set_index('cut')
            require(len(baseline)==5 and baseline.index.nunique()==5,'Missing paired reference')
            for r in g.itertuples():
                ref=baseline.loc[r.cut]
                paired.append(dict(label=label,cut=r.cut,variant=r.variant87,reference=reference,
                    sharpe_delta=r.sharpe-ref.sharpe,cagr_delta=r.cagr-ref.cagr,
                    drawdown_delta=r.max_drawdown-ref.max_drawdown,
                    annual_turnover_delta=r.annual_turnover-ref.annual_turnover,
                    mean_gross_delta=r.mean_gross-ref.mean_gross))
    pd.DataFrame(paired).to_csv(B/'paired_fold_effects.csv',index=False)
    save(B/'diagnostic_acceptance.json',dict(status='PASS',checked=len(rows),source_sha256=sha256(__file__),holdout_accessed=False))


if __name__=='__main__':main()
