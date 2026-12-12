"""All-trial reporting, paired outcomes, calendar years and limited multiplicity.

Selection on this interval is development. No selected result is described as
an independent test, and the V88 failed economic result is never overwritten.
"""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from quant_research.performance_attribution_v82 import hac_regression
from quant_research.account_audit_v77 import metrics
from build_factors_v82 import save

B=ROOT/'data/processed/a_share_development_v90';A=ROOT/'data/processed/a_share_development_v89';S=ROOT/'data/processed/a_share_final_evaluation_v88'


def register():
    freeze_plan(B/'analysis_plan.json',dict(source_sha256=sha256(__file__),
        selection='Maximize minimum of close/open net Sharpe; both positive CAGR, maximum DD<=20%, actual gross after20builddays>=90%; must improve both old fixed results. Tie break variant name.',
        target='Both close5d and open5d net Sharpe>=1.5, target can fail.',independent_test=False,
        intervals='459 same sessions, all from1e8 cash, no annual resets or forced liquidation.',
        bootstrap=dict(block=20,draws=2000,seed=90,joint_candidate_label_family=True),
        family='All complete V89 and V90 accounts, including numerical shadows; incomplete trials retained separately, never assigned truncated performance.',
        correction='Centered paired daily mean-return max statistic using block-bootstrap standard errors. Covers this local family only, not all historical tuning.',
        fee_and_risk_relaxation_for_target=False,production_approval=False))


def main():
    register()
    for name in ['accounts_acceptance.json','target_accounts_acceptance.json']:
        a=json.loads((B/name).read_text());require(a['status']=='PASS','Unresolved '+name)
    benchmark=pd.read_parquet(S/'benchmark/csi300_total_return.parquet');market=benchmark.total_return.to_numpy()
    entries=[]
    for version,root in [('v89',A/'physical'),('v90',B/'physical'),('v90',B/'target_physical')]:
        for accepted in sorted(root.glob('accounts/*/development_acceptance.json')):
            r=json.loads(accepted.read_text());folder=accepted.parent
            require(r['status']=='PASS' and sha256(folder/'receipt.json')==r['receipt_sha256'],'Changed accepted account')
            entries.append((version,r,folder))
    require(sum(v=='v90' for v,_,_ in entries)==32,'Expected all32 completed V90 accounts')
    rows=[];annual=[];navs={};returns={};curves=[]
    for version,a,folder in entries:
        n=pd.read_parquet(folder/'nav.parquet');dates=pd.to_datetime(n.trade_date)
        require(pd.DatetimeIndex(dates).as_unit('ns').equals(pd.DatetimeIndex(benchmark.trade_date).as_unit('ns')),'Misaligned evaluation calendars')
        key=version+'__'+a['variant']+'__'+a['label'];ret=n['return'].to_numpy();reg=hac_regression(ret,market,20)
        stat=metrics(n.nav,n.trade_date);name=a['variant'];label=a['label'];navs[key]=n;returns[key]=ret
        rows.append(dict(key=key,version=version,variant=name,label=label,**stat,mean_gross=float(n.gross_exposure.iloc[20:].mean()),
            annual_turnover=float(n.turnover.mean()*252),fees=float(n.fees.sum()),slippage=float(n.slippage.sum()),
            mean_holdings=float(n.holdings.iloc[20:].mean()),market_beta=reg['beta'][0],alpha_annual=reg['alpha_annual_arithmetic'],alpha_hac_t=reg['alpha_t_hac'],
            total_return=float(n.nav.iloc[-1]/1e8-1),folder=str(folder.relative_to(ROOT)),receipt_sha256=a['receipt_sha256']))
        for year,g in n.groupby(dates.dt.year):
            first=int(g.index.min());initial=1e8 if first==0 else float(n.nav.iloc[first-1]);statyear=metrics(g.nav,g.trade_date,initial=initial)
            annual.append(dict(key=key,year=int(year),total_return=float(g.nav.iloc[-1]/initial-1),**statyear))
        for r in n.itertuples():curves.append(dict(key=key,trade_date=r.trade_date,nav=r.nav/1e8,gross=r.gross_exposure,cash=r.cash/r.nav))
    frame=pd.DataFrame(rows);frame.to_csv(B/'all_trial_metrics.csv',index=False);pd.DataFrame(annual).to_csv(B/'annual_results.csv',index=False)
    pd.DataFrame(curves).to_parquet(B/'all_curves.parquet',index=False)
    pair=frame.pivot(index=['version','variant'],columns='label',values=['sharpe','cagr','max_drawdown','mean_gross']);pair.columns=['__'.join(c) for c in pair.columns];pair=pair.reset_index()
    ref={l:float(frame.loc[frame.key.eq(f'v90__control__{l}'),'sharpe'].iloc[0]) for l in ['close5d','open5d']}
    pair['minimum_sharpe']=pair[['sharpe__close5d','sharpe__open5d']].min(axis=1)
    pair['admissible']=True
    for label in ref:
        pair['admissible']&=(pair[f'mean_gross__{label}']>=.9)&(pair[f'cagr__{label}']>0)&(pair[f'max_drawdown__{label}']<=.2)&(pair[f'sharpe__{label}']>ref[label])
    pair=pair.sort_values(['admissible','minimum_sharpe','variant'],ascending=[False,False,True]);pair.to_csv(B/'paired_selection.csv',index=False)
    valid=pair.loc[pair.admissible];chosen=valid.iloc[0] if len(valid) else pair.loc[(pair.version=='v90')&(pair.variant=='control')].iloc[0]
    choice=dict(version=chosen.version,variant=chosen.variant);selected=[f'{chosen.version}__{chosen.variant}__{l}' for l in ref]
    # Use common resampled sessions for ALL candidate-label comparisons.
    rng=np.random.default_rng(90);count=459;block=20;draws=2000
    ix=np.array([((rng.integers(0,count,int(np.ceil(count/block)))[:,None]+np.arange(block))%count).ravel()[:count] for _ in range(draws)])
    candidates=[r.key for r in frame.itertuples() if r.variant!='control'];delta=np.column_stack([returns[k]-returns[f'v90__control__{k.rsplit("__",1)[1]}'] for k in candidates])
    boot_means=np.mean(delta[ix],axis=1);se=boot_means.std(0,ddof=1);observed=np.divide(delta.mean(0),se,out=np.zeros(len(se)),where=se>0)
    centered=boot_means-delta.mean(0);null=np.divide(centered,se,out=np.zeros_like(centered),where=se>0);maximum=null.max(1)
    comparisons=pd.DataFrame(dict(key=candidates,paired_daily_mean=delta.mean(0),block_standard_error=se,t_stat=observed,
        family_max_p=[(1+int((maximum>=t).sum()))/(draws+1) for t in observed]));comparisons.to_csv(B/'family_comparisons.csv',index=False)
    intervals=[]
    for key in selected:
        r=returns[key][ix];sh=r.mean(1)/r.std(1,ddof=1)*np.sqrt(252)
        intervals.append(dict(key=key,sharpe_low=np.quantile(sh,.025),sharpe_high=np.quantile(sh,.975),
            interpretation='Descriptive selected-strategy interval; not selection-adjusted nor independent.'))
    pd.DataFrame(intervals).to_csv(B/'selected_uncertainty.csv',index=False)
    failed=[]
    for root in [A/'physical',B/'physical',B/'target_physical']:
        for p in sorted(root.glob('accounts/*/pending_review.json')):
            failed.append(dict(path=str(p.relative_to(ROOT)),sha256=sha256(p),error=json.loads(p.read_text()).get('error')))
    save(B/'incomplete_trials.json',dict(rows=failed,incomplete_performance_used=False))
    goal=all(float(chosen[f'sharpe__{l}'])>=1.5 for l in ref)
    save(B/'decision.json',dict(selected=choice,development_goal_reached=goal,selected_keys=selected,
        complete_accounts=len(entries),incomplete_attempts=len(failed),comparisons=len(candidates),
        independent_test=False,independent_alpha_confirmed=False,production_approved=False,
        original_v88_result_preserved=True,selection_on_observed_period=True,
        final_status='DEVELOPMENT_TARGET_MET_REQUIRES_UNSEEN_CONFIRMATION' if goal else 'DEVELOPMENT_TARGET_NOT_MET'))
    save(B/'analysis_acceptance.json',dict(status='PASS',source_sha256=sha256(__file__),accounts=len(entries),family_tests=len(candidates),development_goal_reached=goal))
    print('DEVELOPMENT DECISION',choice,'target reached',goal,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register-only',action='store_true');a=p.parse_args();register() if a.register_only else main()
