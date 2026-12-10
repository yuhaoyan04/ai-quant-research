"""Public-only independent ledger, six-cell metrics and exact legacy-control checks."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from check_adjusted_weekly import same,digest

ARMS={'passive_weekly','old_exact','newalpha_oldcost','oldalpha_freshcost','newalpha_freshcost','oldalpha_guarded','newalpha_guarded'}


def ledger_check(daily):
    assert set(daily.strategy)==ARMS
    assert not daily.duplicated(['trade_date','strategy']).any()
    wide=daily.pivot(index='trade_date',columns='strategy',values='nav')
    assert not wide.isna().any(axis=None)
    assert wide.index.min()>='2020-01-01' and wide.index.max()<='2024-12-31'
    assert np.isfinite(daily.select_dtypes(include='number')).all(axis=None)
    for _,g in daily.groupby('strategy'):
        g=g.sort_values('trade_date');prev=np.r_[1e9,g.nav.to_numpy()[:-1]]
        same(g.prior_stock_cny+g.prior_cash_cny,prev,'Prior NAV')
        same(g.prior_stock_cny.iloc[1:],g.close_stock_cny.iloc[:-1],'Stock continuity')
        same(g.prior_cash_cny.iloc[1:],g.post_trade_cash_cny.iloc[:-1],'Cash continuity')
        same(g.opening_stock_cny+g.buy_cny-g.sell_cny,g.post_trade_stock_cny,'Stock conservation')
        same(g.prior_cash_cny+g.sell_cny-g.buy_cny-g.fees_cny,g.post_trade_cash_cny,'Cash conservation')
        same(g.close_stock_cny+g.post_trade_cash_cny,g.nav,'Closing NAV')
        same(g.opening_stock_cny-g.prior_stock_cny,g.overnight_pnl_cny,'Overnight P&L')
        same(g.close_stock_cny-g.post_trade_stock_cny,g.intraday_pnl_cny,'Intraday P&L')
        same(prev+g.overnight_pnl_cny+g.intraday_pnl_cny-g.fees_cny,g.nav,'P&L conservation')
        same(g.net_return,g.nav/prev-1,'Return',atol=2e-14)
        same(g.cost_fraction,g.fees_cny/prev,'Fees',atol=2e-14)
        same(g.turnover_one_way,(g.buy_cny+g.sell_cny)/prev/2,'Turnover',atol=2e-14)
        assert not (g[['buy_cny','sell_cny','fees_cny','post_trade_cash_cny']]<-1e-5).any(axis=None)
        same(g.loc[(g.buy_cny+g.sell_cny).eq(0),'fees_cny'],0,'No fill no fee')
    return dict(arms=7,days=len(wide),rows=len(daily),cash_stock_and_pnl_conservation=True)


def metric_check(daily,metrics):
    for window,table in metrics.groupby('window'):
        assert len(table)==7 and set(table.strategy)==ARMS
        part=daily.loc[daily.trade_date.between(table['first'].iat[0],table['last'].iat[0])]
        wide=part.pivot(index='trade_date',columns='strategy',values='net_return');base=wide.passive_weekly.to_numpy();n=len(wide)
        starts=np.random.default_rng(852).integers(n,size=(2000,(n+19)//20))
        ix=(starts[:,:,None]+np.arange(20)).reshape(2000,-1)[:,:n]%n
        ps={}
        for row in table.itertuples(index=False):
            r=wide[row.strategy].to_numpy();e=r-base;logs=np.log1p(r)-np.log1p(base)
            te=np.std(e,ddof=1)*np.sqrt(252);nav=np.r_[1,np.cumprod(1+r)];ratio=np.r_[1,np.exp(np.cumsum(logs))]
            vals=dict(annual_return=np.expm1(np.log1p(r).mean()*252),tracking_error=te,
                geometric_net_excess=np.expm1(logs.mean()*252),active_annual_arithmetic=e.mean()*252,
                active_sharpe=e.mean()*252/te if te else np.nan,
                max_drawdown=-np.min(nav/np.maximum.accumulate(nav)-1),
                active_max_drawdown=-np.min(ratio/np.maximum.accumulate(ratio)-1),
                annual_one_way_turnover=part.loc[part.strategy.eq(row.strategy),'turnover_one_way'].mean()*252)
            for key,value in vals.items():same(getattr(row,key),value,f'{window}/{row.strategy}/{key}',atol=1e-11)
            draws=logs[ix].mean(axis=1);p=(1+(np.abs(draws-logs.mean())>=abs(logs.mean())).sum())/(1+len(draws))
            same(row.p_two_sided,p,'Bootstrap p',atol=1e-12)
            if row.strategy!='passive_weekly':ps[row.strategy]=p
        order=sorted(ps,key=ps.get)
        holm=np.minimum(1,np.maximum.accumulate([ps[s]*(6-i) for i,s in enumerate(order)]))
        for name,value in zip(order,holm):same(table.loc[table.strategy.eq(name),'holm_p_within_this_experiment'].item(),value,'Holm six',atol=1e-12)
    return dict(windows=metrics.window.nunique(),holm_family_size=6,all_cells_reported=True,core_metrics_independently_recomputed=True,
        risk_audit_scope='public thresholds recomputed; underlying F/D not independently reconstructed in this public checker')


def strategy_risk_diagnostics(daily,decisions):
    """Five-session diagnostics of actual net strategy paths, not fixed-book risk tests."""
    wide=daily.pivot(index='trade_date',columns='strategy',values='net_return')
    calendar=wide.index;rows=[]
    for point in decisions.itertuples(index=False):
        if point.strategy=='passive_weekly' or not point.complete_whole_risk:continue
        j=calendar.get_loc(point.trade_date)
        if j+5>len(calendar):continue
        active=(wide[point.strategy]-wide.passive_weekly).iloc[j:j+5].to_numpy()
        rows.append(dict(strategy=point.strategy,trade_date=point.trade_date,
            forecast_variance=point.whole_te**2,realized_variance=float(np.var(active,ddof=1)*252)))
    frame=pd.DataFrame(rows);out=[]
    for label,start,end in [('development','2020-01-01','2024-12-31'),('post_warmup_2021_2024','2021-01-01','2024-12-31')]:
        for arm,group in frame.loc[frame.trade_date.between(start,end)].groupby('strategy'):
            predicted=float(group.forecast_variance.mean());realized=float(group.realized_variance.mean())
            out.append(dict(window=label,strategy=arm,matured_windows=len(group),
                rms_forecast_te=np.sqrt(predicted),rms_realized_5session_te=np.sqrt(realized),
                forecast_to_realized_variance=predicted/realized if realized>0 else np.nan,
                scope='net dynamic strategy path; includes fees/trades; not a fixed-book F/D calibration test'))
    return pd.DataFrame(out)


def resolve_public(recorded,study):
    p=Path(recorded)
    local=study.parent/p.parent.name/p.name
    if not local.is_file():raise FileNotFoundError(f'Missing isolated public artifact: {local}')
    return local


def check(study,legacy,write=False,compare_experiment=None,source_repair=False):
    p=json.loads((study/'protocol.json').read_text());s=json.loads((study/'summary.json').read_text())
    assert p['holdout_accessed'] is False and s['holdout_accessed'] is False
    for name,value in s['output_sha256'].items():assert digest(study/name)==value
    for field,pin in [('baseline_manifest_path','baseline_manifest_sha256'),('alpha_manifest_path','alpha_manifest_sha256'),('risk_manifest_path','risk_manifest_sha256')]:
        manifest=resolve_public(p[field],study);assert digest(manifest)==p[pin]
    upstream_alpha=json.loads(resolve_public(p['alpha_manifest_path'],study).read_text())
    upstream_risk=json.loads(resolve_public(p['risk_manifest_path'],study).read_text())
    assert upstream_alpha['reserved_partitions_opened']==0 and upstream_risk['holdout_accessed'] is False
    for record,entries in [(p['alpha_manifest_path'],upstream_alpha['files']),
                           (p['risk_manifest_path'],upstream_risk['files_sha256'])]:
        package=resolve_public(record,study).parent
        for name,value in entries.items():
            if name.endswith(('.pkl','.parquet','.npz')):continue
            if not (package/name).is_file():raise FileNotFoundError(package/name)
            assert digest(package/name)==value
    scores_pin=next(v for key,v in s['inputs_sha256'].items() if key.endswith('/scores.parquet'))
    risk_pin=next(v for key,v in s['inputs_sha256'].items() if key.endswith('/risk_contexts.pkl'))
    assert scores_pin==upstream_alpha['scores_sha256']
    assert risk_pin==upstream_risk['private_interfaces']['risk_contexts']['sha256']
    baseline=json.loads(resolve_public(p['baseline_manifest_path'],study).read_text())
    basket_pin=next(v for key,v in s['inputs_sha256'].items() if key.endswith('/weekly_benchmark.parquet'))
    assert basket_pin==baseline['private_interfaces']['weekly_benchmark']['sha256']
    for name,value in baseline['public_files_sha256'].items():
        assert digest(resolve_public(p['baseline_manifest_path'],study).parent/name)==value
    d=pd.read_csv(study/'daily.csv');m=pd.read_csv(study/'metrics.csv');dec=pd.read_csv(study/'decisions.csv')
    accounting=ledger_check(d);statistics=metric_check(d,m)
    blockers=['missing_input_cny','direction_blocked_cny','capacity_blocked_cny','cash_blocked_cny','filled_cny']
    same(dec.desired_cny,dec[blockers].sum(axis=1),'Execution intent partition')
    actual_fills=d.set_index(['trade_date','strategy'])[['buy_cny','sell_cny']].sum(axis=1)
    same(dec.filled_cny,[actual_fills.loc[(row.trade_date,row.strategy)] for row in dec.itertuples(index=False)],'Executed fills')
    assert set(dec.strategy)==ARMS and not dec.duplicated(['trade_date','strategy']).any()
    assert dec.groupby('strategy').size().eq(baseline['private_interfaces']['weekly_benchmark']['target_dates']).all()
    # Exact original controls, including all cash/fee/P&L fields, on the same calendar.
    old=pd.read_csv(legacy/'daily.csv');old=old.loc[old.strategy.isin(['passive_weekly','blend_optimized'])].copy()
    old['strategy']=old.strategy.replace({'blend_optimized':'old_exact'})
    now=d.loc[d.strategy.isin(['passive_weekly','old_exact'])]
    keys=['trade_date','strategy']
    pd.testing.assert_frame_equal(old.sort_values(keys).reset_index(drop=True),now[old.columns].sort_values(keys).reset_index(drop=True),check_exact=True)
    om=pd.read_csv(legacy/'metrics.csv');om=om.loc[om.strategy.isin(['passive_weekly','blend_optimized'])].copy()
    om['strategy']=om.strategy.replace({'blend_optimized':'old_exact'})
    nm=m.loc[m.strategy.isin(['passive_weekly','old_exact'])&m.window.isin(om.window)]
    cols=[c for c in om if c!='holm_p_within_this_experiment']
    pd.testing.assert_frame_equal(om[cols].sort_values(['window','strategy']).reset_index(drop=True),nm[cols].sort_values(['window','strategy']).reset_index(drop=True),check_exact=True)
    for name,value in [('whole_risk_breach',dec.whole_te.gt(.008+1e-6)),('whole_share_breach',dec.realized_active_share.gt(.05+1e-6)),('whole_name_breach',dec.whole_name.gt(.005+1e-6)),('whole_industry_breach',dec.whole_industry.gt(.02+1e-6)),('whole_beta_breach',dec.whole_beta_style.abs().gt(.05+1e-6))]:
        known=dec.complete_whole_risk if name not in ['whole_share_breach','whole_name_breach'] else pd.Series(True,index=dec.index)
        assert np.array_equal(dec.loc[known,name].to_numpy(),value[known].to_numpy())
    flags=['whole_risk_breach','whole_share_breach','whole_name_breach','whole_industry_breach','whole_beta_breach']
    counts=dec.groupby('strategy')[flags].sum().astype(int).to_dict(orient='index')
    report=dict(passed=True,public_aggregates_only=True,private_inputs_opened=0,holdout_accessed=False,
        accounting=accounting,statistics=statistics,legacy_exact_daily_and_core_metrics=True,
        actual_turnover_breach_days=d.loc[d.trade_date.ne(d.trade_date.min())].assign(breach=lambda f:f.turnover_one_way.gt(.15+1e-6)).groupby('strategy').breach.sum().astype(int).to_dict(),
        old_control_daily_sha256=digest(legacy/'daily.csv'),complete_whole_risk=bool(dec.complete_whole_risk.all()),
        whole_account_budget_breaches=counts,execution_admitted=False,checker_sha256=digest(Path(__file__)))
    if compare_experiment is not None:
        stable=({'passive_weekly','old_exact','newalpha_oldcost'} if source_repair else ARMS-{'oldalpha_guarded','newalpha_guarded'})
        prior=pd.read_csv(compare_experiment/'daily.csv')
        pd.testing.assert_frame_equal(prior.loc[prior.strategy.isin(stable)].sort_values(keys).reset_index(drop=True),
            d.loc[d.strategy.isin(stable),prior.columns].sort_values(keys).reset_index(drop=True),check_exact=True)
        prior_m=pd.read_csv(compare_experiment/'metrics.csv')
        unchanged=[c for c in prior_m if c!='holm_p_within_this_experiment']
        pd.testing.assert_frame_equal(prior_m.loc[prior_m.strategy.isin(stable),unchanged].sort_values(['window','strategy']).reset_index(drop=True),
            m.loc[m.strategy.isin(stable),unchanged].sort_values(['window','strategy']).reset_index(drop=True),check_exact=True)
        report['numerical_parent_comparison']=dict(parent=compare_experiment.name,unchanged_cells=sorted(stable),
            all_daily_fields_exact=True,all_unadjusted_metrics_exact=True,
            source_repair=source_repair,
            source_repair_note='fresh v4 value/PB channel removed in v5; fresh cells intentionally re-evaluated' if source_repair else 'none',
            holm_note='family-adjusted values legitimately recomputed with corrected trajectories')
    guarded=dec.loc[dec.strategy.str.endswith('guarded')&dec.status.isin(['Solved','AlmostSolved'])]
    if 'solver_primal_residual' in guarded:
        assert guarded.solver_primal_residual.le(1e-7).all() and guarded.solver_dual_residual.le(1e-7).all()
        assert guarded.solver_economic_objective_gap.le(1e-8).all()
        same(guarded.solver_economic_objective_gap,guarded.solver_objective_gap/1e4,'Economic objective gap',atol=1e-15)
        assert len(guarded)>0
        assert set(guarded.strategy)=={'oldalpha_guarded','newalpha_guarded'}
        assert guarded.guarded_planned_cash.between(-2e-6,.005+2e-6).all()
        noninitial=guarded.trade_date.ne(d.trade_date.min())
        assert guarded.loc[noninitial,'planned_turnover'].le(.15+2e-6).all()
        for column,limit in [('planned_fresh_te',.0064),('planned_whole_share',.04),('planned_whole_name',.004),('planned_whole_industry',.016)]:
            assert guarded[column].le(limit+2e-6).all()
        assert guarded.planned_whole_beta_style.abs().le(.04+2e-6).all()
        assert (guarded.guarded_planned_cash+2e-6>=guarded.guarded_expected_cost).all()
        report['guarded_accepted_solution_certificates']=dict(rows=len(guarded),
            total_guarded_decisions=int(dec.strategy.str.endswith('guarded').sum()),
            failed_or_retained_decisions=int((dec.strategy.str.endswith('guarded')&~dec.status.isin(['Solved','AlmostSolved'])).sum()),all_residuals_and_gaps_pass=True,all_guarded_plans_feasible=True)
    risk_diagnostics=strategy_risk_diagnostics(d,dec)
    report['risk_diagnostic_scope']='Five-session net dynamic strategy path including trades/fees; use separate fixed-book audit for F/D attribution'
    if write:
        risk_diagnostics.to_csv(study/'strategy_risk_diagnostics.csv',index=False)
        (study/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
        (study/'manifest.json').write_text(json.dumps(dict(protocol='causal_alpha_allocation_evidence_v1',holdout_accessed=False,validated=True,
            files_sha256={f.name:digest(f) for f in study.iterdir() if f.is_file() and f.name!='manifest.json'}),indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('study',type=Path);a.add_argument('--legacy-study',type=Path)
    a.add_argument('--write',action='store_true');a.add_argument('--compare-experiment',type=Path);a.add_argument('--source-repair',action='store_true');args=a.parse_args()
    check(args.study,args.legacy_study or args.study.parent/'csi1000-adjusted-weekly-20261210-v3',args.write,args.compare_experiment,args.source_repair)
