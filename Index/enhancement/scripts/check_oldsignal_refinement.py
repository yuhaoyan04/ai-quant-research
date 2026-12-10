"""Public-only old-signal factorial accounting, scale clocks and threshold audit."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from check_adjusted_weekly import same,digest
import check_adjusted_weekly as accounting_source

ARMS={'passive_weekly','raw_old_guarded','smooth_only','risk_only','smooth_risk'}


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
    return dict(arms=5,days=len(wide),rows=len(daily),cash_stock_and_pnl_conservation=True)


def metric_check(daily,metrics):
    for window,table in metrics.groupby('window'):
        assert len(table)==5 and set(table.strategy)==ARMS
        part=daily.loc[daily.trade_date.between(table['first'].iat[0],table['last'].iat[0])]
        wide=part.pivot(index='trade_date',columns='strategy',values='net_return');base=wide.passive_weekly.to_numpy();n=len(wide)
        starts=np.random.default_rng(852).integers(n,size=(2000,(n+19)//20))
        ix=(starts[:,:,None]+np.arange(20)).reshape(2000,-1)[:,:n]%n
        ps={}
        for row in table.itertuples(index=False):
            r=wide[row.strategy].to_numpy();e=r-base;logs=np.log1p(r)-np.log1p(base)
            te=np.std(e,ddof=1)*np.sqrt(252);nav=np.r_[1,np.cumprod(1+r)];ratio=np.r_[1,np.exp(np.cumsum(logs))]
            vals=dict(annual_return=np.expm1(np.log1p(r).mean()*252),tracking_error=te,
                geometric_net_excess=np.expm1(logs.mean()*252),
                active_sharpe=e.mean()*252/te if te else np.nan,
                max_drawdown=-np.min(nav/np.maximum.accumulate(nav)-1),
                annual_one_way_turnover=part.loc[part.strategy.eq(row.strategy),'turnover_one_way'].mean()*252)
            for key,value in vals.items():same(getattr(row,key),value,f'{window}/{row.strategy}/{key}',atol=1e-11)
            draws=logs[ix].mean(axis=1);p=(1+(np.abs(draws-logs.mean())>=abs(logs.mean())).sum())/(1+len(draws))
            same(row.p_two_sided,p,'Bootstrap p',atol=1e-12)
            if row.strategy!='passive_weekly':ps[row.strategy]=p
        order=sorted(ps,key=ps.get)
        holm=np.minimum(1,np.maximum.accumulate([ps[s]*(4-i) for i,s in enumerate(order)]))
        for name,value in zip(order,holm):same(table.loc[table.strategy.eq(name),'holm_p_within_this_experiment'].item(),value,'Holm four',atol=1e-12)
    return dict(windows=metrics.window.nunique(),holm_family_size=4,all_cells_reported=True,core_metrics_independently_recomputed=True,
        risk_audit_scope='public thresholds recomputed; underlying F/D not independently reconstructed in this public checker')



def public_path(recorded,study):
    old=Path(recorded)
    if old.suffix=='.py':
        suffix=str(old).split('/Index/',1)[1]
        local=Path(__file__).resolve().parents[2]/suffix
    else:local=study.parent/old.parent.name/old.name
    if not local.is_file():raise FileNotFoundError('Missing isolated public artifact: '+str(local))
    return local


def check(study,write=False):
    p=json.loads((study/'protocol.json').read_text());summary=json.loads((study/'summary.json').read_text())
    assert p['holdout_accessed'] is False and summary['holdout_accessed'] is False
    assert not p['signal_warmup'] and not p['subset_mask'] and p['capital_cny']==1e9
    for path,pin in p['source_pins'].items():assert summary['input_sha256'][path]==pin
    if (study/'manifest.json').is_file():
        for name,pin in json.loads((study/'manifest.json').read_text())['files_sha256'].items():assert digest(study/name)==pin
        validation=json.loads((study/'validation.json').read_text())
        assert digest(Path(__file__))==validation['checker_sha256']
        assert digest(Path(accounting_source.__file__))==validation['checker_helper_sha256']
    for name,pin in summary['output_sha256'].items():assert digest(study/name)==pin
    manifests={}
    for recorded,pin in summary['input_sha256'].items():
        if '/data/' in recorded:continue
        local=public_path(recorded,study);assert digest(local)==pin,local
        if local.name=='manifest.json':manifests[local.parent.name]=(local,json.loads(local.read_text()))
    def package(protocol):return next(v for v in manifests.values() if v[1].get('protocol')==protocol)
    scale=package('mature_oldsignal_risk_scale_v1');alpha=package('old_alpha_refinement_v1');risk=package('price_only_adjusted_risk_v5')
    assert risk[1]['financial_value_exposure_excluded'] and 'value' not in risk[1]['factor_names']
    for path,pin in summary['input_sha256'].items():
        if path.endswith('/scores.parquet'):assert pin==alpha[1]['scores_sha256']
        if path.endswith('/risk_contexts.pkl'):assert pin==risk[1]['private_interfaces']['risk_contexts']['sha256']
        if path.endswith('/weekly_benchmark.parquet'):assert pin==alpha[1]['basket_source_sha256']
    for package_,key in [(alpha,'files_sha256'),(risk,'files_sha256'),(scale,'public_files_sha256')]:
        for name,pin in package_[1][key].items():
            if name.endswith(('.parquet','.pkl','.npz')):continue
            assert digest(package_[0].parent/name)==pin
    d=pd.read_csv(study/'daily.csv');m=pd.read_csv(study/'metrics.csv');dec=pd.read_csv(study/'decisions.csv')
    if study.name.endswith('-v2'):
        recovery=json.loads((study/'recovery_audit.json').read_text())
        assert recovery['producer_changed'] is False and recovery['all_five_daily_ledgers_exact'] is True
        previous=study.parent/recovery['interrupted_package']
        for name,pin in recovery['interrupted_files_sha256'].items():assert digest(previous/name)==pin
        pd.testing.assert_frame_equal(d,pd.read_csv(previous/'daily.csv'),check_exact=True)
        pd.testing.assert_frame_equal(dec,pd.read_csv(previous/'decisions.csv'),check_exact=True)
        producer=next(pin for name,pin in summary['input_sha256'].items() if name.endswith('/study_oldsignal_refinement.py'))
        assert producer==recovery['producer_sha256']
    accounting=ledger_check(d);statistics=metric_check(d,m)
    old=next(v for name,v in manifests.items() if name=='csi1000-alpha-allocation-20261210-v3')
    original=pd.read_csv(old[0].parent/'daily.csv');original=original.loc[original.strategy.isin(['oldalpha_guarded','passive_weekly'])].copy()
    original['strategy']=original.strategy.replace({'oldalpha_guarded':'raw_old_guarded'});keys=['trade_date','strategy']
    control=d.loc[d.strategy.isin(['raw_old_guarded','passive_weekly'])]
    pd.testing.assert_frame_equal(control[original.columns].sort_values(keys).reset_index(drop=True),original.sort_values(keys).reset_index(drop=True),check_exact=True)
    assert set(dec.strategy)==ARMS and not dec.duplicated(keys).any() and dec.groupby('strategy').size().eq(257).all()
    scales=pd.read_csv(scale[0].parent/'risk_scale.csv').set_index('trade_date',verify_integrity=True)
    assert digest(scale[0].parent/'risk_scale.csv')==scale[1]['risk_scale_sha256']
    for day,g in dec.groupby('trade_date'):
        s=scales.loc[day];assert (g.risk_date==s.risk_date).all() and (g.scale_n==s.n).all()
        if pd.notna(s.last_available_date):assert s.last_available_date<day
        if pd.notna(s.last_label_end):assert s.last_label_end<s.risk_date
        expected=1. if s.n<13 else (26+s.n*s.sumVr/s.sumVf)/(26+s.n)
        same(s.k,expected,'Mature variance scale',atol=1e-12,rtol=1e-12)
        for row in g.itertuples():
            used=s.k if row.strategy in ('risk_only','smooth_risk') else 1.
            same(row.risk_multiplier,used,'Used risk scale',atol=1e-12)
            same(row.available_multiplier,s.k,'Available risk scale',atol=1e-12)
    same(dec.planned_forecast_te_used,dec.planned_base_forecast_te*np.sqrt(dec.risk_multiplier),'Planned scaled TE',atol=1e-12)
    same(dec.postfill_forecast_te_used,dec.postfill_base_forecast_te*np.sqrt(dec.risk_multiplier),'Post-fill scaled TE',atol=1e-12)
    accepted=dec.loc[dec.strategy.ne('passive_weekly')&dec.status.isin(['Solved','AlmostSolved'])]
    assert not accepted.empty and set(accepted.strategy)==ARMS-{'passive_weekly'}
    for col,limit in [('solver_primal_residual',1e-7),('solver_dual_residual',1e-7),('solver_economic_objective_gap',1e-8)]:assert accepted[col].le(limit).all()
    same(accepted.solver_objective_gap/1e4,accepted.solver_economic_objective_gap,'Economic gap unit',atol=1e-14)
    for col,limit in [('planned_forecast_te_used',.0064),('planned_whole_share',.04),('planned_whole_name',.004),('planned_whole_industry',.016)]:assert accepted[col].le(limit+2e-6).all()
    assert accepted.planned_whole_beta_style.abs().le(.04+2e-6).all()
    assert accepted.guarded_planned_cash.between(-2e-6,.005+2e-6).all()
    assert (accepted.guarded_planned_cash+2e-6>=accepted.guarded_expected_cost).all()
    assert accepted.loc[accepted.trade_date.ne(d.trade_date.min()),'planned_turnover'].le(.15+2e-6).all()
    fields=[('used_risk_breach',dec.postfill_forecast_te_used.gt(.008+1e-6)),('base_risk_breach',dec.postfill_base_forecast_te.gt(.008+1e-6)),
        ('whole_share_breach',dec.postfill_share.gt(.05+1e-6)),('whole_name_breach',dec.postfill_name.gt(.005+1e-6)),
        ('whole_industry_breach',dec.postfill_industry.gt(.02+1e-6)),('whole_beta_breach',dec.postfill_beta_style.abs().gt(.05+1e-6))]
    for field,expected in fields:assert np.array_equal(dec[field],expected)
    execution=pd.read_csv(study/'execution_summary.csv').set_index('strategy',verify_integrity=True)
    assert set(execution.index)==ARMS
    for arm,g in dec.groupby('strategy'):
        row=execution.loc[arm]
        assert row.retained_decisions==g.status.str.endswith('_retain_actual').sum()
        for field,_ in fields:assert row[field]==g[field].sum()
        for field in ['desired_cny','filled_cny','missing_input_cny','direction_blocked_cny','capacity_blocked_cny','cash_blocked_cny']:
            same(row[field],g[field].sum(),'Execution summary '+field)
        same(row.filled_fraction,g.filled_cny.sum()/g.desired_cny.sum(),'Filled fraction',atol=1e-12)
    same(dec.desired_cny,dec[['missing_input_cny','direction_blocked_cny','capacity_blocked_cny','cash_blocked_cny','filled_cny']].sum(axis=1),'Blocker partition')
    fills=d.set_index(keys)[['buy_cny','sell_cny']].sum(axis=1)
    same(dec.filled_cny,[fills.loc[(r.trade_date,r.strategy)] for r in dec.itertuples()],'Executed notional')
    report=dict(passed=True,public_only=True,private_payloads_opened=0,holdout_accessed=False,accounting=accounting,statistics=statistics,
        raw_control_and_passive_exact=True,accepted_active_decisions=len(accepted),total_active_decisions=int(dec.strategy.ne('passive_weekly').sum()),
        status_counts=dec.groupby(['strategy','status']).size().unstack(fill_value=0).to_dict(orient='index'),
        outer_postfill_forecast_budget_breaches=dec.groupby('strategy')[[x[0] for x in fields]].sum().astype(int).to_dict(orient='index'),
        execution_admitted=False,checker_sha256=digest(Path(__file__)),checker_helper_sha256=digest(Path(accounting_source.__file__)))
    if write:
        (study/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
        (study/'manifest.json').write_text(json.dumps(dict(protocol='oldsignal_refinement_factorial_v1',validated=True,holdout_accessed=False,
            private_interfaces=dict(plans=dict(path=str(Path('data')/study.name/'plans.parquet'),sha256=summary['private_plan_sha256'])),
            files_sha256={f.name:digest(f) for f in study.iterdir() if f.is_file() and f.name!='manifest.json'}),indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('--write',action='store_true');a=p.parse_args();check(a.study,a.write)
