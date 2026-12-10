"""Public-only subset-study ledger, six-cell metrics, mask and control audit."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from check_adjusted_weekly import same,digest

ARMS={'passive_weekly','momentum_diffuse','momentum_subset','trend_diffuse','trend_subset','causal_diffuse','causal_subset'}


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
                geometric_net_excess=np.expm1(logs.mean()*252),
                active_sharpe=e.mean()*252/te if te else np.nan,
                max_drawdown=-np.min(nav/np.maximum.accumulate(nav)-1),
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



def public_path(recorded,study):
    old=Path(recorded)
    if old.suffix=='.py':
        suffix=str(old).split('/Index/',1)[1]
        local=Path(__file__).resolve().parents[2]/suffix
    else:local=study.parent/old.parent.name/old.name
    if not local.is_file():raise FileNotFoundError('Missing isolated public artifact: '+str(local))
    return local


def check(study,write=False):
    protocol=json.loads((study/'protocol.json').read_text());summary=json.loads((study/'summary.json').read_text())
    assert protocol['holdout_accessed'] is False and summary['holdout_accessed'] is False
    if (study/'manifest.json').is_file():
        sealed=json.loads((study/'manifest.json').read_text())
        for name,value in sealed['files_sha256'].items():assert digest(study/name)==value
    for name,value in summary['output_sha256'].items():assert digest(study/name)==value
    manifests={}
    for path,pin in protocol['source_pins'].items():
        if '/data/' in path:continue
        local=public_path(path,study);assert digest(local)==pin
        if Path(path).name=='manifest.json':manifests[Path(path).parent.name]=(local,json.loads(local.read_text()))
    signal=next(v for name,v in manifests.items() if v[1].get('protocol')=='industry_relative_stock_subsets_v1')
    risk=next(v for name,v in manifests.items() if v[1].get('protocol')=='price_only_adjusted_risk_v5')
    comparator=next(v for name,v in manifests.items() if v[1].get('protocol')=='single_rank_scale_followup_v1')
    baseline=next(v for name,v in manifests.items() if 'weekly_benchmark' in v[1].get('private_interfaces',{}))
    assert risk[1]['financial_value_exposure_excluded'] and 'value' not in risk[1]['factor_names']
    assert signal[1]['no_reserved_access'] and signal[1]['warmup_decisions']==15
    for pair,entries in [(signal,signal[1]['public_files']),(risk,risk[1]['files_sha256']),(baseline,baseline[1]['public_files_sha256'])]:
        for name,pin in entries.items():
            if name.endswith(('.pkl','.parquet','.npz')):continue
            path=pair[0].parent/name
            if not path.is_file():raise FileNotFoundError(path)
            assert digest(path)==pin
    d=pd.read_csv(study/'daily.csv');m=pd.read_csv(study/'metrics.csv');dec=pd.read_csv(study/'decisions.csv')
    accounting=ledger_check(d);statistics=metric_check(d,m)
    expected=pd.read_csv(comparator[0].parent/'daily.csv');expected=expected.loc[expected.strategy.isin(['passive_weekly','newrank_guarded'])].copy()
    expected['strategy']=expected.strategy.replace({'newrank_guarded':'causal_diffuse'})
    keys=['trade_date','strategy'];actual=d.loc[d.strategy.isin(['passive_weekly','causal_diffuse'])]
    pd.testing.assert_frame_equal(actual[expected.columns].sort_values(keys).reset_index(drop=True),expected.sort_values(keys).reset_index(drop=True),check_exact=True)
    assert set(dec.strategy)==ARMS and not dec.duplicated(keys).any()
    assert dec.groupby('strategy').size().eq(257).all()
    warm=set(sorted(dec.trade_date.unique())[:15]);subset=dec.strategy.str.endswith('_subset')
    assert not dec.loc[dec.trade_date.isin(warm),'mask_applied'].any()
    assert dec.loc[subset&~dec.trade_date.isin(warm),'mask_applied'].all()
    assert not dec.loc[~subset,'mask_applied'].any()
    assert dec.loc[dec.carry_attempted,'mask_policy'].eq('carry').all()
    assert not dec.loc[dec.carry_attempted,'strict_status'].isin(['Solved','AlmostSolved','not_attempted']).any()
    assert dec.selected_count.between(204,210).all()
    accepted=dec.loc[dec.strategy.ne('passive_weekly')&dec.status.isin(['Solved','AlmostSolved','carry_Solved','carry_AlmostSolved'])]
    assert len(accepted)>0 and set(accepted.strategy)==ARMS-{'passive_weekly'}
    assert accepted.solver_primal_residual.le(1e-7).all() and accepted.solver_dual_residual.le(1e-7).all()
    assert accepted.solver_economic_objective_gap.le(1e-8).all()
    for col,limit in [('planned_fresh_te',.0064),('planned_whole_share',.04),('planned_whole_name',.004),('planned_whole_industry',.016)]:assert accepted[col].le(limit+2e-6).all()
    assert accepted.planned_whole_beta_style.abs().le(.04+2e-6).all()
    assert accepted.guarded_planned_cash.between(-2e-6,.005+2e-6).all()
    assert (accepted.guarded_planned_cash+2e-6>=accepted.guarded_expected_cost).all()
    assert accepted.loc[accepted.trade_date.ne(d.trade_date.min()),'planned_turnover'].le(.15+2e-6).all()
    masked=accepted.loc[accepted.mask_applied]
    assert masked.nonselected_existing_overweight_increase_max.le(2e-6).all()
    strict=masked.loc[masked.mask_policy.eq('strict')]
    assert strict.target_nonselected_positive_max.le(2e-6).all()
    # This public audit verifies exported aggregate bounds; the independent private plan audit proves each stock's mask.
    flags=['whole_risk_breach','whole_share_breach','whole_name_breach','whole_industry_breach','whole_beta_breach']
    for field,observed in [('whole_risk_breach',dec.whole_te.gt(.008+1e-6)),('whole_share_breach',dec.whole_share.gt(.05+1e-6)),
        ('whole_name_breach',dec.whole_name.gt(.005+1e-6)),('whole_industry_breach',dec.whole_industry.gt(.02+1e-6)),('whole_beta_breach',dec.whole_beta_style.abs().gt(.05+1e-6))]:
        assert np.array_equal(dec[field],observed)
    same(dec.desired_cny,dec[['missing_input_cny','direction_blocked_cny','capacity_blocked_cny','cash_blocked_cny','filled_cny']].sum(axis=1),'Intent/blocker partition')
    fills=d.set_index(keys)[['buy_cny','sell_cny']].sum(axis=1)
    same(dec.filled_cny,[fills.loc[(row.trade_date,row.strategy)] for row in dec.itertuples(index=False)],'Executed notional')
    status=dec.groupby(['strategy','status']).size().unstack(fill_value=0)
    counts=dec.groupby('strategy')[flags].sum().astype(int).to_dict(orient='index')
    report=dict(passed=True,public_only=True,private_payloads_opened=0,holdout_accessed=False,accounting=accounting,statistics=statistics,
        causal_diffuse_and_passive_exact=True,source_scope='Mask source and aggregate thresholds verified; per-stock hard bounds/F/D reconstruction require separate private plans audit',
        accepted_active_decisions=len(accepted),total_active_decisions=int(dec.strategy.ne('passive_weekly').sum()),status_counts=status.to_dict(orient='index'),
        mask_carry_decisions=dec.loc[subset].groupby('strategy').carry_attempted.sum().astype(int).to_dict(),
        outer_postfill_forecast_budget_breaches=counts,execution_admitted=False,checker_sha256=digest(Path(__file__)))
    if write:
        (study/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
        (study/'manifest.json').write_text(json.dumps(dict(protocol='weekly_industry_subsets_evidence_v1',validated=True,holdout_accessed=False,
            files_sha256={p.name:digest(p) for p in study.iterdir() if p.is_file() and p.name!='manifest.json'}),indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('study',type=Path);a.add_argument('--write',action='store_true');args=a.parse_args();check(args.study,args.write)
