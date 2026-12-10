"""Independent public-only accounting, exact passive and combined Holm-seven audit."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from check_adjusted_weekly import same,digest


def check(study,write=False):
    protocol=json.loads((study/'protocol.json').read_text());summary=json.loads((study/'summary.json').read_text())
    assert protocol['holdout_accessed'] is False and summary['holdout_accessed'] is False
    for name,pin in summary['output_sha256'].items():assert digest(study/name)==pin
    parent=study.parent/'csi1000-alpha-allocation-20261210-v3'
    pm=json.loads((parent/'manifest.json').read_text());assert digest(parent/'manifest.json')==summary['parent_manifest_sha256']
    for name,pin in pm['files_sha256'].items():assert digest(parent/name)==pin
    for recorded,pin in protocol['source_pins'].items():
        old=Path(recorded)
        local=Path(__file__).parent/old.name if old.suffix=='.py' else study.parent/old.parent.name/old.name
        if not local.is_file():raise FileNotFoundError(local)
        assert digest(local)==pin
    derived=study.parent/'csi1000-rank-alpha-fixedscale-20261210-v2'
    assert digest(derived/'manifest.json')==protocol['derived_alpha_manifest_sha256']
    dm=json.loads((derived/'manifest.json').read_text());dp=json.loads((derived/'protocol.json').read_text())
    assert digest(derived/'protocol.json')==dm['files']['protocol.json']
    assert dp['fixed_scale']==.0025 and len(dp['warmup_dates'])==15 and dp['all_other_columns_exact']
    original_weights=pd.read_csv(study.parent/'csi1000-causal-alpha-20261210-v1/causal_weights.csv')
    assert dp['warmup_dates']==original_weights.loc[original_weights.training_weeks.lt(13),'trade_date'].tolist()
    transform=json.loads((study/'transform_audit.json').read_text());audit=pd.read_csv(study/'transform_audit.csv')
    assert digest(study/'transform_audit.csv')==transform['aggregate_sha256']
    assert digest(Path(__file__).with_name('audit_rank_alpha_transform.py'))==transform['source_sha256']
    assert transform['derived_payload_sha256']==dm['scores_sha256'] and transform['all_other_columns_exact']
    assert transform['max_vector_identity_error']==0 and audit.max_vector_identity_error.eq(0).all()
    assert len(audit)==257 and audit.rows.eq(1000).all() and audit.warmup.sum()==15
    scales=np.where(audit.warmup,0.,.0025)
    for target,source,power in [('alpha_min','score_min',1),('alpha_max','score_max',1),('alpha_sum','score_sum',1),('alpha_sq_sum','score_sq_sum',2)]:
        same(audit[target],audit[source]*scales**power,'Public transform aggregates',atol=1e-12)
    daily=pd.read_csv(study/'daily.csv');assert set(daily.strategy)=={'passive_weekly','newrank_guarded'}
    assert not daily.duplicated(['trade_date','strategy']).any()
    old=pd.read_csv(parent/'daily.csv');keys=['trade_date','strategy']
    pd.testing.assert_frame_equal(daily.loc[daily.strategy.eq('passive_weekly')].sort_values(keys).reset_index(drop=True),old.loc[old.strategy.eq('passive_weekly')].sort_values(keys).reset_index(drop=True),check_exact=True)
    for _,g in daily.groupby('strategy'):
        g=g.sort_values('trade_date');prev=np.r_[1e9,g.nav.to_numpy()[:-1]]
        same(g.prior_stock_cny+g.prior_cash_cny,prev,'NAV continuity')
        same(g.prior_stock_cny.iloc[1:],g.close_stock_cny.iloc[:-1],'Stock continuity')
        same(g.prior_cash_cny.iloc[1:],g.post_trade_cash_cny.iloc[:-1],'Cash continuity')
        same(g.opening_stock_cny+g.buy_cny-g.sell_cny,g.post_trade_stock_cny,'Stock trade conservation')
        same(g.prior_cash_cny+g.sell_cny-g.buy_cny-g.fees_cny,g.post_trade_cash_cny,'Cash trade conservation')
        same(g.close_stock_cny+g.post_trade_cash_cny,g.nav,'Closing NAV')
        same(prev+g.overnight_pnl_cny+g.intraday_pnl_cny-g.fees_cny,g.nav,'P&L conservation')
        same(g.net_return,g.nav/prev-1,'Returns',atol=2e-14)
        same(g.cost_fraction,g.fees_cny/prev,'Fees',atol=2e-14)
        same(g.turnover_one_way,(g.buy_cny+g.sell_cny)/prev/2,'Turnover',atol=2e-14)
        assert not (g[['fees_cny','post_trade_cash_cny','buy_cny','sell_cny']]<-1e-5).any(axis=None)
        same(g.loc[(g.buy_cny+g.sell_cny).eq(0),'fees_cny'],0,'No-fill fees')
    all_daily=pd.read_csv(study/'combined_daily.csv');metrics=pd.read_csv(study/'combined_holm7_metrics.csv')
    expected=set(old.strategy)|{'newrank_guarded'};assert len(expected)==8 and set(all_daily.strategy)==expected
    pd.testing.assert_frame_equal(all_daily.loc[all_daily.strategy.ne('newrank_guarded')].sort_values(keys).reset_index(drop=True),old.sort_values(keys).reset_index(drop=True),check_exact=False,rtol=2e-14,atol=1e-12)
    for window,table in metrics.groupby('window'):
        assert len(table)==8 and set(table.strategy)==expected
        part=all_daily.loc[all_daily.trade_date.between(table['first'].iat[0],table['last'].iat[0])]
        wide=part.pivot(index='trade_date',columns='strategy',values='net_return');assert not wide.isna().any(axis=None)
        base=wide.passive_weekly.to_numpy();n=len(wide)
        start=np.random.default_rng(852).integers(n,size=(2000,(n+19)//20));ix=(start[:,:,None]+np.arange(20)).reshape(2000,-1)[:,:n]%n;ps={}
        for row in table.itertuples(index=False):
            r=wide[row.strategy].to_numpy();e=r-base;logs=np.log1p(r)-np.log1p(base);te=e.std(ddof=1)*np.sqrt(252)
            nav=np.r_[1,np.cumprod(1+r)]
            vals=dict(annual_return=np.expm1(252*np.log1p(r).mean()),geometric_net_excess=np.expm1(252*logs.mean()),tracking_error=te,
                active_sharpe=252*e.mean()/te if te else np.nan,max_drawdown=-np.min(nav/np.maximum.accumulate(nav)-1),
                annual_one_way_turnover=part.loc[part.strategy.eq(row.strategy),'turnover_one_way'].mean()*252)
            for key,val in vals.items():same(getattr(row,key),val,window+'/'+row.strategy+'/'+key,atol=1e-11)
            draws=logs[ix].mean(axis=1);p=(1+(np.abs(draws-logs.mean())>=abs(logs.mean())).sum())/2001
            same(row.p_two_sided,p,'Bootstrap p',atol=1e-12)
            if row.strategy!='passive_weekly':ps[row.strategy]=p
        order=sorted(ps,key=ps.get);holm=np.minimum(1,np.maximum.accumulate([ps[s]*(7-i) for i,s in enumerate(order)]))
        for name,val in zip(order,holm):same(table.loc[table.strategy.eq(name),'holm_p_all_seven_active'].item(),val,'Holm7',atol=1e-12)
    paired=pd.read_csv(study/'paired_vs_calibrated.csv')
    for row in paired.itertuples(index=False):
        window=metrics.loc[metrics.window.eq(row.window)]
        paths=all_daily.loc[all_daily.trade_date.between(window['first'].iat[0],window['last'].iat[0])].pivot(index='trade_date',columns='strategy',values='net_return')
        x=paths.newrank_guarded.to_numpy();y=paths.newalpha_guarded.to_numpy();diff=x-y;te=diff.std(ddof=1)*np.sqrt(252)
        same(row.geometric_increment,np.expm1(252*(np.log1p(x)-np.log1p(y)).mean()),'Paired geometric increment',atol=1e-12)
        same(row.differential_te,te,'Paired TE',atol=1e-12)
        same(row.differential_sharpe,252*diff.mean()/te if te else np.nan,'Paired differential Sharpe',atol=1e-12)
    decisions=pd.read_csv(study/'decisions.csv');cand=decisions.loc[decisions.strategy.eq('newrank_guarded')]
    assert len(cand)==257 and not cand.trade_date.duplicated().any()
    accepted=cand.loc[cand.status.isin(['Solved','AlmostSolved'])];assert len(accepted)>0
    assert accepted.solver_primal_residual.le(1e-7).all() and accepted.solver_dual_residual.le(1e-7).all()
    assert accepted.solver_economic_objective_gap.le(1e-8).all()
    for col,limit in [('planned_fresh_te',.0064),('planned_whole_share',.04),('planned_whole_name',.004),('planned_whole_industry',.016)]:assert accepted[col].le(limit+2e-6).all()
    assert accepted.planned_whole_beta_style.abs().le(.04+2e-6).all()
    assert accepted.guarded_planned_cash.between(-2e-6,.005+2e-6).all()
    assert (accepted.guarded_planned_cash+2e-6>=accepted.guarded_expected_cost).all()
    assert accepted.loc[accepted.trade_date.ne(daily.trade_date.min()),'planned_turnover'].le(.15+2e-6).all()
    same(cand.postfill_forecast_te,cand.whole_te,'Post-fill forecast alias',atol=1e-14)
    for name,computed in [('whole_risk_breach',cand.whole_te.gt(.008+1e-6)),('whole_share_breach',cand.realized_active_share.gt(.05+1e-6)),('whole_name_breach',cand.whole_name.gt(.005+1e-6)),('whole_industry_breach',cand.whole_industry.gt(.02+1e-6)),('whole_beta_breach',cand.whole_beta_style.abs().gt(.05+1e-6))]:assert np.array_equal(cand[name],computed)
    flags=['whole_risk_breach','whole_share_breach','whole_name_breach','whole_industry_breach','whole_beta_breach']
    report=dict(passed=True,public_only=True,private_payloads_opened=0,holdout_accessed=False,
        exact_passive=True,public_numeric_transform_moments_verified=True,private_vector_identity_attested_by_pinned_producer=True,
        frozen_calibrated_guard_increment_recomputed=True,ledger_rows=len(daily),all_eight_paths_reported=True,holm_family_size=7,windows=metrics.window.nunique(),
        accepted_candidate_decisions=len(accepted),total_candidate_decisions=len(cand),whole_budget_breaches=cand[flags].sum().astype(int).to_dict(),
        execution_admitted=False,risk_scope='Public threshold audit; does not reconstruct private F/D or certify claim values',checker_sha256=digest(Path(__file__)))
    if write:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        wide=all_daily.pivot(index='trade_date',columns='strategy',values='net_return');wealth=(1+wide).cumprod();relative=wealth.div(wealth.passive_weekly,axis=0)-1
        fig,ax=plt.subplots(figsize=(10,4.5))
        for name,label in [('newrank_guarded','Fixed-scale causal rank'),('newalpha_guarded','Frozen calibrated expected alpha')]:ax.plot(pd.to_datetime(relative.index),relative[name]*100,label=label)
        ax.set_ylabel('Wealth relative to matched passive (%)');ax.set_title('One prespecified alpha-unit mechanism follow-up, CNY 1bn');ax.legend();fig.tight_layout();fig.savefig(study/'mechanism_comparison.png',dpi=150);plt.close(fig)
        (study/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
        (study/'manifest.json').write_text(json.dumps(dict(protocol='single_rank_scale_followup_v1',validated=True,holdout_accessed=False,files_sha256={f.name:digest(f) for f in study.iterdir() if f.is_file() and f.name!='manifest.json'}),indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('--write',action='store_true');a=p.parse_args();check(a.study,a.write)
