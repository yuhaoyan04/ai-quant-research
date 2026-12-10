"""Independently verify public aggregate accounting and metrics; never open stock data."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ARMS={'passive_weekly','momentum_tilt','reversal_tilt','lowvol_tilt','blend_tilt','blend_optimized'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same(a,b,label,*,atol=.01,rtol=1e-10):
    if not np.allclose(a,b,atol=atol,rtol=rtol,equal_nan=True):
        raise AssertionError(label)


def check_ledger(daily):
    if set(daily.strategy)!=ARMS or daily.duplicated(['trade_date','strategy']).any():
        raise AssertionError('Six unique parallel arms required')
    dates=daily.pivot(index='trade_date',columns='strategy',values='nav')
    if dates.isna().any(axis=None) or dates.index.min()<'2020-01-01' or dates.index.max()>'2024-12-31':
        raise AssertionError('Development calendar mismatch')
    if not np.isfinite(daily.select_dtypes(include='number')).all(axis=None):
        raise AssertionError('Nonfinite accounting ledger')
    for name,rows in daily.groupby('strategy'):
        rows=rows.sort_values('trade_date')
        previous=np.r_[1e9,rows.nav.to_numpy()[:-1]]
        same(rows.prior_stock_cny+rows.prior_cash_cny,previous,'Prior NAV continuity')
        same(rows.prior_stock_cny.iloc[1:],rows.close_stock_cny.iloc[:-1],'Stock continuity')
        same(rows.prior_cash_cny.iloc[1:],rows.post_trade_cash_cny.iloc[:-1],'Cash continuity')
        same(rows.opening_stock_cny+rows.buy_cny-rows.sell_cny,rows.post_trade_stock_cny,'Stock trade conservation')
        same(rows.prior_cash_cny+rows.sell_cny-rows.buy_cny-rows.fees_cny,rows.post_trade_cash_cny,'Cash trade conservation')
        same(rows.close_stock_cny+rows.post_trade_cash_cny,rows.nav,'Closing NAV components')
        same(rows.opening_stock_cny-rows.prior_stock_cny,rows.overnight_pnl_cny,'Overnight P&L')
        same(rows.close_stock_cny-rows.post_trade_stock_cny,rows.intraday_pnl_cny,'Intraday P&L')
        same(previous+rows.overnight_pnl_cny+rows.intraday_pnl_cny-rows.fees_cny,rows.nav,'Net P&L reconciliation')
        same(rows.net_return,rows.nav/previous-1,'NAV return identity',atol=2e-14,rtol=1e-10)
        same(rows.cost_fraction,rows.fees_cny/previous,'Fee fraction',atol=2e-14,rtol=1e-10)
        same(rows.turnover_one_way,(rows.buy_cny+rows.sell_cny)/previous/2,'Turnover',atol=2e-14,rtol=1e-10)
        if (rows[['fees_cny','buy_cny','sell_cny','post_trade_cash_cny']] < -1e-5).any(axis=None):
            raise AssertionError('Negative fee/trade/cash')
        same(rows.loc[(rows.buy_cny+rows.sell_cny).eq(0),'fees_cny'],0,'No-fill fees')
    return dict(arms=len(ARMS),days=len(dates),rows=len(daily),cash_and_stock_conservation=True,net_pnl_conservation=True,no_fill_no_fees=True)


def check_metrics(daily,metrics):
    for label,table in metrics.groupby('window'):
        if set(table.strategy)!=ARMS or len(table)!=6:
            raise AssertionError('Every window must report all fixed variants')
        start=table['first'].iat[0];end=table['last'].iat[0]
        part=daily.loc[daily.trade_date.between(start,end)]
        wide=part.pivot(index='trade_date',columns='strategy',values='net_return')
        base=wide.passive_weekly.to_numpy();n=len(wide)
        rng=np.random.default_rng(852)
        starts=rng.integers(n,size=(2000,(n+19)//20))
        indices=(starts[:,:,None]+np.arange(20)).reshape(2000,-1)[:,:n]%n
        calculated_p={}
        for row in table.itertuples(index=False):
            r=wide[row.strategy].to_numpy();excess=r-base;logs=np.log1p(r)-np.log1p(base)
            te=np.std(excess,ddof=1)*np.sqrt(252)
            nav=np.r_[1,np.cumprod(1+r)];ratio=np.r_[1,np.exp(np.cumsum(logs))]
            vals=dict(annual_return=np.expm1(np.log1p(r).mean()*252),
                geometric_net_excess=np.expm1(logs.mean()*252),tracking_error=te,
                active_sharpe=excess.mean()*252/te if te else np.nan,
                active_annual_arithmetic=excess.mean()*252,
                max_drawdown=-np.min(nav/np.maximum.accumulate(nav)-1),
                active_max_drawdown=-np.min(ratio/np.maximum.accumulate(ratio)-1),
                annual_one_way_turnover=part.loc[part.strategy.eq(row.strategy),'turnover_one_way'].mean()*252)
            for key,value in vals.items():
                same(getattr(row,key),value,f'Metric {label}/{row.strategy}/{key}',atol=1e-11,rtol=1e-9)
            draws=logs[indices].mean(axis=1)
            p=(1+(np.abs(draws-logs.mean())>=abs(logs.mean())).sum())/(1+len(draws))
            same(row.p_two_sided,p,'Block-bootstrap p',atol=1e-12)
            if row.strategy!='passive_weekly':calculated_p[row.strategy]=p
        ordered=sorted(calculated_p,key=calculated_p.get)
        adjusted=np.minimum(1,np.maximum.accumulate([calculated_p[s]*(5-i) for i,s in enumerate(ordered)]))
        for strategy,value in zip(ordered,adjusted):
            actual=table.loc[table.strategy.eq(strategy),'holm_p_within_this_experiment'].item()
            same(actual,value,'Holm adjustment across exactly five active arms',atol=1e-12)
    return dict(windows=metrics.window.nunique(),all_five_active_arms_reported=True,holm_family_size=5,metrics_recomputed=True)


def check(study,compare_to=None):
    protocol=json.loads((study/'protocol.json').read_text())
    summary=json.loads((study/'summary.json').read_text())
    if protocol.get('holdout_accessed') is not False or summary.get('holdout_accessed') is not False:
        raise AssertionError('Holdout flag')
    for name,expected in summary['output_sha256'].items():
        if digest(study/name)!=expected:raise AssertionError(f'Output changed: {name}')
    recorded_baseline=Path(protocol['baseline_manifest_path'])
    baseline=recorded_baseline if recorded_baseline.is_file() else study.parent/recorded_baseline.parent.name/recorded_baseline.name
    if digest(baseline)!=protocol['baseline_manifest_sha256']:
        raise AssertionError('Pinned upstream baseline manifest changed')
    upstream=json.loads(baseline.read_text())
    if upstream.get('holdout_accessed') is not False:
        raise AssertionError('Upstream holdout flag')
    for name,expected_hash in upstream['public_files_sha256'].items():
        if digest(baseline.parent/name)!=expected_hash:
            raise AssertionError(f'Upstream public artifact changed: {name}')
    # The source basket hash must be independently attested by the pinned baseline.
    expected={h for key,h in summary['inputs_sha256'].items() if key.endswith('/weekly_benchmark.parquet')}
    if not expected or not all(h in baseline.read_text() for h in expected):
        raise AssertionError('Baseline manifest does not attest the exact weekly basket')
    if summary['inputs_sha256'].get(str(recorded_baseline))!=digest(baseline):
        raise AssertionError('Baseline pin absent from research summary')
    daily=pd.read_csv(study/'daily.csv');metrics=pd.read_csv(study/'metrics.csv')
    accounting=check_ledger(daily);results=check_metrics(daily,metrics)
    decisions=pd.read_csv(study/'decisions.csv')
    for field,computed in [('realized_risk_breach',decisions.realized_te.gt(.008+1e-6)),
                           ('realized_share_breach',decisions.realized_active_share.gt(.05+1e-6))]:
        if not np.array_equal(decisions[field].to_numpy(),computed.to_numpy()):
            raise AssertionError('Realized constraint flag mismatch')
    flags=['realized_risk_breach','realized_share_breach','realized_name_breach','realized_industry_breach','realized_beta_breach']
    breaches=decisions.groupby('strategy')[flags].sum().astype(int).to_dict(orient='index')
    operational_pass=not decisions[flags].any(axis=None)

    report=dict(passed=True,public_aggregates_only=True,private_inputs_opened=0,holdout_accessed=False,
        accounting=accounting,statistics=results,
        execution_constraints_fully_satisfied=operational_pass,execution_admitted=False,
        constraint_flags_scope='TE/industry/beta/name cover current benchmark; outside holdings separately reported; share includes cash/outside',
        realized_budget_breaches=breaches,baseline_manifest_sha256=digest(baseline),
        upstream_holdout_accessed=upstream.get('holdout_accessed'),checker_sha256=digest(Path(__file__)))
    if compare_to is not None:
        earlier=pd.read_csv(compare_to/'daily.csv')
        keys=['trade_date','strategy']
        pd.testing.assert_frame_equal(earlier.sort_values(keys).reset_index(drop=True),
            daily[earlier.columns].sort_values(keys).reset_index(drop=True),check_exact=True)
        pd.testing.assert_frame_equal(pd.read_csv(compare_to/'metrics.csv'),metrics,check_exact=True)
        prior_summary=json.loads((compare_to/'summary.json').read_text())
        if prior_summary['private_targets_sha256']!=summary['private_targets_sha256']:
            raise AssertionError('Audit-only replay changed target portfolios')
        report['audit_only_replay_comparison']=dict(earlier=compare_to.name,all_original_daily_fields_exactly_equal=True,
            all_metrics_exactly_equal=True,private_target_digest_identical=True,
            earlier_daily_sha256=digest(compare_to/'daily.csv'),earlier_metrics_sha256=digest(compare_to/'metrics.csv'))
    (study/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    files={p.name:digest(p) for p in study.iterdir() if p.is_file() and p.name!='manifest.json'}
    (study/'manifest.json').write_text(json.dumps(dict(protocol='adjusted_weekly_evidence_v1',holdout_accessed=False,
        validated=True,files_sha256=files,upstream_baseline_manifest_sha256=digest(baseline)),indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path)
    p.add_argument('--compare-to',type=Path)
    args=p.parse_args();check(args.study,args.compare_to)
