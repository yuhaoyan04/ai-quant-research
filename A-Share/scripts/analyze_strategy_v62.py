"""Complete-matrix reconciliation and paired five-fold signed-strategy summaries."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest,verify_cached_bundle,freeze_plan
from fit_rich_factor_study import write_json

BASE=ROOT/'data/processed/a_share_strategy_v62'
METRICS=['sharpe','cagr','calmar','max_drawdown','annual_turnover','mean_long','mean_short',
         'borrow','fees','short_dividends','short_rights','margin_deficit_days','max_margin_deficit',
         'expired_loan_days','unresolved_closed_shorts','annual_borrow_nav_cost','mean_abs_net','max_abs_net',
         'market_beta','small_large_beta','residual_vol_annual','mean_free_cash_ratio']
BENCH=None


def load_benchmarks():
    global BENCH
    source=ROOT/'data/a_share_full/benchmark_indices.parquet'
    f=pd.read_parquet(source,columns=['trade_date','instrument_id','close','pre_close'],
        filters=[('trade_date','>=','2020-01-01'),('trade_date','<','2025-01-01'),
                 ('instrument_id','in',['sh.000300','sh.000852'])])
    assert pd.to_datetime(f.trade_date).max()<pd.Timestamp('2025-01-01')
    f['return']=pd.to_numeric(f.close)/pd.to_numeric(f.pre_close)-1
    a=f.pivot(index='trade_date',columns='instrument_id',values='return').sort_index()
    assert np.isfinite(a.to_numpy()).all()
    a.index=pd.to_datetime(a.index).date;BENCH=a


def risk_attribution(nav):
    a=BENCH.reindex(nav.trade_date)
    assert np.isfinite(a.to_numpy()).all()
    x=np.column_stack([np.ones(len(a)),a['sh.000300'],a['sh.000852']-a['sh.000300']])
    y=nav['return'].to_numpy();beta=np.linalg.lstsq(x,y,rcond=None)[0];resid=y-x@beta
    # Descriptive price-index loadings, never used to refit a model or a weight.
    return dict(market_beta=float(beta[1]),small_large_beta=float(beta[2]),
                residual_vol_annual=float(resid.std(ddof=1)*np.sqrt(252)))


def summary(frame,groups):
    rows=[]
    for key,g in frame.groupby(groups,sort=True):
        key=(key,) if not isinstance(key,tuple) else key
        assert len(g)==5 and g.cut.nunique()==5
        row=dict(zip(groups,key));row['folds']=len(g)
        for m in METRICS:
            v=g[m].to_numpy(float);assert np.isfinite(v).all(),(key,m)
            row.update({m+'_median':float(np.median(v)),m+'_min':float(v.min()),m+'_max':float(v.max())})
        rows.append(row)
    return pd.DataFrame(rows)


def inspect_account(snapshot,row,spec):
    p=snapshot/'accounts'/row['id'];r=json.loads((p/'receipt.json').read_text())
    assert r['spec']==spec and r['result']==row['result']
    assert r['snapshot_sha256']==digest(snapshot/'snapshot.json')
    assert r['source_sha256']==digest(ROOT/'scripts/replay_strategy_engine_v62.py')
    a=json.loads((p/'physical_accounting_acceptance.json').read_text())
    assert a==row['accounting_audit'] and a['receipt_sha256']==digest(p/'receipt.json')
    assert a['source_sha256']==digest(ROOT/'scripts/audit_strategy_account_v62.py')
    assert a['financing_checks']['ACT_360'] and a['financing_checks']['restricted_proceeds_reconciled']
    assert not a['historical_borrow_inventory_observed'] and a['contract_scenario_only']
    verify_cached_bundle(p,r)
    nav=pd.read_parquet(p/'nav.parquet');prior=nav.nav.shift().fillna(1e8)
    assert str(nav.trade_date.max())<'2025-01-01'
    extra=dict(annual_borrow_nav_cost=float((nav.borrow_fee/prior).mean()*252),
               mean_abs_net=float(nav.net_exposure.iloc[20:].abs().mean()),max_abs_net=float(nav.net_exposure.abs().max()),
               mean_free_cash_ratio=float((nav.free_cash/nav.nav).iloc[20:].mean()),**risk_attribution(nav))
    return dict(id=row['id'],receipt_sha256=digest(p/'receipt.json'),audit_sha256=digest(p/'physical_accounting_acceptance.json'),
                files_checked=len(r['files']),extra=extra)


def check_long_controls(snapshot,frame):
    parent=ROOT/'data/processed/a_share_physical_replays_v61/snapshot_6bcff3a9846922d7/accounts'
    rows=[]
    for label in ('close5d','open5d'):
        for year in range(2020,2025):
            g=frame.loc[frame.group.eq('main')&frame.signal.eq('et')&frame.label.eq(label)&frame.direction.eq('long')&frame.cut.eq(f'{year}-01-01')]
            assert len(g)==1
            old=parent/f'matrix__{label}__extratrees__rank_median__2010-01-01_{year}-01-01_2025-01-01__core'
            new=snapshot/'accounts'/g.iloc[0]['id']
            a=pd.read_parquet(old/'nav.parquet');b=pd.read_parquet(new/'nav.parquet')
            assert a.trade_date.equals(b.trade_date)
            cols=['nav','cash','return','fees','turnover','slippage']
            np.testing.assert_allclose(a[cols],b[cols],atol=1e-7,rtol=0)
            rows.append(dict(label=label,cut=year,parent_receipt_sha256=digest(old/'receipt.json'),new_receipt_sha256=digest(new/'receipt.json')))
    return rows


def analyze():
    s=Path(json.loads((BASE/'active_snapshot.json').read_text())['path'])
    plan=json.loads((s/'experiment_plan.json').read_text());status=json.loads((s/'all_status.json').read_text())
    expected={t['id']:t for t in plan['specs']};rows=status['results']
    assert len(expected)==status['planned']==status['finished']==len(rows)==380
    assert len({r['id'] for r in rows})==380 and set(expected)=={r['id'] for r in rows}
    assert all(r['status']=='SIGNED_ACCOUNT_AND_FINANCING_AUDITED' for r in rows)
    assert not plan['holdout_accessed'] and not status['holdout_accessed']
    deps=json.loads((s/'execution_input_dependencies.json').read_text())
    for name,sha in deps['files'].items():assert digest(ROOT/name)==sha,name
    for name,sha in json.loads((s/'snapshot.json').read_text())['files'].items():assert digest(s/'inputs'/name)==sha,name
    load_benchmarks()
    def check(row):return inspect_account(s,row,expected[row['id']])
    with ThreadPoolExecutor(max_workers=8) as pool:checked=list(pool.map(check,rows))
    frame=pd.DataFrame([r['result'] for r in rows]).merge(pd.DataFrame([dict(id=r['id'],**r['extra']) for r in checked]),on='id',validate='one_to_one')
    controls=check_long_controls(s,frame)
    folder=s/'analysis';folder.mkdir(exist_ok=True)
    frame.sort_values('id').to_csv(folder/'all_accounts.csv',index=False)
    main=summary(frame.loc[frame.group.eq('main')],['label','direction','signal'])
    main.to_csv(folder/'main_summary.csv',index=False)
    module=summary(frame,['group','variant','label','direction','signal'])
    module.to_csv(folder/'module_summary.csv',index=False)
    core=frame.loc[frame.group.eq('main')].set_index(['label','direction','signal','cut'])
    paired=[]
    for r in frame.loc[~frame.group.eq('main')].to_dict('records'):
        b=core.loc[r['label'],r['direction'],r['signal'],r['cut']]
        paired.append(dict(**r,reference_id=b['id'],**{'delta_'+m:r[m]-b[m] for m in METRICS}))
    pd.DataFrame(paired).to_csv(folder/'paired_accounts.csv',index=False)
    record=dict(status='COMPLETE_380_SIGNED_ACCOUNTS_AND_FINANCING_VERIFIED',accounts=380,
        ledger_hashes=sum(r['files_checked'] for r in checked),long_controls_equal_parent=len(controls),
        account_receipts=checked,long_control_receipts=controls,plan_sha256=digest(s/'experiment_plan.json'),
        journal_sha256=digest(s/'all_status.json'),source_sha256=digest(__file__),
        files={p.name:digest(p) for p in folder.glob('*.csv')},
        holdout_accessed=False,historical_borrow_inventory_observed=False,
        guaranteed_live_borrowability=False,independent_validation=False,
        overlapping_folds_are_not_independent=True,winner_selected=False)
    record['price_index_attribution_source_sha256']=digest(ROOT/'data/a_share_full/benchmark_indices.parquet')
    record['price_index_alpha_not_claimed']=True
    freeze_plan(folder/'acceptance.json',record)
    print('Signed strategy study accepted:',len(checked),'accounts,',record['ledger_hashes'],'ledger hashes',flush=True)


if __name__=='__main__':analyze()
